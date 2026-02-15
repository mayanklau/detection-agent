"""CPU training run for DetectionSLM validation."""
import sys, json, time, gc
import torch, numpy as np
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

from data.generate_training_data import DetectionDataGenerator
from model.tokenizer import DetectionTokenizer
from model.detection_slm import DetectionSLM, DetectionSLMConfig, DetectionMultiTaskLoss
from training.train_slm import DetectionDataset, compute_f1, compute_binary_f1, compute_auc_approx, compute_multilabel_f1
from torch.utils.data import DataLoader, random_split

print("=" * 70)
print("  DetectionSLM Training — Agentic SOC v3 | Agent #1")
print("=" * 70)

print("\n[1] Generating detection training data...")
gen = DetectionDataGenerator(seed=42)
all_data = gen.generate_dataset()
np.random.seed(42)
idx = np.random.choice(len(all_data), size=2500, replace=False)
dataset = [all_data[i] for i in idx]
del all_data; gc.collect()
print(f"  Using {len(dataset):,} samples (CPU subsample)")

print("\n[2] Training tokenizer...")
tokenizer = DetectionTokenizer(vocab_size=4096, min_frequency=2)
tokenizer.train([s["text"] for s in dataset], verbose=True)
vocab_sz = len(tokenizer.token_to_id)

print("\n[3] Initializing model...")
config = DetectionSLMConfig(
    vocab_size=vocab_sz, hidden_size=192, num_hidden_layers=3,
    num_attention_heads=6, intermediate_size=768,
    max_position_embeddings=128, hidden_dropout_prob=0.1,
    attention_probs_dropout_prob=0.1,
)
model = DetectionSLM(config)
loss_fn = DetectionMultiTaskLoss(config)
tp = sum(p.numel() for p in model.parameters())

max_len = 96
ds = DetectionDataset(dataset, tokenizer, max_length=max_len)
n = len(ds); nt = int(0.8*n); nv = int(0.1*n); ne = n-nt-nv
tr, va, te = random_split(ds, [nt, nv, ne], generator=torch.Generator().manual_seed(42))
print(f"  Train: {nt} | Val: {nv} | Test: {ne}")

bs = 64
tr_dl = DataLoader(tr, batch_size=bs, shuffle=True)
va_dl = DataLoader(va, batch_size=128, shuffle=False)
te_dl = DataLoader(te, batch_size=128, shuffle=False)

opt = torch.optim.AdamW(model.parameters(), lr=8e-4, weight_decay=0.01)
epochs = 15; warmup = 25
total_s = len(tr_dl) * epochs
sch = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, s/max(1,warmup))*max(0.0, 0.5*(1+np.cos(np.pi*max(0,s-warmup)/max(1,total_s-warmup)))))

TK = ["threat_labels","severity_labels","confidence_labels","source_labels","tp_labels","surface_labels"]

print(f"\n[4] Training ({epochs} epochs, batch={bs}, seq={max_len}, params={tp:,})...\n")

hist = {k: [] for k in ["train_loss","val_loss","val_f1_threat","val_acc_threat","val_f1_severity","val_acc_severity","val_f1_confidence","val_acc_confidence","val_auc_source","val_f1_tp","val_acc_tp","val_f1_surface","lr","time"]}
best_f1, best_ep, pat = 0.0, 0, 0
Path("results").mkdir(exist_ok=True)
t0 = time.time()

for ep in range(epochs):
    et = time.time()
    model.train(); tl_s = 0; nb = 0
    for b in tr_dl:
        opt.zero_grad()
        o = model(b["input_ids"], b["attention_mask"])
        tgt = {k: b[k] for k in TK}
        ls = loss_fn(o, tgt); ls["total"].backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); sch.step()
        tl_s += ls["total"].item(); nb += 1

    model.eval(); vls = 0; vb = 0
    P = {k: [] for k in "tp tl sp sl cp cl srp srl tpp tpl sfp sfl".split()}
    with torch.no_grad():
        for b in va_dl:
            o = model(b["input_ids"], b["attention_mask"])
            tgt = {k: b[k] for k in TK}
            ls = loss_fn(o, tgt); vls += ls["total"].item(); vb += 1
            P["tp"].append(o["threat_logits"].argmax(-1).numpy()); P["tl"].append(tgt["threat_labels"].numpy())
            P["sp"].append(o["severity_logits"].argmax(-1).numpy()); P["sl"].append(tgt["severity_labels"].numpy())
            P["cp"].append(o["confidence_logits"].argmax(-1).numpy()); P["cl"].append(tgt["confidence_labels"].numpy())
            P["srp"].append(torch.norm(o["source_embeddings"],dim=-1).numpy()); P["srl"].append(tgt["source_labels"].numpy())
            P["tpp"].append((torch.sigmoid(o["tp_logits"])>0.5).int().numpy()); P["tpl"].append(tgt["tp_labels"].numpy())
            P["sfp"].append((torch.sigmoid(o["surface_logits"])>0.5).int().numpy()); P["sfl"].append(tgt["surface_labels"].numpy())

    C = {k: np.concatenate(v) for k, v in P.items()}
    tf1, ta = compute_f1(C["tp"], C["tl"], 14)
    sf1, sa = compute_f1(C["sp"], C["sl"], 5)
    cf1, ca = compute_f1(C["cp"], C["cl"], 4)
    src_auc = compute_auc_approx(C["srp"], (C["srl"]<4).astype(int))
    tpf1, tpa = compute_binary_f1(C["tpp"], C["tpl"])
    sff1 = compute_multilabel_f1(C["sfp"], C["sfl"])
    elapsed = time.time()-et; lr = sch.get_last_lr()[0]

    for k,v in [("train_loss",tl_s/nb),("val_loss",vls/vb),("val_f1_threat",tf1),("val_acc_threat",ta),("val_f1_severity",sf1),("val_acc_severity",sa),("val_f1_confidence",cf1),("val_acc_confidence",ca),("val_auc_source",src_auc),("val_f1_tp",tpf1),("val_acc_tp",tpa),("val_f1_surface",sff1),("lr",lr),("time",elapsed)]:
        hist[k].append(round(v,4))

    star = ""
    if tf1 > best_f1:
        best_f1 = tf1; best_ep = ep; pat = 0; star = " ★"
        torch.save({"epoch":ep,"model_state_dict":model.state_dict(),"config":config.__dict__}, "results/best_model.pt")
    else: pat += 1

    print(f"Ep {ep+1:2d}/{epochs} | Loss {tl_s/nb:.4f}/{vls/vb:.4f} | ThreatF1 {tf1:.4f} | SevAcc {sa:.4f} | ConfAcc {ca:.4f} | SrcAUC {src_auc:.4f} | TP_F1 {tpf1:.4f} | Surf_F1 {sff1:.4f} | {elapsed:.1f}s{star}")
    if pat >= 6: print(f"\n[Early stopping at epoch {ep+1}]"); break

tt = time.time()-t0; print(f"\nTotal: {tt:.1f}s ({tt/60:.1f} min)")
print(f"\n{'='*70}\n  TEST RESULTS (Best epoch {best_ep+1})\n{'='*70}")
ckpt = torch.load("results/best_model.pt", weights_only=False)
model.load_state_dict(ckpt["model_state_dict"]); model.eval()

P = {k: [] for k in "tp tl sp sl cp cl srp srl tpp tpl sfp sfl".split()}
tls2=0; tb2=0
with torch.no_grad():
    for b in te_dl:
        o = model(b["input_ids"], b["attention_mask"])
        tgt = {k: b[k] for k in TK}
        ls = loss_fn(o, tgt); tls2 += ls["total"].item(); tb2 += 1
        P["tp"].append(o["threat_logits"].argmax(-1).numpy()); P["tl"].append(tgt["threat_labels"].numpy())
        P["sp"].append(o["severity_logits"].argmax(-1).numpy()); P["sl"].append(tgt["severity_labels"].numpy())
        P["cp"].append(o["confidence_logits"].argmax(-1).numpy()); P["cl"].append(tgt["confidence_labels"].numpy())
        P["srp"].append(torch.norm(o["source_embeddings"],dim=-1).numpy()); P["srl"].append(tgt["source_labels"].numpy())
        P["tpp"].append((torch.sigmoid(o["tp_logits"])>0.5).int().numpy()); P["tpl"].append(tgt["tp_labels"].numpy())
        P["sfp"].append((torch.sigmoid(o["surface_logits"])>0.5).int().numpy()); P["sfl"].append(tgt["surface_labels"].numpy())

C = {k: np.concatenate(v) for k, v in P.items()}
res = {}
res["th_f1"],res["th_acc"] = compute_f1(C["tp"],C["tl"],14)
res["sv_f1"],res["sv_acc"] = compute_f1(C["sp"],C["sl"],5)
res["cf_f1"],res["cf_acc"] = compute_f1(C["cp"],C["cl"],4)
res["src_auc"] = compute_auc_approx(C["srp"],(C["srl"]<4).astype(int))
res["tp_f1"],res["tp_acc"] = compute_binary_f1(C["tpp"],C["tpl"])
res["sf_f1"] = compute_multilabel_f1(C["sfp"],C["sfl"])

for k,v in [("Threat Category F1","th_f1"),("Threat Category Acc","th_acc"),("Severity F1","sv_f1"),("Severity Acc","sv_acc"),("Confidence F1","cf_f1"),("Confidence Acc","cf_acc"),("Source AUC","src_auc"),("True Positive F1","tp_f1"),("True Positive Acc","tp_acc"),("Attack Surface F1","sf_f1")]:
    print(f"  {k:30s} {res[v]:.4f}")

results = {"model":{"name":"DetectionSLM-v3","params":tp},"test_results":res,"history":hist}
with open("results/training_results.json","w") as f: json.dump(results, f, indent=2)
print(f"\n[Saved results/training_results.json]")
