"""
Comprehensive Test Suite — DetectionSLM & Detection Agent
Agentic SOC v3 | Agent #1: Detection
"""
import sys, os, asyncio
import torch, numpy as np
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

class TR:
    def __init__(self): self.p = 0; self.f = 0; self.e = []
    def test(self, n, fn):
        try: fn(); self.p += 1; print(f"  ✓ {n}")
        except Exception as e: self.f += 1; self.e.append((n, str(e))); print(f"  ✗ {n}: {e}")
    def summary(self):
        t = self.p + self.f
        print(f"\n{'='*60}\n  Results: {self.p}/{t} passed ({self.p/t*100:.1f}%)")
        if self.e:
            print("  Failures:")
            for n, e in self.e: print(f"    - {n}: {e}")
        print(f"{'='*60}"); return self.f == 0

r = TR()

from model.detection_slm import DetectionSLM, DetectionSLMConfig, DetectionMultiTaskLoss
from model.tokenizer import DetectionTokenizer
from data.generate_training_data import DetectionDataGenerator
from training.train_slm import DetectionDataset, compute_f1, compute_binary_f1, compute_auc_approx, compute_multilabel_f1
from agent.detection_agent import (
    DetectionAgent, AlertIngestion, ThreatClassifier, AlertCorrelator,
    BeadMemoryInterface, DetectionReportGenerator,
    AlertRecord, DetectionResult, Incident, BeadMemoryEntry,
)

# Small config for tests
SC = lambda: DetectionSLMConfig(vocab_size=256, hidden_size=64, num_hidden_layers=2,
    num_attention_heads=4, intermediate_size=128, max_position_embeddings=32)

# ============================================================================
# 1. MODEL ARCHITECTURE
# ============================================================================
print("\n[1] Model Architecture Tests")

def t01(): c = DetectionSLMConfig(); assert c.vocab_size == 32768 and c.num_threat_categories == 14 and c.num_attack_surfaces == 8
r.test("Config defaults", t01)

def t02(): m = DetectionSLM(SC()); assert sum(p.numel() for p in m.parameters()) > 0
r.test("Model creation", t02)

def t03():
    m = DetectionSLM(SC()); B, L = 4, 16
    o = m(torch.randint(0, 256, (B, L)), torch.ones(B, L, dtype=torch.long))
    assert o["threat_logits"].shape == (B, 14) and o["severity_logits"].shape == (B, 5)
    assert o["confidence_logits"].shape == (B, 4) and o["source_embeddings"].shape == (B, 128)
    assert o["tp_logits"].shape == (B,) and o["surface_logits"].shape == (B, 8)
    assert o["pooled_output"].shape == (B, 64) and o["last_hidden_state"].shape == (B, L, 64)
r.test("Forward shapes", t03)

def t04(): m = DetectionSLM(SC()); m(torch.randint(0,256,(2,8)))["threat_logits"].sum().backward(); assert any(p.grad is not None and p.grad.abs().sum()>0 for p in m.parameters())
r.test("Gradient flow", t04)

def t05():
    m = DetectionSLM(SC()); m.eval(); ids = torch.randint(0,256,(1,8))
    with torch.no_grad():
        o1 = m(ids, torch.ones(1,8,dtype=torch.long))
        o2 = m(ids, torch.tensor([[1,1,1,1,0,0,0,0]], dtype=torch.long))
    assert not torch.allclose(o1["threat_logits"], o2["threat_logits"], atol=1e-3)
r.test("Attention mask effect", t05)

def t06():
    m = DetectionSLM(SC()); m.eval(); ids = torch.randint(0,256,(1,8)); mask = torch.ones(1,8,dtype=torch.long)
    with torch.no_grad():
        o1 = m(ids, mask); o2 = m(ids, mask, torch.tensor([[1,0,1,0,1,0,1,0]], dtype=torch.long))
    assert o1["threat_logits"].shape == o2["threat_logits"].shape
r.test("Anomaly mask", t06)

def t07():
    m = DetectionSLM(SC()); p = m.predict(torch.randint(0,256,(2,8)))
    assert p["threat"].shape == (2,) and p["severity"].shape == (2,) and p["confidence"].shape == (2,)
    assert p["true_positive_prob"].shape == (2,) and p["attack_surfaces"].shape == (2,8) and p["source_embedding"].shape == (2,128)
r.test("Predict output", t07)

def t08(): m = DetectionSLM(SC()); assert 0 < m.get_model_size_mb() < 5
r.test("Model size", t08)

def t09(): m = DetectionSLM(SC()); assert sum(p.numel() for p in m.parameters()) == sum(p.numel() for p in m.parameters() if p.requires_grad)
r.test("All trainable", t09)

def t10():
    m = DetectionSLM(SC()); p = m.predict(torch.randint(0,256,(3,8)))
    assert all(0 <= p["true_positive_prob"][i].item() <= 1 for i in range(3))
    assert all(p["threat_conf"][i].item() >= 0 for i in range(3))
r.test("Predict value ranges", t10)

# ============================================================================
# 2. TOKENIZER
# ============================================================================
print("\n[2] Tokenizer Tests")

def t11(): t = DetectionTokenizer(1024); assert "[ALERT]" in t.token_to_id and "[IPV4]" in t.token_to_id and "[LOLBIN]" in t.token_to_id
r.test("Tokenizer init", t11)

def t12(): t = DetectionTokenizer(512); t.train(["test alert data"], verbose=False); ids = t.encode("alert test"); assert len(ids) > 0 and len(t.decode(ids)) > 0
r.test("Encode/decode", t12)

def t13(): t = DetectionTokenizer(512); t.train(["test"], verbose=False); ids = t.encode("test"); assert ids[0] == t.token_to_id["[CLS]"] and ids[-1] == t.token_to_id["[SEP]"]
r.test("Special tokens", t13)

def t14(): t = DetectionTokenizer(512); t.train(["test"], verbose=False); ids = t.encode("test", max_length=20); assert len(ids) == 20 and ids[-1] == 0
r.test("Padding", t14)

def t15(): t = DetectionTokenizer(512); t.train(["a b c d e f g h"], verbose=False); ids = t.encode("a b c d e f g h", max_length=5); assert len(ids) == 5
r.test("Truncation", t15)

def t16():
    t = DetectionTokenizer(512); t.train(["host 10.0.1.5 scan"], verbose=False)
    ids = t.encode("from 192.168.1.1"); assert t.token_to_id.get("[IPV4]") in ids
r.test("IPv4 detection", t16)

def t17():
    t = DetectionTokenizer(512); t.train(["CRITICAL alert"], verbose=False)
    ids = t.encode("HIGH severity alert"); assert t.token_to_id.get("[SEVERITY]") in ids
r.test("Severity detection", t17)

def t18():
    t = DetectionTokenizer(512); t.train(["powershell.exe ran"], verbose=False)
    ids = t.encode("rundll32 executed"); assert t.token_to_id.get("[LOLBIN]") in ids
r.test("LOLBin detection", t18)

def t19():
    t = DetectionTokenizer(512); t.train(["vuln data"], verbose=False)
    t.save("/tmp/test_det_tok.json"); l = DetectionTokenizer.load("/tmp/test_det_tok.json")
    assert len(l.token_to_id) == len(t.token_to_id); os.remove("/tmp/test_det_tok.json")
r.test("Save/load", t19)

def t20():
    t = DetectionTokenizer(512); t.train(["T1059 technique"], verbose=False)
    ids = t.encode("MITRE T1566"); assert t.token_to_id.get("[MITRE_TID]") in ids
r.test("MITRE TID detection", t20)

# ============================================================================
# 3. DATA GENERATION
# ============================================================================
print("\n[3] Data Generation Tests")

def t21(): g = DetectionDataGenerator(42); assert len(g.THREAT_CATS) == 14 and len(g.SOURCES) == 12
r.test("Generator init", t21)

def t22(): g = DetectionDataGenerator(42); s = g.generate_malware_alert(True); assert "[ALERT]" in s["text"] and s["tp_label"] == 1
r.test("Malware TP", t22)

def t23(): g = DetectionDataGenerator(42); s = g.generate_malware_alert(False); assert s["tp_label"] == 0
r.test("Malware FP", t23)

def t24(): g = DetectionDataGenerator(42); s = g.generate_c2_alert(True); assert "C2" in s["text"] or "beacon" in s["text"]
r.test("C2 alert", t24)

def t25(): g = DetectionDataGenerator(42); s = g.generate_lateral_movement_alert(True); assert "lateral" in s["text"].lower()
r.test("Lateral alert", t25)

def t26(): g = DetectionDataGenerator(42); s = g.generate_phishing_alert(True); assert s["threat_label"] == 6
r.test("Phishing alert", t26)

def t27(): g = DetectionDataGenerator(42); s = g.generate_brute_force_alert(True); assert "brute" in s["text"].lower()
r.test("Brute force alert", t27)

def t28(): g = DetectionDataGenerator(42); s = g.generate_privilege_escalation_alert(True); assert s["threat_label"] == 8
r.test("Privesc alert", t28)

def t29(): g = DetectionDataGenerator(42); s = g.generate_exfiltration_alert(True); assert s["severity_label"] in (0, 1)
r.test("Exfil alert", t29)

def t30(): g = DetectionDataGenerator(42); s = g.generate_web_attack_alert(True); assert s["surface_labels"] == [0,0,0,0,0,1,0,0]
r.test("Web attack surface", t30)

def t31(): g = DetectionDataGenerator(42); s = g.generate_recon_alert(); assert s["threat_label"] == 13
r.test("Recon alert", t31)

def t32(): g = DetectionDataGenerator(42); s = g.generate_false_positive(); assert s["tp_label"] == 0 and s["severity_label"] == 4
r.test("False positive", t32)

def t33():
    g = DetectionDataGenerator(42); d = g.generate_dataset()
    assert len(d) > 10000; tp = sum(1 for s in d if s["tp_label"] == 1)
    assert 0 < tp < len(d)
r.test("Full dataset", t33)

def t34():
    g = DetectionDataGenerator(42); d = g.generate_dataset()
    for s in d[:500]:
        assert 0 <= s["threat_label"] <= 13 and 0 <= s["severity_label"] <= 4
        assert 0 <= s["confidence_label"] <= 3 and s["tp_label"] in (0, 1)
        assert len(s["surface_labels"]) == 8 and all(v in (0,1) for v in s["surface_labels"])
r.test("Label ranges", t34)

# ============================================================================
# 4. TRAINING PIPELINE
# ============================================================================
print("\n[4] Training Pipeline Tests")

def t35():
    g = DetectionDataGenerator(42); data = g.generate_dataset()[:100]
    t = DetectionTokenizer(512); t.train([s["text"] for s in data], verbose=False)
    ds = DetectionDataset(data, t, 32); item = ds[0]
    assert item["input_ids"].shape == (32,) and item["surface_labels"].shape == (8,)
r.test("Dataset item", t35)

def t36():
    g = DetectionDataGenerator(42); data = g.generate_dataset()[:50]
    t = DetectionTokenizer(512); t.train([s["text"] for s in data], verbose=False)
    ds = DetectionDataset(data, t, 16); item = ds[0]
    assert item["input_ids"].dtype == torch.long and item["tp_labels"].dtype == torch.long
r.test("Dataset dtypes", t36)

def t37(): p = np.array([0,1,2,0,1,2]); l = np.array([0,1,2,0,0,2]); f1, acc = compute_f1(p, l, 3); assert 0 <= f1 <= 1 and 0 <= acc <= 1
r.test("compute_f1", t37)

def t38(): p = np.array([1,1,0,0]); l = np.array([1,0,0,1]); f1, acc = compute_binary_f1(p, l); assert 0 <= f1 <= 1
r.test("compute_binary_f1", t38)

def t39(): p = np.array([[1,0,1],[0,1,0]]); l = np.array([[1,0,0],[0,1,1]]); f1 = compute_multilabel_f1(p, l); assert 0 <= f1 <= 1
r.test("compute_multilabel_f1", t39)

def t40(): s = np.array([0.9,0.8,0.3,0.1]); l = np.array([1,1,0,0]); auc = compute_auc_approx(s, l); assert auc > 0.8
r.test("compute_auc_approx", t40)

# ============================================================================
# 5. MULTI-TASK LOSS
# ============================================================================
print("\n[5] Multi-Task Loss Tests")

def t41(): c = DetectionSLMConfig(); loss = DetectionMultiTaskLoss(c); assert loss.w["threat"] == 0.25 and loss.w["tp"] == 0.15
r.test("Loss creation", t41)

def t42():
    c = SC(); m = DetectionSLM(c); lf = DetectionMultiTaskLoss(c); B = 8
    o = m(torch.randint(0,256,(B,16)))
    tgt = {"threat_labels":torch.randint(0,14,(B,)),"severity_labels":torch.randint(0,5,(B,)),
           "confidence_labels":torch.randint(0,4,(B,)),"source_labels":torch.randint(0,8,(B,)),
           "tp_labels":torch.randint(0,2,(B,)),"surface_labels":torch.randint(0,2,(B,8))}
    L = lf(o, tgt); assert "total" in L and L["total"].requires_grad
r.test("Loss forward", t42)

def t43():
    c = SC(); m = DetectionSLM(c); lf = DetectionMultiTaskLoss(c); B = 4
    o = m(torch.randint(0,256,(B,8)))
    tgt = {"threat_labels":torch.randint(0,14,(B,)),"severity_labels":torch.randint(0,5,(B,)),
           "confidence_labels":torch.randint(0,4,(B,)),"source_labels":torch.randint(0,8,(B,)),
           "tp_labels":torch.randint(0,2,(B,)),"surface_labels":torch.randint(0,2,(B,8))}
    lf(o, tgt)["total"].backward(); assert any(p.grad is not None for p in m.parameters())
r.test("Loss backward", t43)

def t44():
    c = SC(); m = DetectionSLM(c); lf = DetectionMultiTaskLoss(c); B = 4
    o = m(torch.randint(0,256,(B,8)))
    tgt = {"threat_labels":torch.randint(0,14,(B,)),"severity_labels":torch.randint(0,5,(B,)),
           "confidence_labels":torch.randint(0,4,(B,)),"source_labels":torch.randint(0,8,(B,)),
           "tp_labels":torch.randint(0,2,(B,)),"surface_labels":torch.randint(0,2,(B,8))}
    L = lf(o, tgt)
    assert all(k in L for k in ["threat","severity","confidence","source","tp","surface","total"])
r.test("All loss components", t44)

# ============================================================================
# 6. AGENT ORCHESTRATION
# ============================================================================
print("\n[6] Agent Tests")

def t45(): a = DetectionAgent(); s = a.get_agent_status(); assert s["agent_number"] == 1 and s["status"] == "operational"
r.test("Agent init", t45)

def t46():
    a = DetectionAgent()
    inc = asyncio.get_event_loop().run_until_complete(
        a.execute_detection([{"text":"[ALERT] Malware CRITICAL on host","source":"EDR"}], "D-001"))
    assert inc.total_alerts == 1 and inc.incident_id.startswith("INC-")
r.test("Agent detection", t46)

def t47():
    a = DetectionAgent()
    inc = asyncio.get_event_loop().run_until_complete(
        a.execute_detection([{"text":"[ALERT] C2 beacon","source":"NDR"}], bead_chain_id="c-1"))
    assert len(a.bead_memory.query_chain("c-1")) == 1
r.test("Agent bead memory", t47)

def t48():
    a = DetectionAgent()
    inc = asyncio.get_event_loop().run_until_complete(
        a.execute_detection([{"text":"[ALERT] Malware CRITICAL","source":"EDR"}]))
    rpt = a.get_report(inc.incident_id)
    assert rpt is not None and "executive_summary" in rpt and "top_detections" in rpt
r.test("Agent report", t48)

def t49():
    a = DetectionAgent()
    for i in range(3):
        asyncio.get_event_loop().run_until_complete(
            a.execute_detection([{"text":f"[ALERT] event {i}"}], f"D-{i}"))
    assert a.analysis_count == 3 and len(a.incidents) == 3
r.test("Multi-campaign", t49)

# ============================================================================
# 7. INGESTION
# ============================================================================
print("\n[7] Ingestion Tests")

def t50(): ing = AlertIngestion(); a = ing.ingest("[ALERT] malware", "EDR"); assert a.alert_id.startswith("AL-")
r.test("Ingestion", t50)

def t51(): ing = AlertIngestion(); ing.ingest("a1"); ing.ingest("a2"); assert len(ing.get_all()) == 2
r.test("Ingestion store", t51)

# ============================================================================
# 8. CLASSIFIER
# ============================================================================
print("\n[8] Classifier Tests")

def t52(): cl = ThreatClassifier(); a = AlertRecord(raw_data="CRITICAL malware detected. Emotet."); d = cl.classify(a); assert d.threat_category == "malware_execution"
r.test("Heuristic malware", t52)

def t53(): cl = ThreatClassifier(); a = AlertRecord(raw_data="C2 beacon HTTPS traffic"); d = cl.classify(a); assert d.threat_category == "command_and_control"
r.test("Heuristic C2", t53)

def t54(): cl = ThreatClassifier(); a = AlertRecord(raw_data="Phishing email detected"); d = cl.classify(a); assert d.threat_category == "phishing"
r.test("Heuristic phishing", t54)

def t55(): cl = ThreatClassifier(); a = AlertRecord(raw_data="SQL injection WAF block"); d = cl.classify(a); assert d.threat_category == "web_attack"
r.test("Heuristic web attack", t55)

def t56(): cl = ThreatClassifier(); a = AlertRecord(raw_data="Lateral movement SMB"); d = cl.classify(a); assert d.threat_category == "lateral_movement"
r.test("Heuristic lateral", t56)

def t57(): cl = ThreatClassifier(); a = AlertRecord(raw_data="Brute force SSH 500 attempts"); d = cl.classify(a); assert d.threat_category == "brute_force"
r.test("Heuristic brute force", t57)

def t58(): cl = ThreatClassifier(); a = AlertRecord(raw_data="Confirmed malware match"); d = cl.classify(a); assert d.detection_confidence == "confirmed" and d.true_positive_prob > 0.7
r.test("Heuristic confirmed confidence", t58)

def t59(): cl = ThreatClassifier(); a = AlertRecord(raw_data="False positive benign legitimate"); d = cl.classify(a); assert d.true_positive_prob < 0.3
r.test("Heuristic FP detection", t59)

def t60(): cl = ThreatClassifier(); a = AlertRecord(raw_data="Cloud AWS anomaly"); d = cl.classify(a); assert "cloud" in d.attack_surfaces
r.test("Heuristic surface - cloud", t60)

def t61(): cl = ThreatClassifier(); a = AlertRecord(raw_data="EDR endpoint malware host"); d = cl.classify(a); assert "endpoint" in d.attack_surfaces
r.test("Heuristic surface - endpoint", t61)

# ============================================================================
# 9. CORRELATOR
# ============================================================================
print("\n[9] Correlator Tests")

def t62():
    co = AlertCorrelator()
    dets = [DetectionResult(threat_category="malware_execution", severity="critical", true_positive_prob=0.9, attack_surfaces=["endpoint"], confidence_score=0.8),
            DetectionResult(threat_category="c2", severity="high", true_positive_prob=0.8, attack_surfaces=["network"], confidence_score=0.7)]
    inc = co.correlate(dets)
    assert inc.total_alerts == 2 and inc.critical_count == 2 and inc.true_positive_count == 2
r.test("Correlator", t62)

def t63():
    co = AlertCorrelator()
    dets = [DetectionResult(true_positive_prob=0.9, attack_surfaces=["endpoint"]),
            DetectionResult(true_positive_prob=0.2, attack_surfaces=["network"])]
    inc = co.correlate(dets)
    assert inc.true_positive_count == 1 and inc.false_positive_count == 1
r.test("TP/FP split", t63)

def t64(): co = AlertCorrelator(); inc = co.correlate([]); assert inc.total_alerts == 0
r.test("Correlator empty", t64)

# ============================================================================
# 10. BEAD MEMORY
# ============================================================================
print("\n[10] Bead Memory Tests")

def t65():
    bm = BeadMemoryInterface(); inc = Incident(detections=[DetectionResult()], total_alerts=1, critical_count=1)
    b = bm.create_bead(inc, "c1"); assert b.bead_id.startswith("BEAD-") and b.agent_source == "detection"
r.test("Bead creation", t65)

def t66():
    bm = BeadMemoryInterface()
    bm.create_bead(Incident(), "A"); bm.create_bead(Incident(), "A"); bm.create_bead(Incident(), "B")
    assert len(bm.query_chain("A")) == 2 and len(bm.query_chain("B")) == 1
r.test("Bead chain query", t66)

def t67():
    bm = BeadMemoryInterface()
    inc = Incident(detections=[DetectionResult(alert_id="AL-TEST")]); bm.create_bead(inc, "c1")
    assert len(bm.query_by_entity("AL-TEST")) == 1
r.test("Bead entity query", t67)

# ============================================================================
# 11. REPORT
# ============================================================================
print("\n[11] Report Tests")

def t68():
    rg = DetectionReportGenerator()
    inc = Incident(detections=[DetectionResult(severity="critical",true_positive_prob=0.9,threat_category="malware_execution")],
                   total_alerts=1, critical_count=1, true_positive_count=1, false_positive_count=0,
                   threat_categories=["malware_execution"], attack_surfaces=["endpoint"], mean_confidence=0.8)
    rpt = rg.generate(inc)
    assert rpt["report_id"].startswith("DR-") and rpt["tp_rate"] == 1.0
r.test("Report generation", t68)

# ============================================================================
# 12. INTEGRATION
# ============================================================================
print("\n[12] Integration Tests")

def t69():
    c = SC(); m = DetectionSLM(c); t = DetectionTokenizer(256); t.train(["alert malware critical"], verbose=False)
    a = DetectionAgent(model=m, tokenizer=t)
    assert a.get_agent_status()["model_loaded"] == True
    inc = asyncio.get_event_loop().run_until_complete(
        a.execute_detection([{"text":"alert malware critical"}], "MODEL"))
    assert inc.total_alerts == 1
r.test("Model-agent integration", t69)

def t70():
    a = DetectionAgent()
    alerts = [
        {"text":"[ALERT] EDR: Malware CRITICAL. Emotet. powershell.exe.","source":"CrowdStrike"},
        {"text":"[ALERT] NDR: C2 beacon HTTPS 60s interval. HIGH.","source":"Zeek"},
        {"text":"[ALERT] Phishing confirmed. Malicious URL. 25 recipients.","source":"Proofpoint"},
        {"text":"[ALERT] Brute force SSH 500 attempts. HIGH.","source":"Splunk"},
        {"text":"[ALERT] Legitimate admin RDP. Authorized. INFO.","source":"Splunk"},
    ]
    inc = asyncio.get_event_loop().run_until_complete(a.execute_detection(alerts, "E2E", "chain-e2e"))
    assert inc.total_alerts == 5 and inc.true_positive_count > 0
    rpt = a.get_report(inc.incident_id); assert rpt is not None
    assert len(a.bead_memory.query_chain("chain-e2e")) == 1
r.test("Full E2E pipeline", t70)

# ============================================================================
# 13. DATA MODELS
# ============================================================================
print("\n[13] Data Model Tests")

def t71(): a = AlertRecord(); assert a.alert_id.startswith("AL-") and a.timestamp != ""
r.test("AlertRecord", t71)

def t72(): d = DetectionResult(); assert d.detection_id.startswith("DT-")
r.test("DetectionResult", t72)

def t73(): i = Incident(); assert i.incident_id.startswith("INC-")
r.test("Incident", t73)

def t74(): b = BeadMemoryEntry(); assert b.bead_id.startswith("BEAD-") and b.agent_source == "detection"
r.test("BeadMemoryEntry", t74)

def t75():
    c = DetectionSLMConfig()
    assert len(c.THREAT_CATEGORIES) == 14 and c.THREAT_CATEGORIES[0] == "malware_execution"
    assert len(c.ATTACK_SURFACES) == 8 and c.ATTACK_SURFACES[0] == "endpoint"
r.test("Config maps", t75)

# ============================================================================
success = r.summary()
sys.exit(0 if success else 1)
