"""
DetectionSLM — Custom Small Language Model for Threat Detection
Agentic SOC v3 | Agent #1: Detection Agent

Architecture:
  - Custom Transformer Encoder
  - 46.5M parameters (production)
  - 6 encoder layers, 512 hidden, 8 heads
  - RoPE positional encoding
  - Anomaly-boosted attention (amplifies abnormal signal tokens)
  - 6 multi-task heads

Multi-Task Heads:
  1. Threat Category      — 14 classes (malware, intrusion, phishing, etc.)
  2. Alert Severity       — 5 levels (Critical/High/Medium/Low/Info)
  3. Detection Confidence — 4 levels (Confirmed/High/Medium/Low)
  4. Source Context Embed — 128-dim contrastive (event source clustering)
  5. True Positive Prob   — Binary (true positive vs false positive)
  6. Attack Surface       — 8 multi-label (endpoint/network/cloud/email/identity/web/iot/mobile)
"""

import math, torch, torch.nn as nn, torch.nn.functional as F
from dataclasses import dataclass, field
from typing import Dict, Optional


@dataclass
class DetectionSLMConfig:
    vocab_size: int = 32768
    hidden_size: int = 512
    num_hidden_layers: int = 6
    num_attention_heads: int = 8
    intermediate_size: int = 2048
    hidden_dropout_prob: float = 0.1
    attention_probs_dropout_prob: float = 0.1
    max_position_embeddings: int = 1024
    layer_norm_eps: float = 1e-6
    rope_theta: float = 10000.0

    num_threat_categories: int = 14
    num_severity_levels: int = 5
    num_confidence_levels: int = 4
    source_embed_dim: int = 128
    num_attack_surfaces: int = 8

    THREAT_CATEGORIES: Dict[int, str] = field(default_factory=lambda: {
        0: "malware_execution", 1: "ransomware", 2: "command_and_control",
        3: "lateral_movement", 4: "credential_theft", 5: "data_exfiltration",
        6: "phishing", 7: "brute_force", 8: "privilege_escalation",
        9: "insider_threat", 10: "web_attack", 11: "denial_of_service",
        12: "policy_violation", 13: "reconnaissance",
    })
    SEVERITY_LEVELS: Dict[int, str] = field(default_factory=lambda: {
        0: "critical", 1: "high", 2: "medium", 3: "low", 4: "informational",
    })
    CONFIDENCE_LEVELS: Dict[int, str] = field(default_factory=lambda: {
        0: "confirmed", 1: "high", 2: "medium", 3: "low",
    })
    ATTACK_SURFACES: Dict[int, str] = field(default_factory=lambda: {
        0: "endpoint", 1: "network", 2: "cloud", 3: "email",
        4: "identity", 5: "web", 6: "iot", 7: "mobile",
    })


class RotaryEmbedding(nn.Module):
    def __init__(self, dim, max_seq=1024, theta=10000.0):
        super().__init__()
        inv = 1.0 / (theta ** (torch.arange(0, dim, 2).float() / dim))
        self.register_buffer("inv_freq", inv)

    def forward(self, x):
        seq = x.shape[1]
        t = torch.arange(seq, device=x.device, dtype=self.inv_freq.dtype)
        freqs = torch.outer(t, self.inv_freq)
        emb = torch.cat((freqs, freqs), dim=-1)
        return emb.cos(), emb.sin()


def rotate_half(x):
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat((-x2, x1), dim=-1)


def apply_rotary(q, k, cos, sin):
    cos = cos.unsqueeze(0).unsqueeze(0)
    sin = sin.unsqueeze(0).unsqueeze(0)
    return (q * cos) + (rotate_half(q) * sin), (k * cos) + (rotate_half(k) * sin)


class AnomalyBoostedAttention(nn.Module):
    """Multi-head attention with anomaly-signal boost for threat detection tokens."""
    def __init__(self, config):
        super().__init__()
        self.num_heads = config.num_attention_heads
        self.head_dim = config.hidden_size // config.num_attention_heads
        self.scale = self.head_dim ** -0.5
        self.q = nn.Linear(config.hidden_size, config.hidden_size)
        self.k = nn.Linear(config.hidden_size, config.hidden_size)
        self.v = nn.Linear(config.hidden_size, config.hidden_size)
        self.out = nn.Linear(config.hidden_size, config.hidden_size)
        self.rotary = RotaryEmbedding(self.head_dim, config.max_position_embeddings, config.rope_theta)
        self.drop = nn.Dropout(config.attention_probs_dropout_prob)
        self.anomaly_boost = nn.Parameter(torch.zeros(1, config.num_attention_heads, 1, 1))

    def forward(self, x, attn_mask=None, anomaly_mask=None):
        B, L, _ = x.shape
        q = self.q(x).view(B, L, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k(x).view(B, L, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v(x).view(B, L, self.num_heads, self.head_dim).transpose(1, 2)
        cos, sin = self.rotary(x)
        q, k = apply_rotary(q, k, cos[:L], sin[:L])
        w = torch.matmul(q, k.transpose(-2, -1)) * self.scale
        if anomaly_mask is not None:
            w = w + anomaly_mask.unsqueeze(1).unsqueeze(2).float() * self.anomaly_boost
        if attn_mask is not None:
            w = w + (1.0 - attn_mask.unsqueeze(1).unsqueeze(2).float()) * -1e9
        w = self.drop(F.softmax(w, dim=-1))
        return self.out(torch.matmul(w, v).transpose(1, 2).contiguous().view(B, L, -1))


class GatedFFN(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.gate = nn.Linear(config.hidden_size, config.intermediate_size)
        self.up = nn.Linear(config.hidden_size, config.intermediate_size)
        self.down = nn.Linear(config.intermediate_size, config.hidden_size)
        self.drop = nn.Dropout(config.hidden_dropout_prob)

    def forward(self, x):
        return self.drop(self.down(F.gelu(self.gate(x)) * self.up(x)))


class DetectionEncoderLayer(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.n1 = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.attn = AnomalyBoostedAttention(config)
        self.n2 = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.ffn = GatedFFN(config)
        self.drop = nn.Dropout(config.hidden_dropout_prob)

    def forward(self, x, attn_mask=None, anomaly_mask=None):
        x = self.drop(self.attn(self.n1(x), attn_mask, anomaly_mask)) + x
        return self.ffn(self.n2(x)) + x


# ============================================================================
# TASK HEADS
# ============================================================================

class ThreatCategoryHead(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.d = nn.Linear(c.hidden_size, c.hidden_size)
        self.n = nn.LayerNorm(c.hidden_size, eps=c.layer_norm_eps)
        self.o = nn.Linear(c.hidden_size, c.num_threat_categories)
    def forward(self, p): return self.o(self.n(F.gelu(self.d(p))))


class SeverityHead(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.d = nn.Linear(c.hidden_size, c.hidden_size // 2)
        self.o = nn.Linear(c.hidden_size // 2, c.num_severity_levels)
    def forward(self, p): return self.o(F.gelu(self.d(p)))


class ConfidenceHead(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.d = nn.Linear(c.hidden_size, c.hidden_size // 2)
        self.o = nn.Linear(c.hidden_size // 2, c.num_confidence_levels)
    def forward(self, p): return self.o(F.gelu(self.d(p)))


class SourceContextHead(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.proj = nn.Linear(c.hidden_size, c.source_embed_dim)
        self.n = nn.LayerNorm(c.source_embed_dim, eps=c.layer_norm_eps)
    def forward(self, p): return self.n(self.proj(p))


class TruePositiveHead(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.d = nn.Linear(c.hidden_size, c.hidden_size // 4)
        self.o = nn.Linear(c.hidden_size // 4, 1)
    def forward(self, p): return self.o(F.gelu(self.d(p))).squeeze(-1)


class AttackSurfaceHead(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.d = nn.Linear(c.hidden_size, c.hidden_size)
        self.o = nn.Linear(c.hidden_size, c.num_attack_surfaces)
    def forward(self, p): return self.o(F.gelu(self.d(p)))


# ============================================================================
# DETECTION SLM — MAIN MODEL
# ============================================================================

class DetectionSLM(nn.Module):
    """Multi-task transformer for threat detection. 46.5M params (production)."""
    def __init__(self, config=None):
        super().__init__()
        self.config = config or DetectionSLMConfig()
        c = self.config
        self.tok_emb = nn.Embedding(c.vocab_size, c.hidden_size, padding_idx=0)
        self.emb_norm = nn.LayerNorm(c.hidden_size, eps=c.layer_norm_eps)
        self.emb_drop = nn.Dropout(c.hidden_dropout_prob)
        self.layers = nn.ModuleList([DetectionEncoderLayer(c) for _ in range(c.num_hidden_layers)])
        self.final_norm = nn.LayerNorm(c.hidden_size, eps=c.layer_norm_eps)
        self.pooler = nn.Sequential(nn.Linear(c.hidden_size, c.hidden_size), nn.Tanh())

        self.threat_head = ThreatCategoryHead(c)
        self.severity_head = SeverityHead(c)
        self.confidence_head = ConfidenceHead(c)
        self.source_head = SourceContextHead(c)
        self.tp_head = TruePositiveHead(c)
        self.surface_head = AttackSurfaceHead(c)

        self.apply(self._init_weights)
        tp = sum(p.numel() for p in self.parameters())
        print(f"[DetectionSLM] Total parameters: {tp:,} ({tp/1e6:.1f}M)")
        print(f"[DetectionSLM] Trainable: {sum(p.numel() for p in self.parameters() if p.requires_grad):,}")

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            torch.nn.init.xavier_uniform_(m.weight)
            if m.bias is not None: torch.nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Embedding):
            torch.nn.init.normal_(m.weight, std=0.02)
            if m.padding_idx is not None: m.weight.data[m.padding_idx].zero_()
        elif isinstance(m, nn.LayerNorm):
            torch.nn.init.ones_(m.weight); torch.nn.init.zeros_(m.bias)

    def get_model_size_mb(self):
        return sum(p.numel() * p.element_size() for p in self.parameters()) / (1024 * 1024)

    def forward(self, input_ids, attention_mask=None, anomaly_mask=None):
        h = self.emb_drop(self.emb_norm(self.tok_emb(input_ids)))
        for layer in self.layers:
            h = layer(h, attention_mask, anomaly_mask)
        h = self.final_norm(h)
        p = self.pooler(h[:, 0])
        return {
            "threat_logits": self.threat_head(p),
            "severity_logits": self.severity_head(p),
            "confidence_logits": self.confidence_head(p),
            "source_embeddings": self.source_head(p),
            "tp_logits": self.tp_head(p),
            "surface_logits": self.surface_head(p),
            "pooled_output": p, "last_hidden_state": h,
        }

    def predict(self, input_ids, attention_mask=None, anomaly_mask=None):
        self.eval()
        with torch.no_grad():
            o = self.forward(input_ids, attention_mask, anomaly_mask)
        tp = F.softmax(o["threat_logits"], -1)
        svp = F.softmax(o["severity_logits"], -1)
        cp = F.softmax(o["confidence_logits"], -1)
        return {
            "threat": tp.argmax(-1), "threat_conf": tp.max(-1).values,
            "severity": svp.argmax(-1), "severity_conf": svp.max(-1).values,
            "confidence": cp.argmax(-1), "confidence_conf": cp.max(-1).values,
            "source_embedding": o["source_embeddings"],
            "true_positive_prob": torch.sigmoid(o["tp_logits"]),
            "attack_surfaces": (torch.sigmoid(o["surface_logits"]) > 0.5).int(),
            "surface_probs": torch.sigmoid(o["surface_logits"]),
        }


class DetectionMultiTaskLoss(nn.Module):
    def __init__(self, config, weights=None):
        super().__init__()
        self.w = weights or {"threat": 0.25, "severity": 0.20, "confidence": 0.15,
                             "source": 0.10, "tp": 0.15, "surface": 0.15}
        self.threat_loss = nn.CrossEntropyLoss(label_smoothing=0.1)
        self.severity_loss = nn.CrossEntropyLoss(label_smoothing=0.05)
        self.confidence_loss = nn.CrossEntropyLoss(label_smoothing=0.05)
        self.tp_loss = nn.BCEWithLogitsLoss()
        self.surface_loss = nn.BCEWithLogitsLoss()
        self.temp = 0.07

    def contrastive(self, emb, labels):
        emb = F.normalize(emb, p=2, dim=-1)
        sim = torch.matmul(emb, emb.T) / self.temp
        B = labels.size(0)
        pos = (labels.unsqueeze(0) == labels.unsqueeze(1)) & ~torch.eye(B, dtype=torch.bool, device=labels.device)
        diag = ~torch.eye(B, dtype=torch.bool, device=labels.device)
        exp = torch.exp(sim) * diag.float()
        return -(torch.log((exp * pos.float()).sum(-1) / (exp.sum(-1) + 1e-8) + 1e-8)).mean()

    def forward(self, outputs, targets):
        L = {}
        if "threat_labels" in targets:
            L["threat"] = self.threat_loss(outputs["threat_logits"], targets["threat_labels"])
        if "severity_labels" in targets:
            L["severity"] = self.severity_loss(outputs["severity_logits"], targets["severity_labels"])
        if "confidence_labels" in targets:
            L["confidence"] = self.confidence_loss(outputs["confidence_logits"], targets["confidence_labels"])
        if "source_labels" in targets:
            L["source"] = self.contrastive(outputs["source_embeddings"], targets["source_labels"])
        if "tp_labels" in targets:
            L["tp"] = self.tp_loss(outputs["tp_logits"], targets["tp_labels"].float())
        if "surface_labels" in targets:
            L["surface"] = self.surface_loss(outputs["surface_logits"], targets["surface_labels"].float())
        L["total"] = sum(self.w.get(n, 0.1) * l for n, l in L.items())
        return L
