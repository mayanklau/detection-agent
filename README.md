# DetectionSLM v3 — Detection Agent

**Agentic SOC v3 | Agent #1: Threat Detection**

Custom 46.5M parameter Small Language Model with 6 multi-task heads for automated threat classification, severity assessment, detection confidence scoring, false positive filtering, and attack surface mapping from raw security telemetry.

## Architecture

```
DetectionAgent (Orchestrator)
├── AlertIngestion           → Ingest EDR/SIEM/NDR/email/cloud alerts
├── ThreatClassifier         → SLM-powered threat category classification
├── SeverityAssessor         → Impact severity scoring (5 levels)
├── ConfidenceEstimator      → Detection confidence + FP probability
├── AttackSurfaceMapper      → Multi-label attack surface identification
├── AlertCorrelator          → Group related alerts into incidents
├── BeadMemoryInterface      → Cross-agent correlation
└── DetectionReportGenerator → Alert summaries, TP/FP metrics
```

## 6 Multi-Task Heads

| # | Task | Classes | Loss | Weight |
|---|------|---------|------|--------|
| 1 | Threat Category | 14 (malware, C2, phishing...) | CE+LS 0.1 | 0.25 |
| 2 | Alert Severity | 5 (Critical→Info) | CE+LS 0.05 | 0.20 |
| 3 | Detection Confidence | 4 (Confirmed→Low) | CE+LS 0.05 | 0.15 |
| 4 | Source Context | 128-dim contrastive | InfoNCE τ=0.07 | 0.10 |
| 5 | True Positive | Binary (TP vs FP) | BCE | 0.15 |
| 6 | Attack Surface | 8 multi-label | BCE | 0.15 |

## 14 Threat Categories

Malware, Ransomware, C2, Lateral Movement, Credential Theft,
Exfiltration, Phishing, Brute Force, Privilege Escalation,
Insider Threat, Web Attack, DoS, Policy Violation, Reconnaissance

## 8 Attack Surfaces

Endpoint, Network, Cloud, Email, Identity, Web, IoT, Mobile

## Quick Start

```python
from agent.detection_agent import DetectionAgent
import asyncio

agent = DetectionAgent()
alerts = [
    {"text": "[ALERT] EDR: Malware CRITICAL. Emotet on WS-15.", "source": "CrowdStrike"},
    {"text": "[ALERT] NDR: C2 beacon HTTPS 60s interval.", "source": "Zeek"},
]
incident = asyncio.run(agent.execute_detection(alerts, bead_chain_id="chain-1"))
report = agent.get_report(incident.incident_id)
```

## Key Feature: Anomaly-Boosted Attention

Novel attention mechanism with learnable anomaly signal bias — amplifies
attention on threat-indicative tokens (LOLBins, suspicious IPs, known-bad
hashes) while maintaining context from normal baseline events.

## Integration Points

- **Input**: EDR, SIEM, NDR, email gateway, cloud security, IAM alerts
- **Bead Memory**: Writes detection events, reads context from other agents
- **Output**: Incidents to Triage Agent (#2), IOCs to Threat Intel (#3)
- **75/75 tests passing** | Run `python run_training.py` to train
