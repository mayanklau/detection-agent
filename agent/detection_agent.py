"""
Detection Agent — Production Orchestrator
Agentic SOC v3 | Agent #1: Detection

Agent Architecture:
  DetectionAgent (Orchestrator)
  ├── AlertIngestion           → Ingest EDR/SIEM/NDR/email/cloud alerts
  ├── ThreatClassifier         → SLM-powered threat category classification
  ├── SeverityAssessor         → Impact severity scoring
  ├── ConfidenceEstimator      → Detection confidence / FP probability
  ├── AttackSurfaceMapper      → Multi-label attack surface identification
  ├── AlertCorrelator          → Group related alerts into incidents
  ├── BeadMemoryInterface      → Cross-agent correlation
  └── DetectionReportGenerator → Alert summaries, detection metrics
"""

import uuid, logging, re
from datetime import datetime, timezone
from dataclasses import dataclass, field
from typing import Dict, List, Optional
from enum import Enum

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("DetectionAgent")


class ThreatCategory(Enum):
    MALWARE = 0; RANSOMWARE = 1; C2 = 2; LATERAL = 3; CRED_THEFT = 4
    EXFIL = 5; PHISHING = 6; BRUTE_FORCE = 7; PRIVESC = 8; INSIDER = 9
    WEB_ATTACK = 10; DOS = 11; POLICY = 12; RECON = 13


@dataclass
class AlertRecord:
    alert_id: str = ""
    raw_data: str = ""
    source: str = ""
    timestamp: str = ""
    metadata: Dict = field(default_factory=dict)
    def __post_init__(self):
        if not self.alert_id: self.alert_id = f"AL-{uuid.uuid4().hex[:8].upper()}"
        if not self.timestamp: self.timestamp = datetime.now(timezone.utc).isoformat()


@dataclass
class DetectionResult:
    detection_id: str = ""
    alert_id: str = ""
    threat_category: str = "unknown"
    threat_confidence: float = 0.0
    severity: str = "medium"
    severity_confidence: float = 0.0
    detection_confidence: str = "medium"
    confidence_score: float = 0.0
    true_positive_prob: float = 0.5
    attack_surfaces: List[str] = field(default_factory=list)
    source_embedding: List[float] = field(default_factory=list)
    correlated_alerts: List[str] = field(default_factory=list)
    def __post_init__(self):
        if not self.detection_id: self.detection_id = f"DT-{uuid.uuid4().hex[:8].upper()}"


@dataclass
class Incident:
    incident_id: str = ""
    detections: List[DetectionResult] = field(default_factory=list)
    total_alerts: int = 0
    critical_count: int = 0
    true_positive_count: int = 0
    false_positive_count: int = 0
    attack_surfaces: List[str] = field(default_factory=list)
    threat_categories: List[str] = field(default_factory=list)
    mean_confidence: float = 0.0
    def __post_init__(self):
        if not self.incident_id: self.incident_id = f"INC-{uuid.uuid4().hex[:8].upper()}"


@dataclass
class BeadMemoryEntry:
    bead_id: str = ""
    chain_id: str = ""
    agent_source: str = "detection"
    event_type: str = "threat_detection"
    timestamp: str = ""
    severity: str = "medium"
    confidence: float = 0.0
    related_entities: List[str] = field(default_factory=list)
    context: Dict = field(default_factory=dict)
    def __post_init__(self):
        if not self.bead_id: self.bead_id = f"BEAD-{uuid.uuid4().hex[:10].upper()}"
        if not self.timestamp: self.timestamp = datetime.now(timezone.utc).isoformat()


# ============================================================================
# SUB-COMPONENTS
# ============================================================================

class AlertIngestion:
    def __init__(self):
        self.alerts: Dict[str, AlertRecord] = {}

    def ingest(self, raw_data, source="", metadata=None):
        alert = AlertRecord(raw_data=raw_data, source=source, metadata=metadata or {})
        self.alerts[alert.alert_id] = alert
        logger.info(f"Ingested: {alert.alert_id} source={source}")
        return alert

    def get_all(self): return list(self.alerts.values())


class ThreatClassifier:
    THREAT_NAMES = [
        "malware_execution","ransomware","command_and_control","lateral_movement",
        "credential_theft","data_exfiltration","phishing","brute_force",
        "privilege_escalation","insider_threat","web_attack","denial_of_service",
        "policy_violation","reconnaissance",
    ]
    SEVERITY_NAMES = ["critical","high","medium","low","informational"]
    CONFIDENCE_NAMES = ["confirmed","high","medium","low"]
    SURFACE_NAMES = ["endpoint","network","cloud","email","identity","web","iot","mobile"]

    def __init__(self, model=None, tokenizer=None):
        self.model = model; self.tokenizer = tokenizer

    def classify(self, alert):
        if self.model and self.tokenizer: return self._slm_classify(alert)
        return self._heuristic_classify(alert)

    def _slm_classify(self, alert):
        import torch
        ids = self.tokenizer.encode(alert.raw_data, add_special_tokens=True, max_length=256)
        t = torch.tensor([ids], dtype=torch.long)
        m = torch.tensor([[1 if i != 0 else 0 for i in ids]], dtype=torch.long)
        p = self.model.predict(t, m)
        ti = p["threat"][0].item(); si = p["severity"][0].item(); ci = p["confidence"][0].item()
        sf = p["attack_surfaces"][0].tolist()
        return DetectionResult(
            alert_id=alert.alert_id,
            threat_category=self.THREAT_NAMES[ti], threat_confidence=p["threat_conf"][0].item(),
            severity=self.SEVERITY_NAMES[si], severity_confidence=p["severity_conf"][0].item(),
            detection_confidence=self.CONFIDENCE_NAMES[ci], confidence_score=p["confidence_conf"][0].item(),
            true_positive_prob=p["true_positive_prob"][0].item(),
            attack_surfaces=[self.SURFACE_NAMES[i] for i, v in enumerate(sf) if v == 1],
            source_embedding=p["source_embedding"][0].tolist(),
        )

    def _heuristic_classify(self, alert):
        text = alert.raw_data.lower()
        # Threat category
        cat = "policy_violation"
        for kw, tc in [("malware","malware_execution"),("ransomware","ransomware"),
                        ("c2","command_and_control"),("beacon","command_and_control"),
                        ("lateral","lateral_movement"),("credential","credential_theft"),
                        ("mimikatz","credential_theft"),("exfil","data_exfiltration"),
                        ("phishing","phishing"),("brute force","brute_force"),
                        ("privilege","privilege_escalation"),("insider","insider_threat"),
                        ("sql injection","web_attack"),("xss","web_attack"),("waf","web_attack"),
                        ("denial","denial_of_service"),("ddos","denial_of_service"),
                        ("recon","reconnaissance"),("port scan","reconnaissance")]:
            if kw in text: cat = tc; break
        # Severity
        sev = "medium"
        for kw, s in [("critical","critical"),("high","high"),("medium","medium"),("low","low"),("info","informational")]:
            if kw in text: sev = s; break
        # Confidence
        conf = "medium"; tp = 0.5
        if any(kw in text for kw in ("confirmed","detected","matched")): conf = "confirmed"; tp = 0.85
        elif any(kw in text for kw in ("suspected","investigating","possible")): conf = "low"; tp = 0.35
        elif "false positive" in text or "benign" in text or "legitimate" in text: conf = "low"; tp = 0.15
        # Surfaces
        surfaces = []
        for kw, s in [("edr","endpoint"),("endpoint","endpoint"),("host","endpoint"),
                        ("ndr","network"),("network","network"),("traffic","network"),
                        ("cloud","cloud"),("aws","cloud"),("azure","cloud"),
                        ("email","email"),("phish","email"),
                        ("identity","identity"),("login","identity"),("auth","identity"),
                        ("waf","web"),("web","web"),("http","web")]:
            if kw in text and s not in surfaces: surfaces.append(s)
        if not surfaces: surfaces = ["endpoint"]
        return DetectionResult(
            alert_id=alert.alert_id, threat_category=cat, threat_confidence=0.65,
            severity=sev, severity_confidence=0.70, detection_confidence=conf,
            confidence_score=0.60, true_positive_prob=tp, attack_surfaces=surfaces,
        )


class AlertCorrelator:
    def correlate(self, detections):
        categories = set(); surfaces = set()
        tp = 0; fp = 0; crit = 0
        for d in detections:
            categories.add(d.threat_category)
            surfaces.update(d.attack_surfaces)
            if d.true_positive_prob >= 0.5: tp += 1
            else: fp += 1
            if d.severity in ("critical", "high"): crit += 1
        conf_scores = [d.confidence_score for d in detections if d.confidence_score > 0]
        return Incident(
            detections=detections, total_alerts=len(detections), critical_count=crit,
            true_positive_count=tp, false_positive_count=fp,
            attack_surfaces=list(surfaces), threat_categories=list(categories),
            mean_confidence=sum(conf_scores)/max(1, len(conf_scores)),
        )


class BeadMemoryInterface:
    def __init__(self):
        self.beads = []; self.chains = {}

    def create_bead(self, incident, chain_id=""):
        bead = BeadMemoryEntry(
            chain_id=chain_id,
            severity="critical" if incident.critical_count > 0 else "medium",
            confidence=incident.mean_confidence,
            related_entities=[d.alert_id for d in incident.detections[:10]],
            context={"incident_id": incident.incident_id, "total_alerts": incident.total_alerts,
                     "critical": incident.critical_count, "tp": incident.true_positive_count,
                     "fp": incident.false_positive_count, "categories": incident.threat_categories[:5]},
        )
        self.beads.append(bead)
        self.chains.setdefault(chain_id, []).append(bead)
        logger.info(f"Bead created: {bead.bead_id} chain={chain_id}")
        return bead

    def query_chain(self, chain_id): return self.chains.get(chain_id, [])
    def query_by_entity(self, entity): return [b for b in self.beads if entity in b.related_entities]


class DetectionReportGenerator:
    def generate(self, incident):
        return {
            "report_id": f"DR-{uuid.uuid4().hex[:8].upper()}",
            "incident_id": incident.incident_id,
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "executive_summary": self._summary(incident),
            "total_alerts": incident.total_alerts,
            "critical_high": incident.critical_count,
            "true_positives": incident.true_positive_count,
            "false_positives": incident.false_positive_count,
            "tp_rate": round(incident.true_positive_count / max(1, incident.total_alerts), 3),
            "threat_categories": incident.threat_categories,
            "attack_surfaces": incident.attack_surfaces,
            "mean_confidence": round(incident.mean_confidence, 3),
            "top_detections": [{"id": d.detection_id, "threat": d.threat_category,
                                "severity": d.severity, "tp_prob": round(d.true_positive_prob, 3)}
                               for d in sorted(incident.detections, key=lambda x: -x.true_positive_prob)[:20]],
        }

    def _summary(self, inc):
        s = f"Detection engine processed {inc.total_alerts} alerts. "
        s += f"{inc.true_positive_count} true positives, {inc.false_positive_count} false positives "
        s += f"(TP rate: {inc.true_positive_count/max(1,inc.total_alerts)*100:.1f}%). "
        s += f"{inc.critical_count} critical/high severity. "
        s += f"Threat categories: {', '.join(inc.threat_categories[:5])}."
        return s


# ============================================================================
# DETECTION AGENT
# ============================================================================

class DetectionAgent:
    """
    Production Detection Agent for Agentic SOC v3.
    Agent #1: First line of defense — ingests raw telemetry, classifies threats,
    estimates confidence, identifies false positives, correlates into incidents.
    """
    def __init__(self, model=None, tokenizer=None):
        self.model = model; self.tokenizer = tokenizer
        self.ingestion = AlertIngestion()
        self.classifier = ThreatClassifier(model, tokenizer)
        self.correlator = AlertCorrelator()
        self.bead_memory = BeadMemoryInterface()
        self.report_gen = DetectionReportGenerator()
        self.incidents: Dict[str, Incident] = {}
        self.analysis_count = 0
        logger.info("DetectionAgent initialized (model=%s)", "loaded" if model else "heuristic")

    async def execute_detection(self, alert_items, campaign_id="", bead_chain_id=""):
        if not campaign_id: campaign_id = f"DET-{uuid.uuid4().hex[:8].upper()}"
        logger.info(f"Detection run: campaign={campaign_id}, alerts={len(alert_items)}")

        alerts = [self.ingestion.ingest(item.get("text", ""), item.get("source", "")) for item in alert_items]
        detections = [self.classifier.classify(a) for a in alerts]
        incident = self.correlator.correlate(detections)

        if bead_chain_id:
            self.bead_memory.create_bead(incident, bead_chain_id)

        self.incidents[incident.incident_id] = incident
        self.analysis_count += 1
        logger.info(f"Detection complete: incident={incident.incident_id} alerts={incident.total_alerts} "
                     f"tp={incident.true_positive_count} fp={incident.false_positive_count}")
        return incident

    def get_report(self, incident_id):
        inc = self.incidents.get(incident_id)
        return self.report_gen.generate(inc) if inc else None

    def get_agent_status(self):
        return {
            "agent": "DetectionAgent-v3", "agent_number": 1,
            "status": "operational", "model_loaded": self.model is not None,
            "total_analyses": self.analysis_count,
            "active_incidents": len(self.incidents),
            "total_alerts": len(self.ingestion.alerts),
            "bead_count": len(self.bead_memory.beads),
        }


if __name__ == "__main__":
    import asyncio

    async def demo():
        agent = DetectionAgent()
        alerts = [
            {"text": "[ALERT] EDR: Malware detected on WS-15.corp.local. powershell.exe. Family: Emotet. CRITICAL.", "source": "CrowdStrike"},
            {"text": "[ALERT] NDR: C2 beacon traffic. 10.0.1.5 → 203.0.113.50. HTTPS. Beacon interval: 60s.", "source": "Zeek"},
            {"text": "[ALERT] Email: Phishing confirmed. Malicious URL detected. Recipients: 25.", "source": "Proofpoint"},
            {"text": "[ALERT] SIEM: Legitimate admin RDP. Authorized. INFO.", "source": "Splunk"},
        ]
        incident = await agent.execute_detection(alerts, bead_chain_id="chain-demo")
        report = agent.get_report(incident.incident_id)
        print(f"\nReport: {report['report_id']}")
        print(f"Summary: {report['executive_summary']}")
        print(f"Status: {agent.get_agent_status()}")

    asyncio.run(demo())
