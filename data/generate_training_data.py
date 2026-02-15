"""
Detection Training Data Generator
Agentic SOC v3 | Agent #1: Detection Agent
Generates: EDR alerts, SIEM events, NDR alerts, email threats,
identity alerts, cloud events, IoT anomalies, false positives.
"""
import random
from datetime import datetime, timedelta


class DetectionDataGenerator:
    THREAT_CATS = [
        "malware_execution","ransomware","command_and_control","lateral_movement",
        "credential_theft","data_exfiltration","phishing","brute_force",
        "privilege_escalation","insider_threat","web_attack","denial_of_service",
        "policy_violation","reconnaissance",
    ]
    SOURCES = ["CrowdStrike EDR","Microsoft Defender","Palo Alto Cortex","SentinelOne",
               "Splunk SIEM","QRadar","Suricata","Zeek","Proofpoint","Okta","AWS GuardDuty","Azure Sentinel"]
    PROCESSES = ["powershell.exe","cmd.exe","rundll32.exe","svchost.exe","explorer.exe",
                 "wscript.exe","cscript.exe","mshta.exe","certutil.exe","bitsadmin.exe",
                 "python.exe","java.exe","chrome.exe","outlook.exe","winword.exe","regsvr32.exe"]
    MALWARE_FAMILIES = ["Emotet","TrickBot","QakBot","IcedID","Cobalt Strike","BumbleBee",
                        "Raspberry Robin","BlackCat","LockBit","Cl0p","AsyncRAT","RemcosRAT"]

    def __init__(self, seed=42):
        random.seed(seed)
        self.base = datetime(2025, 11, 15, 8, 0, 0)

    def _ip(self): return f"{random.randint(1,223)}.{random.randint(0,255)}.{random.randint(0,255)}.{random.randint(1,254)}"
    def _priv_ip(self): return f"10.{random.randint(0,255)}.{random.randint(0,255)}.{random.randint(1,254)}"
    def _ts(self): return (self.base + timedelta(hours=random.uniform(-720, 0))).strftime("%Y-%m-%dT%H:%M:%SZ")
    def _host(self): return f"{random.choice(['WS','SRV','DC','WEB','DB','APP','FW','MX'])}-{random.randint(1,50)}.corp.local"
    def _user(self): return random.choice(["jsmith","admin","svc_backup","domain_admin","helpdesk","kbrown","mwilson","testuser"])
    def _eid(self): return random.choice([4624,4625,4648,4672,4688,4698,4720,4732,5140,5156,7045,1116,1117])

    def _surface_vec(self, cat_idx):
        v = [0]*8
        surface_map = {0:[0],1:[0],2:[0,1],3:[0,1],4:[0,4],5:[0,1,2],6:[3],7:[1,4],8:[0],9:[0,4],10:[5],11:[1],12:[0,1],13:[1]}
        for s in surface_map.get(cat_idx, [0]): v[s] = 1
        if random.random() < 0.2: v[random.randint(0,7)] = 1
        return v

    def generate_malware_alert(self, true_positive=True):
        cat = 0; sev = random.choice([0,1]) if true_positive else random.choice([3,4])
        conf = random.choice([0,1]) if true_positive else random.choice([2,3])
        source = random.choice(self.SOURCES[:4])
        proc = random.choice(self.PROCESSES[:6])
        family = random.choice(self.MALWARE_FAMILIES)
        host = self._host(); user = self._user(); ip = self._priv_ip()
        text = (
            f"[ALERT] {source}: Malware detected on {host} ({ip}). "
            f"Process: {proc} (PID: {random.randint(1000,65000)}). "
            f"{'Family: {}. '.format(family) if true_positive else 'Heuristic match — possible false positive. '}"
            f"Severity: {['CRITICAL','HIGH','MEDIUM','LOW','INFO'][sev]}. "
            f"User: {user}. Event ID: {self._eid()}. "
            f"{'File hash: {}. '.format('a'*32) if random.random()<0.5 else ''}"
            f"{'Process tree: explorer.exe → {} → suspicious_child.exe. '.format(proc) if true_positive else ''}"
            f"Timestamp: {self._ts()}."
        )
        return {"text": text, "threat_label": cat, "severity_label": sev, "confidence_label": conf,
                "source_label": self.SOURCES.index(source) % 8, "tp_label": 1 if true_positive else 0,
                "surface_labels": self._surface_vec(cat), "category": "malware"}

    def generate_c2_alert(self, true_positive=True):
        cat = 2; sev = random.choice([0,1]) if true_positive else 2
        conf = random.choice([0,1]) if true_positive else random.choice([2,3])
        src_ip = self._priv_ip(); dst_ip = self._ip()
        domain = f"{random.choice(['update','cdn','api','sync'])}-{random.randint(100,999)}.{random.choice(['com','net','xyz','io'])}"
        proto = random.choice(["HTTPS","DNS","HTTP"])
        beacon = random.choice([30,60,120,300,600])
        text = (
            f"[ALERT] NDR: C2 {'beacon' if true_positive else 'suspected'} traffic. "
            f"Source: {src_ip} → {dst_ip} ({domain}). Protocol: {proto}. "
            f"{'Beacon interval: {}s. Jitter: {}%. '.format(beacon, random.randint(10,40)) if true_positive else 'Periodic connection — investigating. '}"
            f"Severity: {['CRITICAL','HIGH','MEDIUM','LOW','INFO'][sev]}. "
            f"{'Known C2 infrastructure. Threat intel match. ' if true_positive and random.random()<0.5 else ''}"
            f"{'JA3 fingerprint matches Cobalt Strike profile. ' if true_positive and random.random()<0.3 else ''}"
            f"Bytes out: {random.randint(100,50000)}. Sessions: {random.randint(1,200)}. Timestamp: {self._ts()}."
        )
        return {"text": text, "threat_label": cat, "severity_label": sev, "confidence_label": conf,
                "source_label": random.randint(0,7), "tp_label": 1 if true_positive else 0,
                "surface_labels": self._surface_vec(cat), "category": "c2"}

    def generate_lateral_movement_alert(self, true_positive=True):
        cat = 3; sev = random.choice([0,1]) if true_positive else 2
        src = self._priv_ip(); dst = self._priv_ip()
        method = random.choice(["SMB","RDP","WMI","PsExec","DCOM","WinRM"])
        user = self._user(); host = self._host()
        text = (
            f"[ALERT] Lateral movement {'detected' if true_positive else 'suspected'}: "
            f"{src} → {dst} via {method}. User: {user}. Target: {host}. "
            f"{'Anomalous — first time this source accessed this target. ' if true_positive else 'Routine admin connection pattern. '}"
            f"Severity: {['CRITICAL','HIGH','MEDIUM','LOW','INFO'][sev]}. "
            f"{'Pass-the-hash detected. NTLM authentication without prior Kerberos. ' if true_positive and random.random()<0.4 else ''}"
            f"Event ID: {random.choice([4624,4648,5140,7045])}. Timestamp: {self._ts()}."
        )
        return {"text": text, "threat_label": cat, "severity_label": sev,
                "confidence_label": random.choice([0,1]) if true_positive else random.choice([2,3]),
                "source_label": random.randint(0,7), "tp_label": 1 if true_positive else 0,
                "surface_labels": self._surface_vec(cat), "category": "lateral"}

    def generate_phishing_alert(self, true_positive=True):
        cat = 6; sev = random.choice([1,2]); conf = random.choice([0,1]) if true_positive else random.choice([2,3])
        sender = f"{random.choice(['hr','it','finance','ceo','support'])}@{random.choice(['corp-update','secure-login','account-verify'])}.{random.choice(['com','net','org'])}"
        subject = random.choice(["Urgent: Password Reset Required","Invoice #{}".format(random.randint(1000,9999)),
                    "Action Required: Account Verification","Important Document Shared","Meeting Reschedule"])
        text = (
            f"[ALERT] Email security: Phishing {'confirmed' if true_positive else 'suspected'}. "
            f"From: {sender}. Subject: '{subject}'. "
            f"{'Malicious URL detected: https://fake-login-{}.com/auth. '.format(random.randint(100,999)) if true_positive else 'Suspicious sender — SPF fail. '}"
            f"Recipients: {random.randint(1,50)}. "
            f"{'Attachment: invoice.xlsm (macro-enabled). ' if random.random()<0.4 else ''}"
            f"Severity: {['CRITICAL','HIGH','MEDIUM','LOW','INFO'][sev]}. Timestamp: {self._ts()}."
        )
        return {"text": text, "threat_label": cat, "severity_label": sev, "confidence_label": conf,
                "source_label": random.randint(0,7), "tp_label": 1 if true_positive else 0,
                "surface_labels": [0,0,0,1,0,0,0,0], "category": "phishing"}

    def generate_brute_force_alert(self, true_positive=True):
        cat = 7; sev = random.choice([1,2])
        src_ip = self._ip(); target = self._host()
        attempts = random.randint(50, 5000) if true_positive else random.randint(3, 15)
        service = random.choice(["SSH","RDP","SMB","LDAP","Web Login","VPN"])
        text = (
            f"[ALERT] Brute force {'attack' if true_positive else 'suspected'}: "
            f"{src_ip} → {target} ({service}). "
            f"Failed attempts: {attempts} in {random.randint(1,60)} min. "
            f"{'Account lockout triggered. ' if true_positive and random.random()<0.3 else ''}"
            f"{'Successful login after {0} failures — compromised account. '.format(attempts) if true_positive and random.random()<0.4 else ''}"
            f"Severity: {['CRITICAL','HIGH','MEDIUM','LOW','INFO'][sev]}. "
            f"Event ID: {random.choice([4625,4771])}. Timestamp: {self._ts()}."
        )
        return {"text": text, "threat_label": cat, "severity_label": sev,
                "confidence_label": 0 if true_positive and attempts > 100 else random.choice([1,2]),
                "source_label": random.randint(0,7), "tp_label": 1 if true_positive else 0,
                "surface_labels": self._surface_vec(cat), "category": "brute_force"}

    def generate_privilege_escalation_alert(self, true_positive=True):
        cat = 8; sev = random.choice([0,1]) if true_positive else 2
        user = self._user(); host = self._host()
        method = random.choice(["Token manipulation","UAC bypass","Kernel exploit","Service abuse","Scheduled task","DLL hijack"])
        text = (
            f"[ALERT] Privilege escalation {'detected' if true_positive else 'suspected'}: "
            f"User {user} on {host}. Method: {method}. "
            f"{'Elevated from standard user to SYSTEM/Administrator. ' if true_positive else 'Unusual privilege change — reviewing. '}"
            f"Severity: {['CRITICAL','HIGH','MEDIUM','LOW','INFO'][sev]}. "
            f"{'Process: powershell.exe spawned with high integrity. ' if random.random()<0.5 else ''}"
            f"Event ID: {random.choice([4672,4688,4698,7045])}. Timestamp: {self._ts()}."
        )
        return {"text": text, "threat_label": cat, "severity_label": sev,
                "confidence_label": random.choice([0,1]) if true_positive else random.choice([2,3]),
                "source_label": random.randint(0,7), "tp_label": 1 if true_positive else 0,
                "surface_labels": self._surface_vec(cat), "category": "privesc"}

    def generate_exfiltration_alert(self, true_positive=True):
        cat = 5; sev = random.choice([0,1])
        src = self._priv_ip(); dst = self._ip()
        volume = random.choice(["50MB","200MB","1.5GB","5GB"]) if true_positive else random.choice(["2MB","10MB"])
        method = random.choice(["HTTPS upload","DNS tunneling","Cloud storage","Email","FTP"])
        text = (
            f"[ALERT] Data exfiltration {'detected' if true_positive else 'suspected'}: "
            f"{src} → {dst}. Method: {method}. Volume: {volume}. "
            f"{'Anomalous data transfer — exceeds baseline by {}x. '.format(random.randint(5,50)) if true_positive else 'Slightly elevated transfer volume. '}"
            f"Severity: {['CRITICAL','HIGH','MEDIUM','LOW','INFO'][sev]}. "
            f"{'Sensitive file access detected prior to transfer. ' if true_positive and random.random()<0.4 else ''}"
            f"Timestamp: {self._ts()}."
        )
        return {"text": text, "threat_label": cat, "severity_label": sev,
                "confidence_label": random.choice([0,1]) if true_positive else random.choice([2,3]),
                "source_label": random.randint(0,7), "tp_label": 1 if true_positive else 0,
                "surface_labels": self._surface_vec(cat), "category": "exfil"}

    def generate_web_attack_alert(self, true_positive=True):
        cat = 10; sev = random.choice([1,2])
        src_ip = self._ip(); target = self._host()
        attack = random.choice(["SQL injection","XSS","Path traversal","SSRF","RCE attempt","XXE","Command injection"])
        uri = random.choice(["/api/v1/users","/login","/admin","/search","/upload","/wp-admin/admin-ajax.php"])
        text = (
            f"[ALERT] WAF: {attack} {'detected' if true_positive else 'suspected'} — "
            f"{src_ip} → {target} {uri}. "
            f"{'Payload matched known attack signature. ' if true_positive else 'Anomalous request pattern. '}"
            f"HTTP {random.choice([200,403,500])}. "
            f"Severity: {['CRITICAL','HIGH','MEDIUM','LOW','INFO'][sev]}. Timestamp: {self._ts()}."
        )
        return {"text": text, "threat_label": cat, "severity_label": sev,
                "confidence_label": random.choice([0,1]) if true_positive else random.choice([2,3]),
                "source_label": random.randint(0,7), "tp_label": 1 if true_positive else 0,
                "surface_labels": [0,0,0,0,0,1,0,0], "category": "web_attack"}

    def generate_recon_alert(self):
        cat = 13; sev = random.choice([2,3])
        src_ip = self._ip()
        method = random.choice(["Port scan","Vulnerability scan","DNS enumeration","Service discovery","Directory brute force"])
        text = (
            f"[ALERT] Reconnaissance: {method} from {src_ip}. "
            f"Targets: {random.randint(1,100)} hosts. Ports probed: {random.randint(10,1000)}. "
            f"Duration: {random.randint(1,120)} min. "
            f"Severity: {['CRITICAL','HIGH','MEDIUM','LOW','INFO'][sev]}. Timestamp: {self._ts()}."
        )
        return {"text": text, "threat_label": cat, "severity_label": sev,
                "confidence_label": random.choice([1,2]), "source_label": random.randint(0,7),
                "tp_label": 1, "surface_labels": self._surface_vec(cat), "category": "recon"}

    def generate_false_positive(self):
        templates = [
            (f"[ALERT] EDR: Benign process flagged — {self._host()}. {random.choice(self.PROCESSES[8:])} "
             f"updating signatures. Severity: INFO. Timestamp: {self._ts()}.", 0),
            (f"[ALERT] SIEM: Legitimate admin activity — {self._user()} RDP to {self._host()} from {self._priv_ip()}. "
             f"Authorized change ticket. Severity: LOW. Timestamp: {self._ts()}.", 3),
            (f"[ALERT] NDR: CDN traffic pattern matched C2 heuristic — {self._priv_ip()} → {self._ip()}. "
             f"Confirmed benign: Microsoft update endpoint. Severity: INFO. Timestamp: {self._ts()}.", 2),
            (f"[ALERT] Email: Marketing email flagged as phishing — legitimate bulk sender. "
             f"SPF/DKIM pass. Severity: INFO. Timestamp: {self._ts()}.", 6),
        ]
        text, cat = random.choice(templates)
        sv = [0]*8
        return {"text": text, "threat_label": cat, "severity_label": 4, "confidence_label": 3,
                "source_label": random.randint(0,7), "tp_label": 0,
                "surface_labels": sv, "category": "false_positive"}

    def generate_dataset(self):
        ds = []
        gens = [
            ("Malware TP", lambda: self.generate_malware_alert(True), 1500),
            ("Malware FP", lambda: self.generate_malware_alert(False), 600),
            ("C2 TP", lambda: self.generate_c2_alert(True), 1200),
            ("C2 FP", lambda: self.generate_c2_alert(False), 500),
            ("Lateral TP", lambda: self.generate_lateral_movement_alert(True), 1000),
            ("Lateral FP", lambda: self.generate_lateral_movement_alert(False), 500),
            ("Phishing TP", lambda: self.generate_phishing_alert(True), 1000),
            ("Phishing FP", lambda: self.generate_phishing_alert(False), 400),
            ("Brute force TP", lambda: self.generate_brute_force_alert(True), 800),
            ("Brute force FP", lambda: self.generate_brute_force_alert(False), 400),
            ("Privesc TP", lambda: self.generate_privilege_escalation_alert(True), 800),
            ("Privesc FP", lambda: self.generate_privilege_escalation_alert(False), 400),
            ("Exfil TP", lambda: self.generate_exfiltration_alert(True), 700),
            ("Exfil FP", lambda: self.generate_exfiltration_alert(False), 300),
            ("Web attack TP", lambda: self.generate_web_attack_alert(True), 800),
            ("Web attack FP", lambda: self.generate_web_attack_alert(False), 400),
            ("Recon", self.generate_recon_alert, 1000),
            ("False positives", self.generate_false_positive, 2600),
        ]
        for name, fn, count in gens:
            print(f"[DetectionDataGen] Generating {name}...")
            for _ in range(count): ds.append(fn())
        random.shuffle(ds)
        tp = sum(1 for d in ds if d["tp_label"] == 1)
        print(f"[DetectionDataGen] Total: {len(ds):,} | True Positives: {tp:,} | False Positives: {len(ds)-tp:,}")
        return ds
