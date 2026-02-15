"""
Detection Tokenizer — BPE with security telemetry pre-tokenization
Agentic SOC v3 | Agent #1
"""
import re, json, os
from collections import Counter

DETECTION_PATTERNS = [
    (r'\b(?:\d{1,3}\.){3}\d{1,3}\b', '[IPV4]'),
    (r'\b(?:\d{1,3}\.){3}\d{1,3}:\d{1,5}\b', '[IP_PORT]'),
    (r'\b[a-fA-F0-9]{64}\b', '[HASH_SHA256]'),
    (r'\b[a-fA-F0-9]{40}\b', '[HASH_SHA1]'),
    (r'\b[a-fA-F0-9]{32}\b', '[HASH_MD5]'),
    (r'CVE-\d{4}-\d{4,7}', '[CVE]'),
    (r'T1\d{3}(?:\.\d{3})?', '[MITRE_TID]'),
    (r'https?://[^\s<>"]+', '[URL]'),
    (r'[A-Z]:\\(?:[^\\\s:*?"<>|]+\\)*[^\\\s:*?"<>|]*', '[WINPATH]'),
    (r'(?:/[\w\-\.]+){2,}/?', '[UNIXPATH]'),
    (r'\bEvent\s*ID[:\s]*\d{1,5}\b', '[EVENT_ID]'),
    (r'\bport\s*\d{1,5}\b', '[PORT]'),
    (r'(?:TCP|UDP|HTTP|HTTPS|SSH|RDP|FTP|SMB|DNS|LDAP|WMI|DCOM|ICMP|TLS)', '[PROTOCOL]'),
    (r'\b(?:CRITICAL|HIGH|MEDIUM|LOW|INFO)\b', '[SEVERITY]'),
    (r'\b(?:HKLM|HKCU|HKCR)\\[^\s]+', '[REGKEY]'),
    (r'\bPID[:\s]*\d+\b', '[PID]'),
    (r'\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d+)?(?:Z|[+-]\d{2}:\d{2})', '[TIMESTAMP]'),
    (r'\b(?:[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?\.)+(?:com|org|net|io|gov|edu|xyz|ru|cn)\b', '[DOMAIN]'),
    (r'\bSID[:\s]*S-\d-\d+-[\d-]+\b', '[SID]'),
    (r'\b(?:svchost|powershell|cmd|wscript|cscript|rundll32|regsvr32|mshta|certutil|bitsadmin)\b', '[LOLBIN]'),
]


class DetectionTokenizer:
    SPECIAL_TOKENS = [
        "[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]",
        "[ALERT]", "[EVENT]", "[ANOMALY]", "[BASELINE]", "[CORRELATION]",
        "[IPV4]", "[IP_PORT]", "[HASH_SHA256]", "[HASH_SHA1]", "[HASH_MD5]",
        "[CVE]", "[MITRE_TID]", "[URL]", "[WINPATH]", "[UNIXPATH]",
        "[EVENT_ID]", "[PORT]", "[PROTOCOL]", "[SEVERITY]", "[REGKEY]",
        "[PID]", "[TIMESTAMP]", "[DOMAIN]", "[SID]", "[LOLBIN]",
        "[TRUE_POS]", "[FALSE_POS]", "[ENDPOINT]", "[NETWORK]", "[CLOUD]",
        "[EMAIL]", "[IDENTITY]", "[WEB]", "[IOT]", "[MOBILE]",
    ]

    def __init__(self, vocab_size=32768, min_frequency=2):
        self.vocab_size = vocab_size
        self.min_frequency = min_frequency
        self.token_to_id = {}
        self.id_to_token = {}
        self.merges = []
        self.detection_tokens = {}
        self._compiled = [(re.compile(p, re.IGNORECASE if t in ('[SEVERITY]','[PROTOCOL]','[LOLBIN]') else 0), t) for p, t in DETECTION_PATTERNS]
        for i, t in enumerate(self.SPECIAL_TOKENS):
            self.token_to_id[t] = i; self.id_to_token[i] = t

    def _pre_tokenize(self, text):
        tokens = []; remaining = text
        while remaining:
            best_m, best_pos, best_t = None, len(remaining), None
            for pat, tok in self._compiled:
                m = pat.search(remaining)
                if m and m.start() < best_pos:
                    best_m, best_pos, best_t = m, m.start(), tok
            if best_m:
                if best_pos > 0:
                    pre = remaining[:best_pos].strip()
                    if pre: tokens.extend(pre.split())
                self.detection_tokens[best_m.group()] = best_t
                tokens.append(best_t)
                remaining = remaining[best_m.end():]
            else:
                tokens.extend(remaining.split()); break
        return [t for t in tokens if t]

    def train(self, texts, verbose=True):
        if verbose: print(f"[DetectionTokenizer] Training on {len(texts):,} texts, target: {self.vocab_size:,}")
        wf = Counter()
        for text in texts:
            for tok in self._pre_tokenize(text):
                if tok.startswith("[") and tok.endswith("]"): wf[tok] += 1
                else:
                    for c in tok.lower(): wf[c] += 1
        for ch, freq in wf.items():
            if freq >= self.min_frequency and ch not in self.token_to_id:
                idx = len(self.token_to_id); self.token_to_id[ch] = idx; self.id_to_token[idx] = ch
        base = len(self.token_to_id); needed = self.vocab_size - base
        if verbose: print(f"[DetectionTokenizer] Base vocab: {base}, merges: {needed}")
        corpus = []
        for text in texts:
            for tok in self._pre_tokenize(text):
                if not (tok.startswith("[") and tok.endswith("]")): corpus.append(list(tok.lower()))
        for mi in range(max(0, needed)):
            pf = Counter()
            for w in corpus:
                for i in range(len(w)-1): pf[(w[i], w[i+1])] += 1
            if not pf: break
            pair, freq = pf.most_common(1)[0]
            if freq < self.min_frequency: break
            merged = pair[0] + pair[1]; self.merges.append(pair)
            if merged not in self.token_to_id:
                idx = len(self.token_to_id); self.token_to_id[merged] = idx; self.id_to_token[idx] = merged
            corpus = [self._merge_word(w, pair, merged) for w in corpus]
            if verbose and (mi+1) % 1000 == 0: print(f"  Merge {mi+1}/{needed}")
        if verbose: print(f"[DetectionTokenizer] Final vocab: {len(self.token_to_id):,}")
        return {"vocab_size": len(self.token_to_id), "merges": len(self.merges)}

    def _merge_word(self, word, pair, merged):
        new = []; i = 0
        while i < len(word):
            if i < len(word)-1 and word[i] == pair[0] and word[i+1] == pair[1]: new.append(merged); i += 2
            else: new.append(word[i]); i += 1
        return new

    def _apply_bpe(self, token):
        word = list(token.lower())
        for l, r in self.merges: word = self._merge_word(word, (l, r), l + r)
        return word

    def encode(self, text, add_special_tokens=True, max_length=None):
        pre = self._pre_tokenize(text); ids = []
        if add_special_tokens: ids.append(self.token_to_id.get("[CLS]", 2))
        unk = self.token_to_id.get("[UNK]", 1)
        for tok in pre:
            if tok in self.token_to_id: ids.append(self.token_to_id[tok])
            else:
                for sw in self._apply_bpe(tok): ids.append(self.token_to_id.get(sw, unk))
        if add_special_tokens: ids.append(self.token_to_id.get("[SEP]", 3))
        if max_length:
            ids = ids[:max_length] if len(ids) > max_length else ids + [0] * (max_length - len(ids))
        return ids

    def decode(self, ids):
        skip = {0, self.token_to_id.get("[CLS]", 2), self.token_to_id.get("[SEP]", 3)}
        return " ".join(self.id_to_token.get(i, "[UNK]") for i in ids if i not in skip)

    def save(self, path):
        os.makedirs(os.path.dirname(path) if os.path.dirname(path) else ".", exist_ok=True)
        with open(path, 'w') as f:
            json.dump({"vocab_size": self.vocab_size, "min_frequency": self.min_frequency,
                        "token_to_id": self.token_to_id, "merges": self.merges,
                        "detection_tokens": dict(list(self.detection_tokens.items())[:1000])}, f, indent=2)

    @classmethod
    def load(cls, path):
        with open(path) as f: d = json.load(f)
        t = cls(d["vocab_size"], d["min_frequency"])
        t.token_to_id = d["token_to_id"]; t.id_to_token = {int(v): k for k, v in t.token_to_id.items()}
        t.merges = [tuple(m) for m in d["merges"]]; t.detection_tokens = d.get("detection_tokens", {})
        return t
