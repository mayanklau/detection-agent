"""
DetectionSLM Training Pipeline
Agentic SOC v3 | Agent #1: Detection Agent
"""
import sys, json, time, gc, yaml
import torch, numpy as np
from torch.utils.data import Dataset, DataLoader, random_split
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
from model.detection_slm import DetectionSLM, DetectionSLMConfig, DetectionMultiTaskLoss
from model.tokenizer import DetectionTokenizer
from data.generate_training_data import DetectionDataGenerator


class DetectionDataset(Dataset):
    def __init__(self, samples, tokenizer, max_length=256):
        self.samples = samples; self.tokenizer = tokenizer; self.max_length = max_length

    def __len__(self): return len(self.samples)

    def __getitem__(self, idx):
        s = self.samples[idx]
        ids = self.tokenizer.encode(s["text"], add_special_tokens=True, max_length=self.max_length)
        mask = [1 if i != 0 else 0 for i in ids]
        return {
            "input_ids": torch.tensor(ids, dtype=torch.long),
            "attention_mask": torch.tensor(mask, dtype=torch.long),
            "threat_labels": torch.tensor(max(0, min(s.get("threat_label", 0), 13)), dtype=torch.long),
            "severity_labels": torch.tensor(max(0, min(s.get("severity_label", 0), 4)), dtype=torch.long),
            "confidence_labels": torch.tensor(max(0, min(s.get("confidence_label", 0), 3)), dtype=torch.long),
            "source_labels": torch.tensor(max(0, min(s.get("source_label", 0), 7)), dtype=torch.long),
            "tp_labels": torch.tensor(s.get("tp_label", 0), dtype=torch.long),
            "surface_labels": torch.tensor(s.get("surface_labels", [0]*8), dtype=torch.long),
        }


def compute_f1(preds, labels, num_classes):
    acc = float((preds == labels).sum() / len(labels)) if len(labels) > 0 else 0
    f1s = []
    for c in range(num_classes):
        tp = ((preds == c) & (labels == c)).sum()
        fp = ((preds == c) & (labels != c)).sum()
        fn = ((preds != c) & (labels == c)).sum()
        p = tp / (tp + fp) if (tp + fp) > 0 else 0
        r = tp / (tp + fn) if (tp + fn) > 0 else 0
        f1s.append(float(2 * p * r / (p + r)) if (p + r) > 0 else 0)
    return float(np.mean(f1s)) if f1s else 0, acc


def compute_binary_f1(preds, labels):
    acc = float((preds == labels).mean())
    tp = ((preds == 1) & (labels == 1)).sum()
    fp = ((preds == 1) & (labels == 0)).sum()
    fn = ((preds == 0) & (labels == 1)).sum()
    p = tp / (tp + fp) if (tp + fp) > 0 else 0
    r = tp / (tp + fn) if (tp + fn) > 0 else 0
    return float(2 * p * r / (p + r) if (p + r) > 0 else 0), acc


def compute_auc_approx(scores, labels):
    if len(np.unique(labels)) < 2: return 0.5
    si = np.argsort(-scores); sl = labels[si]
    np_ = sl.sum(); nn_ = len(sl) - np_
    if np_ == 0 or nn_ == 0: return 0.5
    tp = 0; auc = 0.0
    for l in sl:
        if l == 1: tp += 1
        else: auc += tp
    return auc / (np_ * nn_)


def compute_multilabel_f1(preds, labels):
    return float(np.mean([compute_binary_f1(preds[:, i], labels[:, i])[0] for i in range(labels.shape[1])]))
