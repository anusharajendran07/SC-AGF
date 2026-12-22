"""Smoke check backbone tokenizer and sequence length using consistent preprocessing."""
import csv

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from ifg.config import get_model_config, get_settings
from ifg.data.text_processing import preprocess_texts

settings = get_settings()
cfg = get_model_config()
assert settings.data_dir is not None

name = cfg["backbone_name"]
max_len = int(cfg["max_len"])
tok = AutoTokenizer.from_pretrained(name, local_files_only=settings.hf_offline)
model = AutoModelForSequenceClassification.from_pretrained(name, num_labels=2, local_files_only=settings.hf_offline)

split_dir = settings.data_dir / "v2" if (settings.data_dir / "v2").exists() else settings.data_dir
with open(split_dir / "train.csv", "r", encoding="utf-8", errors="replace", newline="") as fh:
    texts = preprocess_texts([r["TEXT"] for r in list(csv.DictReader(fh))[:500]])

lens = sorted(len(tok(t)["input_ids"]) for t in texts)
print("token length: median", lens[len(lens) // 2], "| 95th pct", lens[int(0.95 * len(lens))], "| max", lens[-1])

batch = tok(texts[:4], padding=True, truncation=True, max_length=max_len, return_tensors="pt")
with torch.no_grad():
    out = model(**batch)
print("logits shape:", out.logits.shape)
print("OK: model loads and runs")
