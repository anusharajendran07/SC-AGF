"""Inspect dataset sizes and class counts using root-anchored paths."""
import csv
from collections import Counter

from ifg.config import get_settings

data_dir = get_settings().data_dir
assert data_dir is not None

for sub in ("v2/train.csv", "v2/val.csv", "v2/test.csv", "train_extra.csv", "heldout_families.csv", "D_edge_starter.csv"):
    p = data_dir / sub
    if not p.exists():
        continue
    with open(p, "r", encoding="utf-8", errors="replace", newline="") as fh:
        rows = list(csv.DictReader(fh))
    print(sub, len(rows), dict(Counter(r.get("LABEL", r.get("IS_SMISHING")) for r in rows)))
