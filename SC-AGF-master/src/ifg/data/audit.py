"""Dataset clustering, cross-split leakage audit, and clean v2 split builder."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from datetime import datetime, timezone
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any

import regex as re

from ifg.config import get_model_config, get_settings
from ifg.data.text_processing import dedup_key, preprocess_text

_WORD_RE = re.compile(r"[\p{L}\p{N}]+")


def _read_csv(path: Path) -> list[dict[str, str]]:
    with open(path, "r", encoding="utf-8", errors="replace", newline="") as fh:
        return list(csv.DictReader(fh))


def _write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _norm_prefix(text: str, length: int = 30) -> str:
    tokens = " ".join(_WORD_RE.findall(text.casefold()))
    return tokens[:length]


class _UnionFind:
    def __init__(self, n: int) -> None:
        self.parent = list(range(n))

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[rb] = ra


def cluster_near_duplicates(
    rows: list[dict[str, Any]],
    prefix_len: int = 30,
    sim_threshold: float = 0.80,
) -> list[int]:
    """Group exact/normalized/near-duplicate template messages into shared cluster IDs."""
    n = len(rows)
    uf = _UnionFind(n)

    # 1. Exact dedup_key bucket
    by_key: dict[str, list[int]] = defaultdict(list)
    by_prefix: dict[str, list[int]] = defaultdict(list)
    norm_texts: list[str] = []

    for idx, row in enumerate(rows):
        txt = preprocess_text(row["TEXT"])
        norm_texts.append(" ".join(_WORD_RE.findall(txt.casefold())))
        by_key[dedup_key(txt)].append(idx)
        pref = _norm_prefix(txt, prefix_len)
        if len(pref) >= prefix_len:
            by_prefix[pref].append(idx)

    for grp in by_key.values():
        for j in grp[1:]:
            uf.union(grp[0], j)

    # 2. Near-duplicate clustering inside prefix buckets
    for grp in by_prefix.values():
        if len(grp) < 2:
            continue
        for i in range(len(grp)):
            a = grp[i]
            ta = norm_texts[a]
            for j in range(i + 1, len(grp)):
                b = grp[j]
                if uf.find(a) == uf.find(b):
                    continue
                tb = norm_texts[b]
                if SequenceMatcher(None, ta, tb).ratio() >= sim_threshold:
                    uf.union(a, b)

    root_to_cid: dict[int, int] = {}
    cids: list[int] = []
    for i in range(n):
        r = uf.find(i)
        if r not in root_to_cid:
            root_to_cid[r] = len(root_to_cid)
        cids.append(root_to_cid[r])
    return cids


def find_cross_split_near_duplicates(
    splits: dict[str, list[dict[str, Any]]],
    prefix_len: int = 30,
    sim_threshold: float = 0.80,
) -> list[dict[str, Any]]:
    """Detect exact, normalized, and near-duplicate overlaps across dataset splits."""
    all_rows: list[tuple[str, dict[str, Any], str, str]] = []
    by_prefix: dict[str, list[int]] = defaultdict(list)
    by_key: dict[str, list[int]] = defaultdict(list)

    for split_name, rows in splits.items():
        for row in rows:
            txt = preprocess_text(row["TEXT"])
            k = dedup_key(txt)
            nt = " ".join(_WORD_RE.findall(txt.casefold()))
            idx = len(all_rows)
            all_rows.append((split_name, row, k, nt))
            by_key[k].append(idx)
            pref = nt[:prefix_len]
            if len(pref) >= prefix_len:
                by_prefix[pref].append(idx)

    overlaps: list[dict[str, Any]] = []
    seen_pairs: set[tuple[int, int]] = set()

    for grp in list(by_key.values()) + list(by_prefix.values()):
        if len(grp) < 2:
            continue
        for i in range(len(grp)):
            a = grp[i]
            sa, ra, ka, nta = all_rows[a]
            for j in range(i + 1, len(grp)):
                b = grp[j]
                sb, rb, kb, ntb = all_rows[b]
                if sa == sb:
                    continue
                pair = (min(a, b), max(a, b))
                if pair in seen_pairs:
                    continue
                sim = 1.0 if ka == kb else SequenceMatcher(None, nta, ntb).ratio()
                if ka == kb or sim >= sim_threshold:
                    seen_pairs.add(pair)
                    overlaps.append(
                        {
                            "split_a": sa,
                            "split_b": sb,
                            "label_a": ra.get("LABEL"),
                            "label_b": rb.get("LABEL"),
                            "is_smishing_a": str(ra.get("IS_SMISHING")),
                            "is_smishing_b": str(rb.get("IS_SMISHING")),
                            "label_flip": str(ra.get("IS_SMISHING")) != str(rb.get("IS_SMISHING")),
                            "similarity": round(sim, 4),
                            "text_a": ra["TEXT"][:100],
                            "text_b": rb["TEXT"][:100],
                        }
                    )
    return overlaps


def build_clean_v2_splits(data_dir: Path | None = None, out_dir: Path | None = None) -> dict[str, Any]:
    """Deduplicate, adjudicate cluster-level label conflicts, and build leak-free v2 splits."""
    settings = get_settings()
    model_cfg = get_model_config()
    eval_cfg = model_cfg["evaluation"]
    prefix_len = int(eval_cfg["near_dup_prefix_len"])
    sim_thr = float(eval_cfg["near_dup_similarity"])
    label_map_3 = model_cfg["label_map_3class"]

    src_dir = Path(data_dir) if data_dir is not None else settings.data_dir
    assert src_dir is not None
    v2_dir = Path(out_dir) if out_dir is not None else src_dir / "v2"
    v2_dir.mkdir(parents=True, exist_ok=True)

    # Combine raw splits, preserve original split ratio (~80/10/10)
    combined: list[dict[str, Any]] = []
    orig_counts: dict[str, int] = {}
    for split_name in ("train", "val", "test"):
        p = src_dir / f"{split_name}.csv"
        rows = _read_csv(p)
        orig_counts[split_name] = len(rows)
        for r in rows:
            item = dict(r)
            item["ORIG_SPLIT"] = split_name
            combined.append(item)

    cids = cluster_near_duplicates(combined, prefix_len=prefix_len, sim_threshold=sim_thr)
    for row, cid in zip(combined, cids):
        row["CLUSTER_ID"] = cid

    # Group by dedup_key and cluster to resolve conflicts conservatively
    by_cid: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for row in combined:
        by_cid[int(row["CLUSTER_ID"])].append(row)

    # Majority vote on LABEL inside contradictory clusters, and deduplicate exact normalized keys
    adjudicated_conflicts = 0
    deduped_rows: list[dict[str, Any]] = []
    seen_keys: set[str] = set()

    for cid, grp in sorted(by_cid.items()):
        lbl_counts = Counter(r["LABEL"].strip().lower() for r in grp)
        if len(lbl_counts) > 1:
            adjudicated_conflicts += 1
        # Conservative tie-breaker: smishing > spam > ham
        priority = {"smishing": 2, "spam": 1, "ham": 0}
        chosen_label = max(lbl_counts.keys(), key=lambda l: (lbl_counts[l], priority.get(l, 0)))
        chosen_bin = 1 if chosen_label == "smishing" else 0
        chosen_3 = int(label_map_3.get(chosen_label, 0))

        for r in grp:
            txt = preprocess_text(r["TEXT"])
            k = dedup_key(txt)
            if k in seen_keys:
                continue
            seen_keys.add(k)
            clean_row = {
                "LABEL": chosen_label,
                "IS_SMISHING": chosen_bin,
                "CLASS_ID": chosen_3,
                "TEXT": txt,
                "CLUSTER_ID": cid,
                "ORIG_SPLIT": r["ORIG_SPLIT"],
                "URL": r.get("URL", ""),
                "EMAIL": r.get("EMAIL", ""),
                "PHONE": r.get("PHONE", ""),
            }
            deduped_rows.append(clean_row)

    # Deterministic stratified cluster-level split (preserving train/val/test proportions)
    cluster_meta: list[tuple[int, int, list[dict[str, Any]]]] = []
    by_clean_cid: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for r in deduped_rows:
        by_clean_cid[int(r["CLUSTER_ID"])].append(r)

    for cid, grp in sorted(by_clean_cid.items()):
        # Cluster label is uniform after adjudication
        cls_id = int(grp[0]["CLASS_ID"])
        cluster_meta.append((cid, cls_id, grp))

    total_n = len(deduped_rows)
    target_val = total_n * 0.10
    target_test = total_n * 0.10

    # Group clusters by class and assign round-robin weighted by cluster size
    splits: dict[str, list[dict[str, Any]]] = {"train": [], "val": [], "test": []}
    split_counts = {"train": 0, "val": 0, "test": 0}

    # Sort deterministically using hash of cluster ID + text so split doesn't depend on row order
    def _sort_key(item: tuple[int, int, list[dict[str, Any]]]) -> str:
        return hashlib.sha256(f"{item[0]}:{item[2][0]['TEXT']}".encode("utf-8")).hexdigest()

    for cls_id in (2, 1, 0):
        cls_clusters = [c for c in cluster_meta if c[1] == cls_id]
        cls_clusters.sort(key=_sort_key)
        cls_total = sum(len(c[2]) for c in cls_clusters)
        cls_val_target = cls_total * 0.10
        cls_test_target = cls_total * 0.10
        cls_val_n = 0
        cls_test_n = 0
        for _, _, grp in cls_clusters:
            if cls_test_n < cls_test_target and split_counts["test"] < target_test * 1.15:
                splits["test"].extend(grp)
                split_counts["test"] += len(grp)
                cls_test_n += len(grp)
            elif cls_val_n < cls_val_target and split_counts["val"] < target_val * 1.15:
                splits["val"].extend(grp)
                split_counts["val"] += len(grp)
                cls_val_n += len(grp)
            else:
                splits["train"].extend(grp)
                split_counts["train"] += len(grp)

    fields = ["LABEL", "IS_SMISHING", "CLASS_ID", "TEXT", "CLUSTER_ID", "ORIG_SPLIT", "URL", "EMAIL", "PHONE"]
    checksums: dict[str, str] = {}
    for sname, srows in splits.items():
        out_p = v2_dir / f"{sname}.csv"
        _write_csv(out_p, fields, srows)
        checksums[sname] = hashlib.sha256(out_p.read_bytes()).hexdigest()

    manifest = {
        "version": "v2",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_counts": orig_counts,
        "clean_total_rows": len(deduped_rows),
        "clusters_total": len(by_clean_cid),
        "adjudicated_contradictory_clusters": adjudicated_conflicts,
        "split_counts": {k: len(v) for k, v in splits.items()},
        "split_label_counts": {
            k: dict(Counter(r["LABEL"] for r in v)) for k, v in splits.items()
        },
        "checksums_sha256": checksums,
    }
    manifest_dir = src_dir / "manifests"
    manifest_dir.mkdir(parents=True, exist_ok=True)
    with open(manifest_dir / "v2.json", "w", encoding="utf-8") as fh:
        json.dump(manifest, fh, indent=2)
    return manifest


def main() -> None:
    ap = argparse.ArgumentParser(description="Audit cross-split near-duplicates and optionally build clean v2 splits.")
    ap.add_argument("--data-dir", type=Path, default=None)
    ap.add_argument("--write-v2", action="store_true")
    args = ap.parse_args()

    settings = get_settings()
    model_cfg = get_model_config()
    eval_cfg = model_cfg["evaluation"]
    data_dir = args.data_dir or settings.data_dir
    assert data_dir is not None

    if args.write_v2:
        manifest = build_clean_v2_splits(data_dir=data_dir)
        print("Built v2 splits:", json.dumps(manifest, indent=2))
        return

    splits = {
        name: _read_csv(data_dir / f"{name}.csv")
        for name in ("train", "val", "test")
        if (data_dir / f"{name}.csv").exists()
    }
    overlaps = find_cross_split_near_duplicates(
        splits,
        prefix_len=int(eval_cfg["near_dup_prefix_len"]),
        sim_threshold=float(eval_cfg["near_dup_similarity"]),
    )
    flips = [o for o in overlaps if o["label_flip"]]
    print(f"Raw split near-duplicate overlaps: {len(overlaps)} (label flips: {len(flips)})")
    for o in flips[:10]:
        print("  FLIP:", o)


if __name__ == "__main__":
    main()
