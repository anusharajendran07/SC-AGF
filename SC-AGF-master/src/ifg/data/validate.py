"""Dataset validation gate CLI (blocks training/release on schema, dup, pair, or leak violations)."""
from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path
from typing import Any

from ifg.config import get_model_config, get_settings
from ifg.data.audit import find_cross_split_near_duplicates
from ifg.data.text_processing import dedup_key, preprocess_text


def _read_csv(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    with open(path, "r", encoding="utf-8", errors="replace", newline="") as fh:
        reader = csv.DictReader(fh)
        return list(reader.fieldnames or []), list(reader)


def validate_labeled_split(path: Path, required_cols: tuple[str, ...] = ("LABEL", "IS_SMISHING", "TEXT")) -> list[str]:
    errors: list[str] = []
    if not path.exists():
        return [f"Missing file: {path}"]
    cols, rows = _read_csv(path)
    missing = [c for c in required_cols if c not in cols]
    if missing:
        errors.append(f"{path.name}: missing columns {missing}")
        return errors
    if not rows:
        errors.append(f"{path.name}: file has 0 rows")
        return errors

    seen: dict[str, str] = {}
    for i, r in enumerate(rows, start=1):
        try:
            txt = preprocess_text(r["TEXT"])
        except Exception as exc:
            errors.append(f"{path.name} row {i}: invalid TEXT ({exc})")
            continue
        if r["IS_SMISHING"] not in {"0", "1"}:
            errors.append(f"{path.name} row {i}: invalid IS_SMISHING={r['IS_SMISHING']!r}")
        k = dedup_key(txt)
        if k in seen:
            if seen[k] != r["IS_SMISHING"]:
                errors.append(f"{path.name} row {i}: contradictory label for duplicate normalized text")
            else:
                errors.append(f"{path.name} row {i}: duplicate normalized text")
        else:
            seen[k] = r["IS_SMISHING"]
    return errors


def validate_paired_synthetic(train_extra: Path, heldout: Path) -> list[str]:
    errors: list[str] = []
    for p in (train_extra, heldout):
        errors.extend(validate_labeled_split(p, ("LABEL", "IS_SMISHING", "TEXT", "FAMILY", "TONE", "PAIR")))
    if errors:
        return errors

    _, t_rows = _read_csv(train_extra)
    _, h_rows = _read_csv(heldout)

    t_fams = {r["FAMILY"] for r in t_rows}
    h_fams = {r["FAMILY"] for r in h_rows}
    overlap = t_fams & h_fams
    if overlap:
        errors.append(f"train_extra and heldout_families share families: {sorted(overlap)}")

    for name, rows in ((train_extra.name, t_rows), (heldout.name, h_rows)):
        pairs: dict[str, list[dict[str, str]]] = defaultdict(list)
        for r in rows:
            pairs[r["PAIR"]].append(r)
        incomplete = [pid for pid, grp in pairs.items() if len(grp) != 2 or {x["IS_SMISHING"] for x in grp} != {"0", "1"}]
        if incomplete:
            errors.append(f"{name}: {len(incomplete)} incomplete or unbalanced pairs (e.g. {incomplete[:3]})")
    return errors


def validate_all(data_dir: Path | None = None, *, check_v2: bool = True, check_raw_leaks: bool = False) -> list[str]:
    settings = get_settings()
    model_cfg = get_model_config()
    eval_cfg = model_cfg["evaluation"]
    root_data = Path(data_dir) if data_dir is not None else settings.data_dir
    assert root_data is not None

    errors: list[str] = []

    # Validate synthetic pair sets if present
    te, hf = root_data / "train_extra.csv", root_data / "heldout_families.csv"
    if te.exists() or hf.exists():
        errors.extend(validate_paired_synthetic(te, hf))

    # Validate v2 splits if present
    v2_dir = root_data / "v2"
    if check_v2 and v2_dir.exists():
        splits: dict[str, list[dict[str, Any]]] = {}
        for s in ("train", "val", "test"):
            p = v2_dir / f"{s}.csv"
            errors.extend(validate_labeled_split(p, ("LABEL", "IS_SMISHING", "CLASS_ID", "TEXT", "CLUSTER_ID")))
            if p.exists():
                _, splits[s] = _read_csv(p)
        if len(splits) >= 2:
            overlaps = find_cross_split_near_duplicates(
                splits,
                prefix_len=int(eval_cfg["near_dup_prefix_len"]),
                sim_threshold=float(eval_cfg["near_dup_similarity"]),
            )
            if overlaps:
                errors.append(f"v2 splits contain {len(overlaps)} cross-split near-duplicate overlaps")

    # Optionally check raw train/val/test
    for s in ("train", "val", "test"):
        p = root_data / f"{s}.csv"
        if p.exists():
            errors.extend(validate_labeled_split(p))
    if check_raw_leaks and all((root_data / f"{s}.csv").exists() for s in ("train", "val", "test")):
        raw_splits = {s: _read_csv(root_data / f"{s}.csv")[1] for s in ("train", "val", "test")}
        overlaps = find_cross_split_near_duplicates(
            raw_splits,
            prefix_len=int(eval_cfg["near_dup_prefix_len"]),
            sim_threshold=float(eval_cfg["near_dup_similarity"]),
        )
        if overlaps:
            errors.append(f"raw splits contain {len(overlaps)} cross-split near-duplicate overlaps")
    return errors


def main() -> None:
    ap = argparse.ArgumentParser(description="Validate dataset schemas, pairs, duplicates, and cross-split leakage.")
    ap.add_argument("--data-dir", type=Path, default=None)
    ap.add_argument("--strict-raw", action="store_true", help="Fail if raw train/val/test have near-dup overlaps.")
    args = ap.parse_args()
    errs = validate_all(data_dir=args.data_dir, check_raw_leaks=args.strict_raw)
    if errs:
        for e in errs:
            print("VALIDATION ERROR:", e)
        raise SystemExit(1)
    print("Dataset validation passed.")


if __name__ == "__main__":
    main()
