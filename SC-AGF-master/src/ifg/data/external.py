"""External unlabeled dataset preparation and rate-only summary helpers."""
from __future__ import annotations

from typing import Any

import numpy as np

from .text_processing import dedup_key, preprocess_text


def prepare_unlabeled_external_rows(rows: list[dict[str, Any]], text_col: str = "MainText") -> list[dict[str, Any]]:
    """Clean and deduplicate external rows without inventing ground-truth labels."""
    if not rows:
        return []
    if text_col not in rows[0]:
        raise ValueError(f"External dataset must contain a {text_col} column")

    seen: set[str] = set()
    kept: list[dict[str, Any]] = []
    for row in rows:
        raw = row.get(text_col)
        if raw is None or (isinstance(raw, float) and np.isnan(raw)):
            continue
        raw_str = str(raw).replace("\ufffd", "").strip()
        if not raw_str:
            continue
        cleaned = preprocess_text(raw_str)
        key = dedup_key(cleaned)
        if key in seen:
            continue
        seen.add(key)
        copy = dict(row)
        copy["text"] = cleaned
        kept.append(copy)
    return kept


def prepare_unlabeled_external_data(data: Any) -> Any:
    """DataFrame-compatible wrapper around prepare_unlabeled_external_rows."""
    import pandas as pd

    if "MainText" not in data.columns:
        raise ValueError("External dataset must contain a MainText column")

    rows = data.loc[data["MainText"].notna()].copy()
    rows["text"] = rows["MainText"].astype(str).str.replace("\ufffd", "", regex=False).str.strip()
    rows = rows.loc[rows["text"].str.len() > 0].copy()
    rows["text"] = rows["text"].map(preprocess_text)
    keys = rows["text"].map(dedup_key)
    return rows.loc[~keys.duplicated()].reset_index(drop=True)


def summarize_unlabeled_predictions(probabilities: Any, threshold: float = 0.5) -> dict[str, Any]:
    """Summarize predicted-positive counts/rates (never reports recall for unlabeled sets)."""
    scores = np.asarray(probabilities, dtype=float)
    if scores.ndim != 1 or scores.size == 0:
        raise ValueError("Probabilities must be a non-empty one-dimensional sequence")
    if not np.isfinite(scores).all() or ((scores < 0) | (scores > 1)).any():
        raise ValueError("Probabilities must be finite values between 0 and 1")
    if not 0.0 <= threshold <= 1.0:
        raise ValueError("Threshold must be between 0 and 1")

    predicted_positive = int((scores >= threshold).sum())
    return {
        "n": int(scores.size),
        "threshold": float(threshold),
        "predicted_positive": predicted_positive,
        "predicted_positive_rate": round(predicted_positive / scores.size, 4),
    }
