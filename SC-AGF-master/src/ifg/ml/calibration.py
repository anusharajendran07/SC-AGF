"""Calibration (temperature scaling), cost-optimal thresholds, and statistical evaluation utilities."""
from __future__ import annotations

import math
from typing import Any

import numpy as np
from scipy.optimize import minimize_scalar
from sklearn.metrics import average_precision_score, precision_recall_fscore_support, roc_auc_score


def softmax_np(logits: np.ndarray) -> np.ndarray:
    z = logits - np.max(logits, axis=-1, keepdims=True)
    e = np.exp(z)
    return e / np.sum(e, axis=-1, keepdims=True)


def apply_temperature(logits: np.ndarray, temperature: float) -> np.ndarray:
    t = max(float(temperature), 1e-4)
    return softmax_np(logits / t)


def fit_temperature(logits: np.ndarray, labels: np.ndarray) -> float:
    """Fit scalar temperature T > 0 on validation logits by minimizing negative log-likelihood."""
    logits = np.asarray(logits, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.int64)
    if logits.ndim != 2 or len(logits) == 0:
        return 1.0

    def nll(temp: float) -> float:
        probs = apply_temperature(logits, temp)
        p_true = np.clip(probs[np.arange(len(labels)), labels], 1e-12, 1.0)
        return float(-np.mean(np.log(p_true)))

    res = minimize_scalar(nll, bounds=(0.1, 10.0), method="bounded")
    return round(float(res.x), 4) if res.success else 1.0


def expected_calibration_error(y_true_bin: np.ndarray, probs: np.ndarray, n_bins: int = 10) -> float:
    y = np.asarray(y_true_bin, dtype=float)
    p = np.asarray(probs, dtype=float)
    if len(y) == 0:
        return float("nan")
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        mask = (p >= bins[i]) & (p <= bins[i + 1]) if i == 0 else (p > bins[i]) & (p <= bins[i + 1])
        if np.any(mask):
            ece += float(np.mean(mask) * abs(np.mean(y[mask]) - np.mean(p[mask])))
    return round(ece, 4)


def brier_score(y_true_bin: np.ndarray, probs: np.ndarray) -> float:
    y = np.asarray(y_true_bin, dtype=float)
    p = np.asarray(probs, dtype=float)
    if len(y) == 0:
        return float("nan")
    return round(float(np.mean((p - y) ** 2)), 4)


def select_cost_threshold(
    y_true_bin: np.ndarray,
    probs: np.ndarray,
    *,
    cost_fp: float = 1.0,
    cost_fn: float = 5.0,
    steps: int = 91,
) -> dict[str, float]:
    """Choose operating threshold minimizing expected FP/FN cost on calibration/val set."""
    y = np.asarray(y_true_bin, dtype=int)
    p = np.asarray(probs, dtype=float)
    best_thr = 0.5
    best_cost = float("inf")
    for thr in np.linspace(0.05, 0.95, steps):
        pred = (p >= thr).astype(int)
        fp = int(((pred == 1) & (y == 0)).sum())
        fn = int(((pred == 0) & (y == 1)).sum())
        cost = cost_fp * fp + cost_fn * fn
        if cost < best_cost or (cost == best_cost and abs(thr - 0.5) < abs(best_thr - 0.5)):
            best_cost = float(cost)
            best_thr = float(thr)
    return {
        "threshold": round(best_thr, 4),
        "expected_cost": round(best_cost / max(len(y), 1), 4),
        "cost_fp": float(cost_fp),
        "cost_fn": float(cost_fn),
    }


def wilson_ci(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n <= 0:
        return 0.0, 0.0
    p = k / n
    denom = 1.0 + z * z / n
    center = p + z * z / (2.0 * n)
    margin = z * math.sqrt(p * (1.0 - p) / n + z * z / (4.0 * n * n))
    return round(max(0.0, (center - margin) / denom), 4), round(min(1.0, (center + margin) / denom), 4)


def mcnemar_exact(y_true_bin: np.ndarray, p_a: np.ndarray, p_b: np.ndarray, thr_a: float = 0.5, thr_b: float = 0.5) -> dict[str, Any]:
    y = np.asarray(y_true_bin, dtype=int)
    ca = (np.asarray(p_a) >= thr_a).astype(int) == y
    cb = (np.asarray(p_b) >= thr_b).astype(int) == y
    n10 = int((ca & ~cb).sum())
    n01 = int((~ca & cb).sum())
    n = n10 + n01
    if n == 0:
        pval = 1.0
    else:
        k = min(n10, n01)
        pval = min(1.0, 2.0 * sum(math.comb(n, i) for i in range(k + 1)) / (2**n))
    return {"a_only_correct": n10, "b_only_correct": n01, "discordant": n, "p_value": round(pval, 4)}


def compute_binary_metrics(
    y_true_bin: np.ndarray,
    probs: np.ndarray,
    threshold: float = 0.5,
    labels_str: list[str] | None = None,
) -> dict[str, Any]:
    y = np.asarray(y_true_bin, dtype=int)
    p = np.asarray(probs, dtype=float)
    pred = (p >= threshold).astype(int)

    tp = int(((pred == 1) & (y == 1)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    tn = int(((pred == 0) & (y == 0)).sum())

    pr, rc, f1, _ = precision_recall_fscore_support(y, pred, average="binary", zero_division=0)
    both_classes = len(set(y.tolist())) > 1
    ap = float(average_precision_score(y, p)) if both_classes else float("nan")
    roc = float(roc_auc_score(y, p)) if both_classes else float("nan")

    out: dict[str, Any] = {
        "n": int(len(y)),
        "threshold": round(float(threshold), 4),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "precision": round(float(pr), 4),
        "recall": round(float(rc), 4),
        "f1": round(float(f1), 4),
        "pr_auc": None if math.isnan(ap) else round(ap, 4),
        "roc_auc": None if math.isnan(roc) else round(roc, 4),
        "brier": brier_score(y, p),
        "ece": expected_calibration_error(y, p),
    }

    if labels_str is not None and len(labels_str) == len(y):
        lbl_arr = np.array([str(x).strip().lower() for x in labels_str])
        ham_mask = lbl_arr == "ham"
        spam_mask = lbl_arr == "spam"
        if ham_mask.any():
            ham_fp = int((pred[ham_mask] == 1).sum())
            ham_n = int(ham_mask.sum())
            out["ham_fpr"] = round(ham_fp / ham_n, 4)
            out["ham_fp_counts"] = {"k": ham_fp, "n": ham_n}
        if spam_mask.any():
            spam_fp = int((pred[spam_mask] == 1).sum())
            spam_n = int(spam_mask.sum())
            out["spam_fpr"] = round(spam_fp / spam_n, 4)
            out["spam_fp_counts"] = {"k": spam_fp, "n": spam_n}
    return out
