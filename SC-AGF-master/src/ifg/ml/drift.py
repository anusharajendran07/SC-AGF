"""Population Stability Index (PSI) drift and gate-collapse diagnostics."""
from __future__ import annotations

import argparse
import json
from typing import Any

import numpy as np

from ifg.config import get_model_config, get_settings


def compute_psi(expected: np.ndarray, actual: np.ndarray, bins: int = 10) -> float:
    exp = np.asarray(expected, dtype=float)
    act = np.asarray(actual, dtype=float)
    if len(exp) == 0 or len(act) == 0:
        return 0.0
    edges = np.linspace(0.0, 1.0, bins + 1)
    exp_counts, _ = np.histogram(np.clip(exp, 0.0, 1.0), bins=edges)
    act_counts, _ = np.histogram(np.clip(act, 0.0, 1.0), bins=edges)

    eps = 1e-6
    exp_pct = np.maximum(exp_counts / len(exp), eps)
    act_pct = np.maximum(act_counts / len(act), eps)
    psi = float(np.sum((act_pct - exp_pct) * np.log(act_pct / exp_pct)))
    return round(psi, 4)


def evaluate_drift(
    reference_scores: list[float],
    current_scores: list[float],
    gate_values: list[float] | None = None,
) -> dict[str, Any]:
    cfg = get_model_config()["evaluation"]
    psi_warn = float(cfg["drift_psi_warning"])
    psi_alert = float(cfg["drift_psi_alert"])
    gate_std_min = float(cfg["gate_collapse_std_min"])

    psi = compute_psi(np.array(reference_scores), np.array(current_scores))
    status = "ok"
    if psi >= psi_alert:
        status = "alert"
    elif psi >= psi_warn:
        status = "warning"

    gate_report: dict[str, Any] | None = None
    if gate_values:
        gv = np.asarray(gate_values, dtype=float)
        g_std = float(np.std(gv))
        gate_report = {
            "n": len(gv),
            "mean": round(float(np.mean(gv)), 4),
            "std": round(g_std, 4),
            "collapsed": bool(g_std < gate_std_min),
            "min_required_std": gate_std_min,
        }

    return {
        "n_reference": len(reference_scores),
        "n_current": len(current_scores),
        "psi": psi,
        "status": status,
        "thresholds": {"warning": psi_warn, "alert": psi_alert},
        "gate": gate_report,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Compute drift metrics between reference and live score arrays.")
    ap.add_argument("--ref", required=True, help="JSON file containing float list of reference scores")
    ap.add_argument("--cur", required=True, help="JSON file containing float list of current scores")
    args = ap.parse_args()
    with open(args.ref, "r", encoding="utf-8") as fh:
        ref = json.load(fh)
    with open(args.cur, "r", encoding="utf-8") as fh:
        cur = json.load(fh)
    print(json.dumps(evaluate_drift(ref, cur), indent=2))


if __name__ == "__main__":
    main()
