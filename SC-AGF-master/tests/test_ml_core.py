"""Unit tests for SCAGF architecture, registry SHA-256 verification, calibration, counterfactuals, and drift."""
from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from ifg.ml.architecture import SCAGF, compute_gate_balance_loss, load_checkpoint_weights
from ifg.ml.calibration import (
    apply_temperature,
    compute_binary_metrics,
    expected_calibration_error,
    fit_temperature,
    mcnemar_exact,
    select_cost_threshold,
    wilson_ci,
)
from ifg.ml.counterfactual import find_counterfactual
from ifg.ml.drift import evaluate_drift
from ifg.ml.features import FEATURE_NAMES, IDX_IRONY, IDX_TRAP, N_FEATURES, extract_many
from ifg.ml.registry import CheckpointMetadata, load_metadata, save_metadata, validate_compatibility


class _DummyOut:
    def __init__(self, x: torch.Tensor) -> None:
        self.last_hidden_state = x


class _DummyEncoder(nn.Module):
    def __init__(self, hidden: int = 16) -> None:
        super().__init__()
        self.config = type("Cfg", (), {"hidden_size": hidden})()
        self.emb = nn.Embedding(128, hidden)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> _DummyOut:
        return _DummyOut(self.emb(input_ids % 128))


class ArchitectureTests(unittest.TestCase):
    def test_all_modes_forward_backward_and_text_has_no_unused_signal_params(self):
        texts = ["hello friend", "pay Rs 500 at http://pay.test/a", "oh great 'urgent'", "reply with OTP now"]
        sig = torch.tensor(extract_many(texts), dtype=torch.float32)
        ids = torch.randint(0, 100, (4, 12))
        mask = torch.ones(4, 12, dtype=torch.long)
        mask[0, 6:] = 0

        for mode in ("text", "concat", "gated", "residual_film"):
            enc = _DummyEncoder(16)
            model = SCAGF(enc, n_features=N_FEATURES, mode=mode, proj_dim=8, num_classes=3, idx_irony=IDX_IRONY, idx_trap=IDX_TRAP)
            if mode == "text":
                self.assertFalse(hasattr(model, "ps"))
            logits, gate = model(ids, mask, sig if mode != "text" else None)
            self.assertEqual(logits.shape, (4, 3))
            loss = nn.CrossEntropyLoss()(logits, torch.tensor([0, 2, 0, 2]))
            if gate is not None:
                loss = loss + 0.1 * compute_gate_balance_loss(gate)
            loss.backward()
            for p in model.parameters():
                if p.requires_grad:
                    self.assertIsNotNone(p.grad, f"Unused parameter with None grad in mode={mode}")

    def test_all_zero_attention_mask_does_not_produce_nan(self):
        model = SCAGF(_DummyEncoder(16), n_features=N_FEATURES, mode="gated", proj_dim=8, idx_irony=IDX_IRONY, idx_trap=IDX_TRAP)
        ids = torch.zeros(2, 6, dtype=torch.long)
        mask = torch.zeros(2, 6, dtype=torch.long)
        sig = torch.zeros(2, N_FEATURES, dtype=torch.float32)
        logits, gate = model(ids, mask, sig)
        self.assertTrue(torch.isfinite(logits).all())
        assert gate is not None
        self.assertTrue(torch.isfinite(gate).all())


class RegistryAndCalibrationTests(unittest.TestCase):
    def test_checkpoint_metadata_checksum_and_weights_only_load(self):
        with tempfile.TemporaryDirectory() as td:
            ckpt = Path(td) / "demo.pt"
            state = {"w": torch.ones(2, 2)}
            torch.save(state, ckpt)
            meta = CheckpointMetadata(
                run_id="demo",
                backbone_name="dummy",
                tokenizer_name="dummy",
                max_len=128,
                feature_names=list(FEATURE_NAMES),
                checkpoint_file="demo.pt",
            )
            save_metadata(ckpt, meta)
            loaded_meta = load_metadata(ckpt, verify_hash=True)
            self.assertEqual(loaded_meta.run_id, "demo")
            validate_compatibility(loaded_meta, FEATURE_NAMES)

            loaded_weights = load_checkpoint_weights(ckpt)
            self.assertTrue(torch.equal(loaded_weights["w"], state["w"]))

            # Tamper checkpoint -> checksum must fail
            torch.save({"w": torch.zeros(2, 2)}, ckpt)
            with self.assertRaises(ValueError):
                load_metadata(ckpt, verify_hash=True)

            # Schema mismatch -> must fail
            loaded_meta.feature_names = ["wrong"]
            with self.assertRaises(ValueError):
                validate_compatibility(loaded_meta, FEATURE_NAMES)

    def test_temperature_scaling_threshold_metrics_and_mcnemar(self):
        logits = np.array([[4.0, -4.0], [-4.0, 4.0], [3.0, -3.0], [-1.0, 1.0], [2.0, -2.0], [-3.0, 3.0]])
        labels = np.array([0, 1, 0, 1, 0, 1])
        temp = fit_temperature(logits, labels)
        self.assertGreater(temp, 0.0)
        probs = apply_temperature(logits, temp)[:, 1]
        ece = expected_calibration_error(labels, probs)
        self.assertGreaterEqual(ece, 0.0)
        thr = select_cost_threshold(labels, probs, cost_fp=1.0, cost_fn=5.0)
        self.assertTrue(0.05 <= thr["threshold"] <= 0.95)
        m = compute_binary_metrics(labels, probs, threshold=0.5, labels_str=["ham", "smishing", "spam", "smishing", "ham", "smishing"])
        self.assertEqual(m["ham_fpr"], 0.0)
        self.assertEqual(m["spam_fpr"], 0.0)
        lo, hi = wilson_ci(5, 10)
        self.assertLess(lo, hi)
        mc = mcnemar_exact(labels, probs, probs)
        self.assertEqual(mc["p_value"], 1.0)


class CounterfactualAndDriftTests(unittest.TestCase):
    def test_counterfactual_only_reports_verified_flip(self):
        def fake_predict_batch(texts: list[str]) -> dict[str, list[dict]]:
            out = []
            for t in texts:
                score = 0.9 if ("otp" in t.lower() or "http://" in t.lower()) else 0.1
                out.append({"score": score, "smishing": score >= 0.5, "run_id": "mock"})
            return {"champion": out}

        res = find_counterfactual("Reply with your OTP at http://evil.test/x", fake_predict_batch, max_edits=3)
        self.assertTrue(res["found"])
        self.assertFalse(res["new_verdict"])

        # Stubborn score that never flips
        def always_pos(texts: list[str]) -> dict[str, list[dict]]:
            return {"champion": [{"score": 0.95, "smishing": True, "run_id": "mock"} for _ in texts]}

        no_flip = find_counterfactual("hello world", always_pos, max_edits=2)
        self.assertFalse(no_flip["found"])

    def test_drift_detects_shift_and_gate_collapse(self):
        ref = [0.05] * 90 + [0.95] * 10
        cur = [0.95] * 90 + [0.05] * 10
        rep = evaluate_drift(ref, cur, gate_values=[0.52, 0.525, 0.521, 0.523])
        self.assertEqual(rep["status"], "alert")
        self.assertTrue(rep["gate"]["collapsed"])


if __name__ == "__main__":
    unittest.main()
