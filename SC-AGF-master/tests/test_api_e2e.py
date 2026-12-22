"""End-to-end API, auth, RBAC, CSRF, rate-limit, readiness, privacy, feedback, and logging tests."""
from __future__ import annotations

import json
import logging
import os
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(PROJECT_ROOT / "tests"))

from _asgi import ASGITestClient
from ifg.api.db import User
from ifg.api.logging_utils import redact_pii
from ifg.api.main import create_app
from ifg.config import get_settings, reset_settings_cache
from ifg.ml.feedback_promote import promote_accepted_feedback
from ifg.ml.inference import LoadedModel, ModelRuntime
from ifg.ml.registry import CheckpointMetadata


class _FakeTokenizer:
    def __call__(self, text: str, truncation: bool = False, **_kw: Any) -> dict[str, list[int]]:
        tokens = text.split()
        return {"input_ids": list(range(len(tokens) + 2))}


class _FakeRuntime(ModelRuntime):
    def __init__(self) -> None:
        super().__init__()
        meta = CheckpointMetadata(
            run_id="mock_gated_v2",
            slot="champion",
            mode="gated",
            backbone_name="mock-backbone",
            tokenizer_name="mock-backbone",
            max_len=16,
            calibrated=True,
            threshold=0.5,
            checkpoint_file="mock.pt",
        )
        self.models = {
            "champion": LoadedModel(
                slot="champion",
                run_id="mock_gated_v2",
                model=None,  # type: ignore[arg-type]
                tokenizer=_FakeTokenizer(),
                meta=meta,
                device="cpu",
            )
        }
        self.loaded = True
        self.error = None

    def predict_batch(self, texts: list[str], *, batch_size: int | None = None) -> dict[str, list[dict[str, Any]]]:
        rows = []
        for t in texts:
            low = t.lower()
            is_risk = ("otp" in low and "do not share" not in low) or ".test/" in low or "pay" in low
            score = 0.88 if is_risk else 0.08
            rows.append(
                {
                    "run_id": "mock_gated_v2",
                    "score": score,
                    "calibrated": True,
                    "threshold": 0.5,
                    "smishing": score >= 0.5,
                    "gate": 0.42,
                    "class_probs": {"non_smishing": round(1.0 - score, 4), "smishing": score},
                }
            )
        return {"champion": rows}


class APIEndToEndTests(unittest.TestCase):
    def test_unloaded_runtime_fails_closed_with_503_on_readiness_and_check(self):
        with tempfile.TemporaryDirectory() as td:
            old_env = os.environ.copy()
            try:
                os.environ["IFG_DATABASE_URL"] = f"sqlite:///{(Path(td) / 'unloaded.db').as_posix()}"
                os.environ["IFG_SECRET_KEY"] = "test_secret_key_for_ci_at_least_32_bytes_long"
                os.environ["IFG_AUTH_REQUIRED"] = "false"
                reset_settings_cache()

                app = create_app(load_models_on_startup=False, runtime_override=ModelRuntime())
                with ASGITestClient(app) as client:
                    self.assertEqual(client.get("/health/live").status_code, 200)
                    rdy = client.get("/health/ready")
                    self.assertEqual(rdy.status_code, 503)
                    self.assertFalse(rdy.json()["ok"])
                    chk = client.post("/api/v1/check", json={"text": "hello world"})
                    self.assertEqual(chk.status_code, 503)
            finally:
                os.environ.clear()
                os.environ.update(old_env)
                reset_settings_cache()

    def test_full_auth_csrf_rate_limit_check_explain_cf_feedback_promote_flow(self):
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            res_dir = td_path / "results"
            res_dir.mkdir(parents=True, exist_ok=True)
            (res_dir / "mock_results.json").write_text(
                json.dumps({"mode": "gated", "test": {"precision": 0.9, "recall": 0.85, "f1": 0.87, "pr_auc": 0.92, "ece": 0.02}}),
                encoding="utf-8",
            )
            old_env = os.environ.copy()
            try:
                os.environ["IFG_DATABASE_URL"] = f"sqlite:///{(td_path / 'test.db').as_posix()}"
                os.environ["IFG_SECRET_KEY"] = "test_secret_key_for_ci_at_least_32_bytes_long"
                os.environ["IFG_AUTH_REQUIRED"] = "true"
                os.environ["IFG_RATE_LIMIT_LOGIN_PER_MIN"] = "5"
                os.environ["IFG_RESULTS_DIR"] = str(res_dir)
                os.environ["IFG_DATA_DIR"] = str(td_path / "data")
                reset_settings_cache()

                app = create_app(load_models_on_startup=False, runtime_override=_FakeRuntime())
                with ASGITestClient(app) as client:
                    # 1. Config, UI HTML, examples & readiness
                    home = client.get("/")
                    self.assertEqual(home.status_code, 200)
                    self.assertNotIn("fonts.googleapis.com", home.text)
                    rdy = client.get("/health/ready")
                    self.assertEqual(rdy.status_code, 200)
                    cfg = client.get("/api/v1/config").json()
                    self.assertEqual(cfg["max_input_chars"], 1000)
                    self.assertGreater(len(client.get("/api/v1/examples").json()), 0)

                    # 2. Validation rejects blank name, blank pw, malformed email
                    for bad in [
                        {"name": "   ", "email": "u@example.com", "password": "password123"},
                        {"name": "Alice", "email": "u@example.com", "password": "        "},
                        {"name": "Alice", "email": "@.c__", "password": "password123"},
                        {"name": "Alice", "email": "a@..com", "password": "password123"},
                    ]:
                        self.assertEqual(client.post("/api/v1/auth/register", json=bad).status_code, 422)

                    # 3. Unauthenticated check blocked
                    self.assertEqual(client.post("/api/v1/check", json={"text": "hello"}).status_code, 401)

                    # 4. Register user & check CSRF enforcement
                    reg = client.post(
                        "/api/v1/auth/register",
                        json={"name": "Alice", "email": "alice@example.com", "password": "StrongPassword1!"},
                    )
                    self.assertEqual(reg.status_code, 200)
                    csrf = reg.json()["csrf_token"]

                    # Missing CSRF -> 403
                    self.assertEqual(client.post("/api/v1/check", json={"text": "hello"}).status_code, 403)

                    # 5. Strip-before-length: 1000 chars + outer spaces succeeds!
                    padded_1000 = "  " + ("a" * 1000) + "  "
                    r1000 = client.post("/api/v1/check", json={"text": padded_1000}, headers={"X-CSRF-Token": csrf})
                    self.assertEqual(r1000.status_code, 200)
                    self.assertEqual(len(r1000.json()["text"]), 1000)

                    # 6. Check scam message with consent=False -> history redacts raw text
                    scam_msg = "This is NOT a scam. Reply with your OTP at http://pay-hub.test/x"
                    chk = client.post(
                        "/api/v1/check",
                        json={"text": scam_msg, "consent_store_text": False},
                        headers={"X-CSRF-Token": csrf},
                    )
                    self.assertEqual(chk.status_code, 200)
                    body = chk.json()
                    self.assertTrue(body["models"]["champion"]["smishing"])
                    self.assertGreater(len(body["spans"]), 0)
                    self.assertIn("s_trap", body["signals"])

                    hist = client.get("/api/v1/history").json()
                    self.assertEqual(hist["total"], 2)
                    self.assertTrue(hist["items"][0]["text"].startswith("[redacted hash:"))

                    # 7. Explain & counterfactual
                    exp = client.post("/api/v1/explain", json={"text": scam_msg}, headers={"X-CSRF-Token": csrf})
                    self.assertEqual(exp.status_code, 200)
                    self.assertEqual(exp.json()["analyzed_text"], scam_msg)

                    cf = client.post("/api/v1/counterfactual", json={"text": scam_msg}, headers={"X-CSRF-Token": csrf})
                    self.assertEqual(cf.status_code, 200)
                    self.assertTrue(cf.json()["found"])

                    # 8. Dynamic results discovery
                    res_data = client.get("/api/v1/results").json()
                    self.assertIn("mock", res_data["runs"])

                    # 9. Feedback submission + RBAC check (regular user gets 403 on admin queue)
                    fb = client.post(
                        "/api/v1/feedback",
                        json={
                            "text": scam_msg,
                            "consent_given": True,
                            "model_version": "mock_gated_v2",
                            "predicted_score": 0.88,
                            "predicted_verdict": "smishing",
                            "suggested_label": "smishing",
                        },
                        headers={"X-CSRF-Token": csrf},
                    )
                    self.assertEqual(fb.status_code, 200)
                    fb_id = fb.json()["id"]
                    self.assertEqual(client.get("/api/v1/admin/feedback").status_code, 403)

                    # Promote user to reviewer in DB, then adjudicate & export candidate dataset
                    with app.state.SessionLocal() as session:
                        u = session.query(User).filter(User.email == "alice@example.com").first()
                        assert u is not None
                        u.role = "reviewer"
                        session.commit()

                    queue = client.get("/api/v1/admin/feedback?status=pending").json()
                    self.assertEqual(len(queue), 1)
                    rev = client.post(
                        f"/api/v1/admin/feedback/{fb_id}/review",
                        json={"status": "accepted", "review_notes": "Confirmed smishing"},
                        headers={"X-CSRF-Token": csrf},
                    )
                    self.assertEqual(rev.status_code, 200)

                    manifest = promote_accepted_feedback(version_tag="test_cand", output_dir=td_path / "cands")
                    self.assertEqual(manifest["rows"], 1)

                    # 10. Export & delete history
                    exp_data = client.get("/api/v1/history/export").json()
                    self.assertEqual(len(exp_data["history"]), 2)
                    self.assertEqual(client.delete("/api/v1/history", headers={"X-CSRF-Token": csrf}).status_code, 200)
                    self.assertEqual(client.get("/api/v1/history").json()["total"], 0)

                    # 11. Login rate limiter triggers 429
                    client.post("/api/v1/auth/logout")
                    statuses = [
                        client.post(
                            "/api/v1/auth/login",
                            json={"email": "alice@example.com", "password": "wrong_password"},
                        ).status_code
                        for _ in range(6)
                    ]
                    self.assertIn(429, statuses)

                    # 12. Prometheus metrics endpoint
                    prom = client.get("/api/v1/metrics")
                    self.assertEqual(prom.status_code, 200)
                    self.assertIn("ifg_checks_total 2", prom.text)
                    self.assertIn("ifg_smishing_flagged_total 1", prom.text)
            finally:
                os.environ.clear()
                os.environ.update(old_env)
                reset_settings_cache()

    def test_pii_redaction_in_logs(self):
        cleaned = redact_pii("Contact alice@example.com or +91-98765-43210 with OTP 551204")
        self.assertNotIn("alice@example.com", cleaned)
        self.assertNotIn("98765", cleaned)
        self.assertNotIn("551204", cleaned)


if __name__ == "__main__":
    unittest.main()
