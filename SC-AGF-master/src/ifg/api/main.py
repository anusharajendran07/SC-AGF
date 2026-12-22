"""Unified, production-ready, zero-hardcoding FastAPI server for IntelliFusionGuard."""
from __future__ import annotations

import base64
import csv
import hashlib
import io
import json
import secrets
import sqlite3
import time
import uuid
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, PlainTextResponse
from pydantic import BaseModel, Field, field_validator
from sqlalchemy.exc import IntegrityError
from starlette.middleware.sessions import SessionMiddleware

from ifg.api.db import (
    ApiKey,
    AuditLog,
    CampaignCluster,
    CheckHistory,
    FeedbackReport,
    User,
    check_db_alive,
    create_session_factory,
    expiry_timestamp,
    init_db,
    purge_expired_history,
)
from ifg.api.logging_utils import configure_logging
from ifg.api.security import (
    SlidingWindowLimiter,
    ensure_csrf_token,
    generate_api_key,
    get_current_user,
    hash_password,
    require_api_key,
    require_reviewer,
    require_user,
    validate_display_name,
    validate_email,
    validate_password,
    verify_csrf,
    verify_password,
)
from ifg.config import get_settings
from ifg.data.text_processing import preprocess_text
from ifg.ml.campaigns import cluster_campaigns
from ifg.ml.counterfactual import find_counterfactual
from ifg.ml.drift import evaluate_drift
from ifg.ml.features import describe_signals, spans_for
from ifg.ml.inference import ModelRuntime
from ifg.ml.link_forensics import analyze_links
from ifg.ml.llm_advisor import analyze_message_with_llm, extract_sms_from_screenshot_vl
from ifg.ml.ocr import extract_text_from_image
from ifg.ml.playbooks import classify_playbooks
from ifg.ml.redteam import run_redteam_stress_test


class _MetricsStore:
    def __init__(self) -> None:
        self.requests_total = 0
        self.errors_total = 0
        self.checks_total = 0
        self.smishing_flagged_total = 0
        self.truncated_total = 0
        self.recent_scores: list[float] = []
        self.recent_gates: list[float] = []

    def record_check(self, scores: list[float], gates: list[float], any_smish: bool, truncated: bool) -> None:
        self.checks_total += 1
        if any_smish:
            self.smishing_flagged_total += 1
        if truncated:
            self.truncated_total += 1
        self.recent_scores.extend(scores)
        self.recent_gates.extend(gates)
        if len(self.recent_scores) > 2000:
            self.recent_scores = self.recent_scores[-2000:]
        if len(self.recent_gates) > 2000:
            self.recent_gates = self.recent_gates[-2000:]


class MessageRequest(BaseModel):
    text: str
    consent_store_text: bool = False

    @field_validator("text", mode="before")
    @classmethod
    def _clean_before_length(cls, value: Any) -> str:
        cleaned = preprocess_text(value)
        max_chars = int(get_settings().max_input_chars)
        if len(cleaned) > max_chars:
            raise ValueError(f"Text must be at most {max_chars} characters after trimming")
        return cleaned


class RegisterRequest(BaseModel):
    name: str
    email: str
    password: str

    @field_validator("name")
    @classmethod
    def _val_name(cls, v: str) -> str:
        return validate_display_name(v)

    @field_validator("email")
    @classmethod
    def _val_email(cls, v: str) -> str:
        return validate_email(v)

    @field_validator("password")
    @classmethod
    def _val_pw(cls, v: str) -> str:
        return validate_password(v)


class LoginRequest(BaseModel):
    email: str
    password: str = Field(min_length=1, max_length=200)

    @field_validator("email")
    @classmethod
    def _val_email(cls, v: str) -> str:
        return validate_email(v)


class FeedbackCreateRequest(BaseModel):
    text: str = ""
    consent_given: bool = False
    model_version: str = Field(min_length=1, max_length=128)
    predicted_score: float | None = Field(default=None, ge=0.0, le=1.0)
    predicted_verdict: str = Field(min_length=1, max_length=32)
    suggested_label: str
    language: str = Field(default="unknown", max_length=32)
    notes: str = Field(default="", max_length=500)

    @field_validator("suggested_label")
    @classmethod
    def _val_label(cls, v: str) -> str:
        lbl = v.strip().lower()
        if lbl not in {"ham", "spam", "smishing"}:
            raise ValueError("suggested_label must be one of ham, spam, smishing")
        return lbl


class FeedbackReviewRequest(BaseModel):
    status: str
    review_notes: str = Field(default="", max_length=500)
    redact_text: bool = False

    @field_validator("status")
    @classmethod
    def _val_status(cls, v: str) -> str:
        st = v.strip().lower()
        if st not in {"accepted", "rejected", "uncertain"}:
            raise ValueError("status must be accepted, rejected, or uncertain")
        return st


class BatchScanRequest(BaseModel):
    messages: list[str] | None = None
    csv_text: str | None = None
    persist_campaigns: bool = True


class OCRRequest(BaseModel):
    image_base64: str = Field(min_length=1)
    content_type: str = Field(default="image/png", max_length=40)


class LLMAnalyzeRequest(BaseModel):
    text: str = Field(min_length=1, max_length=4000)
    consent_cloud_llm: bool = False


class LLMVisionOCRRequest(BaseModel):
    image_base64: str = Field(min_length=1)
    content_type: str = Field(default="image/jpeg", max_length=40)
    consent_cloud_llm: bool = False


class ApiKeyCreateRequest(BaseModel):
    name: str = Field(min_length=1, max_length=80)

    @field_validator("name")
    @classmethod
    def _val_name(cls, v: str) -> str:
        cleaned = v.strip()
        if not cleaned:
            raise ValueError("API key name must contain non-whitespace characters")
        return cleaned


def _detect_conflict_alert(
    primary: dict[str, Any],
    sig_dict: dict[str, Any],
    playbooks: dict[str, Any],
    link_forensics: list[dict[str, Any]],
) -> str | None:
    """Shared conflict detector used by both /api/v1/check and /api/v1/batch/scan."""
    if primary.get("smishing"):
        return None
    has_high_link = any(lf["risk_level"] == "high" for lf in link_forensics)
    has_brand_mismatch = any("brand_link_mismatch" in (lf.get("flags") or []) for lf in link_forensics)
    sb = primary.get("stream_breakdown") or {}
    sig_score_val = sb.get("signal_score")
    has_risk_pb = bool(playbooks.get("has_risk_playbook"))
    if (
        float(sig_dict.get("s_trap", 0.0)) > 0.5
        or (float(sig_dict.get("ask_secret", 0.0)) > 0.5 and float(sig_dict.get("has_link", 0.0)) > 0.5)
        or has_high_link
        or has_brand_mismatch
    ):
        return (
            "Signal/Forensics Conflict: Heuristic signals or Link Forensics flagged high-risk cues "
            "(e.g. trap wording, credential+link request, or brand-domain mismatch) even though the neural "
            "model scored below threshold. Do not trust this message blindly."
        )
    if sb.get("stream_conflict") or (has_risk_pb and sig_score_val is not None and float(sig_score_val) >= 0.5):
        return (
            "Two-Stream Disagreement: The semantic text stream and heuristic signal stream/playbook diverged "
            "on this message (often caused by OCR glitches, novel phrasing, or obfuscation). Review manually."
        )
    return None


def create_app(*, load_models_on_startup: bool = True, runtime_override: ModelRuntime | None = None) -> FastAPI:
    settings = get_settings()
    logger = configure_logging(settings.log_level, settings.log_json)
    engine, SessionLocal = create_session_factory(settings.database_url)
    limiter = SlidingWindowLimiter()
    metrics = _MetricsStore()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        init_db(engine)
        with SessionLocal() as session:
            purged = purge_expired_history(session)
            if purged:
                logger.info("Purged %d expired history rows", purged)
        if runtime_override is not None:
            app.state.runtime = runtime_override
        elif load_models_on_startup:
            rt = ModelRuntime()
            try:
                rt.load_all()
                logger.info("Loaded %d active model slot(s)", len(rt.models))
            except Exception as exc:
                logger.warning("Model load failed at startup: %s", exc)
            app.state.runtime = rt
        yield
        engine.dispose()

    app = FastAPI(title="IntelliFusionGuard", version="2.0.0", lifespan=lifespan)
    app.state.settings = settings
    app.state.engine = engine
    app.state.SessionLocal = SessionLocal
    app.state.limiter = limiter
    app.state.metrics = metrics
    app.state.runtime = runtime_override or ModelRuntime()

    app.add_middleware(
        SessionMiddleware,
        secret_key=settings.resolve_secret_key(),
        same_site="lax",
        https_only=settings.cookie_secure,
        max_age=settings.cookie_max_age_seconds,
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_credentials=True,
        allow_methods=["GET", "POST", "DELETE"],
        allow_headers=["Content-Type", "X-CSRF-Token"],
    )

    @app.middleware("http")
    async def _security_and_logging(request: Request, call_next):
        req_id = str(uuid.uuid4())[:12]
        t0 = time.perf_counter()
        metrics.requests_total += 1
        response = await call_next(request)
        if response.status_code >= 500:
            metrics.errors_total += 1
        latency_ms = round((time.perf_counter() - t0) * 1000, 2)
        response.headers["X-Request-Id"] = req_id
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"
        response.headers["Content-Security-Policy"] = (
            "default-src 'self'; script-src 'self' 'unsafe-inline'; style-src 'self' 'unsafe-inline'; "
            "img-src 'self' data:; font-src 'self'; connect-src 'self'; frame-ancestors 'none'"
        )
        if settings.cookie_secure:
            response.headers["Strict-Transport-Security"] = "max-age=31536000; includeSubDomains"
        logger.info(
            "http_request",
            extra={
                "request_id": req_id,
                "method": request.method,
                "path": request.url.path,
                "status": response.status_code,
                "latency_ms": latency_ms,
            },
        )
        return response

    def _active_user_or_guest(request: Request) -> dict[str, Any] | None:
        if settings.auth_required:
            return require_user(request)
        return get_current_user(request)

    def _require_ready(request: Request) -> ModelRuntime:
        rt: ModelRuntime = request.app.state.runtime
        if not rt.is_ready():
            raise HTTPException(
                status_code=503,
                detail=f"Model runtime not ready: {rt.error or 'no active models loaded'}",
            )
        return rt

    @app.get("/")
    def home() -> FileResponse:
        web_index = Path(__file__).resolve().parent.parent / "web" / "index.html"
        return FileResponse(web_index)

    @app.get("/health/live")
    def health_live() -> dict[str, Any]:
        return {"ok": True, "env": settings.env}

    @app.get("/health/ready")
    def health_ready(request: Request) -> JSONResponse:
        rt: ModelRuntime = request.app.state.runtime
        db_ok = check_db_alive(engine)
        ready = rt.is_ready() and db_ok
        payload = {
            "ok": ready,
            "db_ok": db_ok,
            "models_loaded": list(rt.models.keys()),
            "shadow_models": list(rt.shadow_models.keys()),
            "error": rt.error,
        }
        return JSONResponse(payload, status_code=200 if ready else 503)

    @app.get("/api/v1/metrics")
    def prometheus_metrics() -> PlainTextResponse:
        lines = [
            f"ifg_requests_total {metrics.requests_total}",
            f"ifg_errors_total {metrics.errors_total}",
            f"ifg_checks_total {metrics.checks_total}",
            f"ifg_smishing_flagged_total {metrics.smishing_flagged_total}",
            f"ifg_truncated_total {metrics.truncated_total}",
        ]
        return PlainTextResponse("\n".join(lines) + "\n", media_type="text/plain; version=0.0.4")

    @app.get("/api/v1/config")
    def public_config(request: Request) -> dict[str, Any]:
        rt: ModelRuntime = request.app.state.runtime
        slots = {
            slot: {
                "run_id": lm.meta.run_id,
                "mode": lm.meta.mode,
                "backbone": lm.meta.backbone_name,
                "calibrated": lm.meta.calibrated,
                "threshold": settings.threshold_override if settings.threshold_override is not None else lm.meta.threshold,
                "max_len": lm.meta.max_len,
                "class_names": lm.meta.class_names,
            }
            for slot, lm in rt.models.items()
        }
        return {
            "auth_required": settings.auth_required,
            "max_input_chars": settings.max_input_chars,
            "explain_max_words": settings.explain_max_words,
            "counterfactual_max_edits": settings.counterfactual_max_edits,
            "batch_upload_max_rows": settings.batch_upload_max_rows,
            "enable_live_link_probe": settings.enable_live_link_probe,
            "ocr_engine": settings.ocr_engine,
            "llm_configured": settings.llm_configured(),
            "llm_model": settings.llm_model,
            "store_raw_history_default": settings.store_raw_history_default,
            "retention_days": settings.retention_days,
            "ready": rt.is_ready(),
            "model_slots": slots,
            "csrf_token": ensure_csrf_token(request),
        }

    @app.get("/api/v1/examples")
    def get_examples() -> list[dict[str, Any]]:
        assert settings.config_dir is not None
        ex_file = settings.config_dir / "examples.json"
        if not ex_file.exists():
            return []
        with open(ex_file, "r", encoding="utf-8") as fh:
            return json.load(fh)

    @app.post("/api/v1/auth/register")
    def register(body: RegisterRequest, request: Request) -> dict[str, Any]:
        ip = request.client.host if request.client else "unknown"
        limiter.check(f"reg:{ip}", settings.rate_limit_login_per_min)
        salt = secrets.token_bytes(16)
        pw_hash = hash_password(body.password, salt)
        with SessionLocal() as session:
            # First registered user in dev can remain standard user; admin/reviewer promoted explicitly in DB/CLI
            user = User(email=body.email, name=body.name, role="user", salt=salt, pw_hash=pw_hash)
            session.add(user)
            try:
                session.commit()
            except IntegrityError:
                session.rollback()
                raise HTTPException(status_code=409, detail="That email is already registered. Sign in instead.")
            session.refresh(user)
            uid = user.id
            role = user.role
        request.session["uid"] = uid
        csrf = ensure_csrf_token(request)
        return {"id": uid, "name": body.name, "email": body.email, "role": role, "csrf_token": csrf}

    @app.post("/api/v1/auth/login")
    def login(body: LoginRequest, request: Request) -> dict[str, Any]:
        ip = request.client.host if request.client else "unknown"
        limiter.check(f"login:{ip}:{body.email}", settings.rate_limit_login_per_min)
        with SessionLocal() as session:
            user = session.query(User).filter(User.email == body.email).first()
            ok = user is not None and verify_password(body.password, user.salt, user.pw_hash)
            if not ok or user is None:
                raise HTTPException(status_code=401, detail="Email or password is wrong")
            uid, name, email, role = user.id, user.name, user.email, user.role
        request.session["uid"] = uid
        csrf = ensure_csrf_token(request)
        return {"id": uid, "name": name, "email": email, "role": role, "csrf_token": csrf}

    @app.post("/api/v1/auth/logout")
    def logout(request: Request) -> dict[str, bool]:
        request.session.clear()
        return {"ok": True}

    @app.get("/api/v1/auth/me")
    def auth_me(request: Request, user: dict[str, Any] = Depends(require_user)) -> dict[str, Any]:
        return {**user, "csrf_token": ensure_csrf_token(request)}

    @app.post("/api/v1/check")
    def check_message(
        body: MessageRequest,
        request: Request,
        user: dict[str, Any] | None = Depends(_active_user_or_guest),
    ) -> dict[str, Any]:
        ip = request.client.host if request.client else "unknown"
        limiter.check(f"api:{ip}", settings.rate_limit_api_per_min)
        if settings.auth_required and user is not None:
            verify_csrf(request)
        rt = _require_ready(request)

        models_out = rt.predict_one(body.text)
        sig_dict = describe_signals(body.text)
        spans = spans_for(body.text)
        playbooks = classify_playbooks(body.text, sig_dict)
        link_forensics = analyze_links(body.text)

        # Compute truncation status accurately against loaded tokenizer(s)
        max_len_used = min(lm.meta.max_len for lm in rt.models.values())
        first_tok = next(iter(rt.models.values())).tokenizer
        tok_ids = first_tok(body.text, truncation=False)["input_ids"]
        truncated = len(tok_ids) > max_len_used

        scores_list = [float(v["score"]) for v in models_out.values()]
        gates_list = [float(v["gate"]) for v in models_out.values() if v.get("gate") is not None]
        any_smish = any(bool(v["smishing"]) for v in models_out.values())
        metrics.record_check(scores_list, gates_list, any_smish, truncated)

        primary_slot = next(iter(models_out.keys()))
        primary = models_out[primary_slot]
        verdict = "smishing" if primary["smishing"] else "non_smishing"

        # Detect signal-vs-model conflict (shared with batch scanner)
        conflict_alert = _detect_conflict_alert(primary, sig_dict, playbooks, link_forensics)

        if user is not None:
            store_text = body.consent_store_text or settings.store_raw_history_default
            t_hash = hashlib.sha256(body.text.encode("utf-8")).hexdigest()
            with SessionLocal() as session:
                session.add(
                    CheckHistory(
                        user_id=user["id"],
                        text_stored=body.text if store_text else None,
                        text_hash=t_hash,
                        consent_stored=store_text,
                        scores_json=json.dumps(models_out),
                        verdict=verdict,
                        model_version=primary["run_id"],
                        expires_at=expiry_timestamp(settings.retention_days),
                    )
                )
                session.commit()

        return {
            "text": body.text,
            "models": models_out,
            "spans": spans,
            "signals": sig_dict,
            "playbooks": playbooks,
            "link_forensics": link_forensics,
            "conflict_alert": conflict_alert,
            "truncation": {
                "truncated": truncated,
                "token_count": len(tok_ids),
                "max_tokens": max_len_used,
            },
            "disclaimer": (
                "Rule spans, playbooks, and link forensics are heuristic/structural cues for SC-AGF, not proof of "
                "why any neural model decided. Scores are probabilities only when calibrated=true."
            ),
        }

    @app.post("/api/v1/explain")
    def explain_message(
        body: MessageRequest,
        request: Request,
        user: dict[str, Any] | None = Depends(_active_user_or_guest),
    ) -> dict[str, Any]:
        ip = request.client.host if request.client else "unknown"
        limiter.check(f"api:{ip}", settings.rate_limit_api_per_min)
        if settings.auth_required and user is not None:
            verify_csrf(request)
        rt = _require_ready(request)

        raw_words = body.text.split()
        max_words = settings.explain_max_words
        truncated = len(raw_words) > max_words
        analyzed_words = raw_words[:max_words]
        analyzed_text = " ".join(analyzed_words)

        # Reference score matches the EXACT text being perturbed
        if len(analyzed_words) == 1:
            ref_out = rt.predict_one(analyzed_text)
            rows = [{"word": analyzed_words[0], "deltas": {slot: 0.0 for slot in ref_out}}]
        else:
            variants = [analyzed_text] + [
                " ".join(analyzed_words[:i] + analyzed_words[i + 1 :]) for i in range(len(analyzed_words))
            ]
            batched = rt.predict_batch(variants)
            ref_out = {slot: preds[0] for slot, preds in batched.items()}
            rows = []
            for i, word in enumerate(analyzed_words):
                deltas = {
                    slot: round(float(ref_out[slot]["score"] - batched[slot][i + 1]["score"]), 6)
                    for slot in ref_out
                }
                rows.append({"word": word, "deltas": deltas})

        return {
            "analyzed_text": analyzed_text,
            "truncated": truncated,
            "analyzed_word_count": len(analyzed_words),
            "max_words": max_words,
            "reference": ref_out,
            "words": rows,
            "spans": spans_for(analyzed_text),
            "signals": describe_signals(analyzed_text),
            "disclaimer": (
                "Leave-one-word-out perturbation probe on the analyzed window; measures score sensitivity, "
                "not causal proof."
            ),
        }

    @app.post("/api/v1/counterfactual")
    def counterfactual_endpoint(
        body: MessageRequest,
        request: Request,
        user: dict[str, Any] | None = Depends(_active_user_or_guest),
    ) -> dict[str, Any]:
        ip = request.client.host if request.client else "unknown"
        limiter.check(f"api:{ip}", settings.rate_limit_api_per_min)
        if settings.auth_required and user is not None:
            verify_csrf(request)
        rt = _require_ready(request)
        return find_counterfactual(body.text, rt.predict_batch, max_edits=settings.counterfactual_max_edits)

    @app.post("/api/v1/redteam")
    def redteam_endpoint(
        body: MessageRequest,
        request: Request,
        user: dict[str, Any] | None = Depends(_active_user_or_guest),
    ) -> dict[str, Any]:
        ip = request.client.host if request.client else "unknown"
        limiter.check(f"api:{ip}", settings.rate_limit_api_per_min)
        if settings.auth_required and user is not None:
            verify_csrf(request)
        rt = _require_ready(request)
        return run_redteam_stress_test(body.text, rt.predict_batch)

    @app.post("/api/v1/batch/scan")
    def batch_scan_endpoint(
        body: BatchScanRequest,
        request: Request,
        user: dict[str, Any] | None = Depends(_active_user_or_guest),
    ) -> dict[str, Any]:
        ip = request.client.host if request.client else "unknown"
        limiter.check(f"api:{ip}", settings.rate_limit_api_per_min)
        if settings.auth_required and user is not None:
            verify_csrf(request)
        rt = _require_ready(request)

        raw_messages: list[str] = []
        if body.messages:
            raw_messages.extend(body.messages)
        elif body.csv_text:
            if len(body.csv_text.encode("utf-8")) > settings.batch_max_bytes:
                raise HTTPException(status_code=413, detail=f"Batch payload exceeds {settings.batch_max_bytes} bytes")
            bad_chars = sum(1 for ch in body.csv_text if ch in ("\u0000", "\ufffd") or (ord(ch) < 32 and ch not in "\n\r\t"))
            if body.csv_text and bad_chars / len(body.csv_text) > 0.05:
                raise HTTPException(
                    status_code=422,
                    detail="Binary or non-text content detected. Upload a UTF-8 .csv/.txt file or use Screenshot OCR for images.",
                )
            text_io = io.StringIO(body.csv_text.strip())
            sample_lines = body.csv_text.lstrip().splitlines()
            first_line = sample_lines[0].strip() if sample_lines else ""
            header_names = {"text", "message", "sms", "maintext"}
            if first_line.lower() in header_names:
                raw_messages = sample_lines[1:]
            elif "," in first_line and any(k in first_line.lower() for k in header_names):
                reader = csv.DictReader(text_io)
                text_col = next((c for c in (reader.fieldnames or []) if c.strip().lower() in header_names), None)
                if text_col:
                    raw_messages = [str(r.get(text_col, "")) for r in reader]
                else:
                    raw_messages = sample_lines
            else:
                raw_messages = sample_lines

        valid_msgs: list[str] = []
        skipped = 0
        for m in raw_messages:
            try:
                cleaned = preprocess_text(m)
            except Exception:
                skipped += 1
                continue
            valid_msgs.append(cleaned[: settings.max_input_chars])

        if not valid_msgs:
            raise HTTPException(status_code=422, detail="No valid non-empty messages found in batch")
        if len(valid_msgs) > settings.batch_upload_max_rows:
            raise HTTPException(status_code=413, detail=f"Batch exceeds max allowed {settings.batch_upload_max_rows} rows")

        batched = rt.predict_batch(valid_msgs)
        primary_slot = next(iter(batched.keys()))
        rows: list[dict[str, Any]] = []
        pb_counts: dict[str, int] = {}

        for i, txt in enumerate(valid_msgs):
            pred = batched[primary_slot][i]
            sigs = describe_signals(txt)
            pb_info = classify_playbooks(txt, sigs)
            pb = pb_info["primary"]
            links = analyze_links(txt, enable_live_probe=False)
            conflict = _detect_conflict_alert(pred, sigs, pb_info, links)
            if pred["smishing"] or conflict:
                pb_counts[pb["title"]] = pb_counts.get(pb["title"], 0) + 1
            rows.append(
                {
                    "index": i + 1,
                    "text": txt,
                    "score": pred["score"],
                    "smishing": pred["smishing"],
                    "needs_review": bool(conflict),
                    "conflict_alert": conflict,
                    "threshold": pred["threshold"],
                    "gate": pred.get("gate"),
                    "playbook": pb["title"],
                    "high_risk_links": sum(1 for lf in links if lf["risk_level"] == "high"),
                    "flagged_links": sum(1 for lf in links if lf["risk_level"] in {"high", "medium"}),
                }
            )

        clusters = cluster_campaigns(rows, jaccard_threshold=settings.campaign_jaccard_threshold)
        if body.persist_campaigns and clusters:
            with SessionLocal() as session:
                for cl in clusters:
                    existing = session.query(CampaignCluster).filter(CampaignCluster.cluster_id == cl["cluster_id"]).first()
                    if existing:
                        existing.size = max(existing.size, cl["size"])
                        existing.mean_score = cl["mean_score"]
                        existing.domains_json = json.dumps(cl["domains"])
                        existing.playbooks_json = json.dumps(cl["top_playbooks"])
                        existing.updated_at = datetime.now(timezone.utc)
                    else:
                        session.add(
                            CampaignCluster(
                                cluster_id=cl["cluster_id"],
                                size=cl["size"],
                                template_skeleton=cl["template_skeleton"],
                                mean_score=cl["mean_score"],
                                domains_json=json.dumps(cl["domains"]),
                                playbooks_json=json.dumps(cl["top_playbooks"]),
                            )
                        )
                session.commit()

        smish_n = sum(1 for r in rows if r["smishing"])
        review_n = sum(1 for r in rows if r["needs_review"])
        return {
            "slot": primary_slot,
            "total": len(rows),
            "skipped_blank": skipped,
            "smishing_count": smish_n,
            "needs_review_count": review_n,
            "non_smishing_count": len(rows) - smish_n,
            "top_playbooks": sorted(pb_counts.items(), key=lambda x: x[1], reverse=True),
            "campaigns": clusters,
            "results": rows,
        }

    @app.get("/api/v1/campaigns")
    def list_campaigns(user: dict[str, Any] | None = Depends(_active_user_or_guest)) -> list[dict[str, Any]]:
        with SessionLocal() as session:
            rows = (
                session.query(CampaignCluster)
                .order_by(CampaignCluster.size.desc(), CampaignCluster.updated_at.desc())
                .limit(50)
                .all()
            )
            return [
                {
                    "cluster_id": r.cluster_id,
                    "size": r.size,
                    "template_skeleton": r.template_skeleton,
                    "mean_score": r.mean_score,
                    "domains": json.loads(r.domains_json),
                    "top_playbooks": json.loads(r.playbooks_json),
                    "updated_at": r.updated_at.isoformat() if r.updated_at else None,
                }
                for r in rows
            ]

    @app.delete("/api/v1/campaigns")
    def clear_campaigns(
        request: Request,
        user: dict[str, Any] | None = Depends(_active_user_or_guest),
    ) -> dict[str, Any]:
        if settings.auth_required and user is not None:
            verify_csrf(request)
        with SessionLocal() as session:
            deleted = session.query(CampaignCluster).delete(synchronize_session=False)
            session.commit()
        return {"ok": True, "deleted": int(deleted)}

    @app.delete("/api/v1/campaigns/{cluster_id}")
    def delete_campaign(
        cluster_id: str,
        request: Request,
        user: dict[str, Any] | None = Depends(_active_user_or_guest),
    ) -> dict[str, bool]:
        if settings.auth_required and user is not None:
            verify_csrf(request)
        with SessionLocal() as session:
            row = session.query(CampaignCluster).filter(CampaignCluster.cluster_id == cluster_id).first()
            if row is None:
                raise HTTPException(status_code=404, detail="Campaign cluster not found")
            session.delete(row)
            session.commit()
        return {"ok": True}

    @app.post("/api/v1/ocr")
    def ocr_endpoint(
        body: OCRRequest,
        request: Request,
        user: dict[str, Any] | None = Depends(_active_user_or_guest),
    ) -> dict[str, Any]:
        ip = request.client.host if request.client else "unknown"
        limiter.check(f"api:{ip}", settings.rate_limit_api_per_min)
        if settings.auth_required and user is not None:
            verify_csrf(request)
        raw_b64 = body.image_base64.split(",", 1)[-1]
        try:
            img_bytes = base64.b64decode(raw_b64, validate=True)
        except Exception:
            raise HTTPException(status_code=422, detail="Invalid base64 image payload")
        try:
            return extract_text_from_image(img_bytes, content_type=body.content_type)
        except ValueError as ve:
            raise HTTPException(status_code=422, detail=str(ve))
        except RuntimeError as re_err:
            raise HTTPException(status_code=501, detail=str(re_err))

    @app.post("/api/v1/llm/analyze")
    def llm_analyze_endpoint(
        body: LLMAnalyzeRequest,
        request: Request,
        user: dict[str, Any] | None = Depends(_active_user_or_guest),
    ) -> dict[str, Any]:
        ip = request.client.host if request.client else "unknown"
        limiter.check(f"api:{ip}", settings.rate_limit_api_per_min)
        if settings.auth_required and user is not None:
            verify_csrf(request)
        if not body.consent_cloud_llm:
            raise HTTPException(
                status_code=422,
                detail="Explicit consent (consent_cloud_llm=true) is required before sending SMS text to the external LLM.",
            )
        rt = request.app.state.runtime
        sig_dict = describe_signals(body.text)
        links = analyze_links(body.text, enable_live_probe=False)
        scagf_ctx: dict[str, Any] = {
            "has_high_link": any(lf["risk_level"] == "high" for lf in links),
            "has_brand_mismatch": any("brand_link_mismatch" in (lf.get("flags") or []) for lf in links),
            "flagged_brands": [lf["impersonated_brand"] for lf in links if lf.get("impersonated_brand")],
            "playbook": classify_playbooks(body.text, sig_dict)["primary"]["title"],
        }
        if rt.is_ready():
            preds = rt.predict_one(body.text)
            primary = next(iter(preds.values()))
            scagf_ctx["scagf_score"] = primary["score"]
            scagf_ctx["scagf_threshold"] = primary["threshold"]
            scagf_ctx["scagf_smishing"] = primary["smishing"]
        try:
            return analyze_message_with_llm(body.text, scagf_context=scagf_ctx)
        except PermissionError as pe:
            raise HTTPException(status_code=501, detail=str(pe))
        except RuntimeError as re_err:
            raise HTTPException(status_code=502, detail=str(re_err))

    @app.post("/api/v1/llm/vision-ocr")
    def llm_vision_ocr_endpoint(
        body: LLMVisionOCRRequest,
        request: Request,
        user: dict[str, Any] | None = Depends(_active_user_or_guest),
    ) -> dict[str, Any]:
        ip = request.client.host if request.client else "unknown"
        limiter.check(f"api:{ip}", settings.rate_limit_api_per_min)
        if settings.auth_required and user is not None:
            verify_csrf(request)
        if not body.consent_cloud_llm:
            raise HTTPException(
                status_code=422,
                detail="Explicit consent (consent_cloud_llm=true) is required before sending a screenshot to the external Vision LLM.",
            )
        raw_b64 = body.image_base64.split(",", 1)[-1]
        try:
            img_bytes = base64.b64decode(raw_b64, validate=True)
        except Exception:
            raise HTTPException(status_code=422, detail="Invalid base64 image payload")
        try:
            return extract_sms_from_screenshot_vl(img_bytes, content_type=body.content_type)
        except ValueError as ve:
            raise HTTPException(status_code=422, detail=str(ve))
        except PermissionError as pe:
            raise HTTPException(status_code=501, detail=str(pe))
        except RuntimeError as re_err:
            raise HTTPException(status_code=502, detail=str(re_err))

    @app.post("/api/v1/keys")
    def create_api_key(
        body: ApiKeyCreateRequest,
        request: Request,
        user: dict[str, Any] = Depends(require_user),
    ) -> dict[str, Any]:
        verify_csrf(request)
        raw_key, prefix, digest = generate_api_key()
        with SessionLocal() as session:
            rec = ApiKey(user_id=user["id"], name=body.name, key_prefix=prefix, key_hash=digest, scopes="scan")
            session.add(rec)
            session.commit()
            session.refresh(rec)
            return {"id": rec.id, "name": rec.name, "prefix": prefix, "api_key": raw_key, "created_at": rec.created_at.isoformat()}

    @app.get("/api/v1/keys")
    def list_api_keys(user: dict[str, Any] = Depends(require_user)) -> list[dict[str, Any]]:
        with SessionLocal() as session:
            rows = session.query(ApiKey).filter(ApiKey.user_id == user["id"], ApiKey.revoked == False).order_by(ApiKey.id.desc()).all()  # noqa: E712
            return [
                {
                    "id": r.id,
                    "name": r.name,
                    "prefix": r.key_prefix,
                    "scopes": r.scopes,
                    "last_used_at": r.last_used_at.isoformat() if r.last_used_at else None,
                    "created_at": r.created_at.isoformat() if r.created_at else None,
                }
                for r in rows
            ]

    @app.delete("/api/v1/keys/{key_id}")
    def revoke_api_key(key_id: int, request: Request, user: dict[str, Any] = Depends(require_user)) -> dict[str, bool]:
        verify_csrf(request)
        with SessionLocal() as session:
            rec = session.query(ApiKey).filter(ApiKey.id == key_id, ApiKey.user_id == user["id"]).first()
            if rec is None:
                raise HTTPException(status_code=404, detail="API key not found")
            rec.revoked = True
            session.commit()
        return {"ok": True}

    @app.post("/api/v1/webhook/scan")
    def webhook_scan(body: MessageRequest, request: Request, key_info: dict[str, Any] = Depends(require_api_key)) -> dict[str, Any]:
        limiter.check(f"key:{key_info['id']}", settings.rate_limit_api_per_min)
        rt = _require_ready(request)
        models_out = rt.predict_one(body.text)
        sig_dict = describe_signals(body.text)
        playbooks = classify_playbooks(body.text, sig_dict)
        links = analyze_links(body.text)
        primary_slot = next(iter(models_out.keys()))
        primary = models_out[primary_slot]
        return {
            "slot": primary_slot,
            "model_version": primary["run_id"],
            "verdict": "smishing" if primary["smishing"] else "non_smishing",
            "score": primary["score"],
            "calibrated": primary["calibrated"],
            "threshold": primary["threshold"],
            "stream_breakdown": primary.get("stream_breakdown"),
            "primary_playbook": playbooks["primary"],
            "link_forensics": links,
        }

    @app.get("/api/v1/history")
    def get_history(user: dict[str, Any] = Depends(require_user), limit: int = 50, offset: int = 0) -> dict[str, Any]:
        limit = max(1, min(limit, 200))
        offset = max(0, offset)
        with SessionLocal() as session:
            total = session.query(CheckHistory).filter(CheckHistory.user_id == user["id"]).count()
            rows = (
                session.query(CheckHistory)
                .filter(CheckHistory.user_id == user["id"])
                .order_by(CheckHistory.id.desc())
                .offset(offset)
                .limit(limit)
                .all()
            )
            items = [
                {
                    "id": r.id,
                    "text": r.text_stored if r.text_stored is not None else f"[redacted hash:{r.text_hash[:12]}]",
                    "consent_stored": r.consent_stored,
                    "scores": json.loads(r.scores_json),
                    "verdict": r.verdict,
                    "model_version": r.model_version,
                    "created_at": r.created_at.isoformat() if r.created_at else None,
                }
                for r in rows
            ]
        return {"total": total, "items": items}

    @app.get("/api/v1/history/export")
    def export_my_data(user: dict[str, Any] = Depends(require_user)) -> dict[str, Any]:
        with SessionLocal() as session:
            hist = session.query(CheckHistory).filter(CheckHistory.user_id == user["id"]).all()
            fb = session.query(FeedbackReport).filter(FeedbackReport.user_id == user["id"]).all()
            return {
                "user": user,
                "history": [
                    {
                        "id": r.id,
                        "text": r.text_stored,
                        "text_hash": r.text_hash,
                        "scores": json.loads(r.scores_json),
                        "verdict": r.verdict,
                        "created_at": r.created_at.isoformat() if r.created_at else None,
                    }
                    for r in hist
                ],
                "feedback": [
                    {
                        "id": f.id,
                        "suggested_label": f.suggested_label,
                        "status": f.status,
                        "created_at": f.created_at.isoformat() if f.created_at else None,
                    }
                    for f in fb
                ],
            }

    @app.delete("/api/v1/history")
    def clear_history(request: Request, user: dict[str, Any] = Depends(require_user)) -> dict[str, Any]:
        verify_csrf(request)
        with SessionLocal() as session:
            deleted = session.query(CheckHistory).filter(CheckHistory.user_id == user["id"]).delete(synchronize_session=False)
            session.commit()
        return {"ok": True, "deleted": int(deleted)}

    @app.get("/api/v1/results")
    def list_results(user: dict[str, Any] | None = Depends(_active_user_or_guest)) -> dict[str, Any]:
        assert settings.results_dir is not None
        rdir = settings.results_dir
        runs: dict[str, Any] = {}
        aux: dict[str, Any] = {}
        if rdir.exists():
            for jf in sorted(rdir.glob("*.json")):
                with open(jf, "r", encoding="utf-8") as fh:
                    data = json.load(fh)
                if jf.name.endswith("_results.json"):
                    key = jf.name[: -len("_results.json")]
                    runs[key] = data
                else:
                    aux[jf.stem] = data
        return {"runs": runs, **aux}

    @app.get("/api/v1/drift")
    def drift_status(user: dict[str, Any] = Depends(require_user)) -> dict[str, Any]:
        ref = [0.05] * 90 + [0.95] * 10
        cur = metrics.recent_scores if len(metrics.recent_scores) >= 10 else ref
        return evaluate_drift(ref, cur, metrics.recent_gates or None)

    @app.post("/api/v1/feedback")
    def submit_feedback(
        body: FeedbackCreateRequest,
        request: Request,
        user: dict[str, Any] = Depends(require_user),
    ) -> dict[str, Any]:
        verify_csrf(request)
        stored_msg: str | None = None
        raw_text = body.text.strip()
        if body.consent_given and raw_text:
            stored_msg = preprocess_text(raw_text)[: settings.max_input_chars]
        t_hash = hashlib.sha256((raw_text or body.model_version).encode("utf-8")).hexdigest()
        with SessionLocal() as session:
            rep = FeedbackReport(
                user_id=user["id"],
                message_text=stored_msg,
                text_hash=t_hash,
                consent_given=body.consent_given,
                model_version=body.model_version,
                predicted_score=body.predicted_score,
                predicted_verdict=body.predicted_verdict,
                suggested_label=body.suggested_label,
                language=body.language,
                notes=body.notes,
                status="pending",
            )
            session.add(rep)
            session.commit()
            session.refresh(rep)
            return {"id": rep.id, "status": rep.status}

    @app.get("/api/v1/feedback/mine")
    def my_feedback(user: dict[str, Any] = Depends(require_user)) -> list[dict[str, Any]]:
        with SessionLocal() as session:
            rows = (
                session.query(FeedbackReport)
                .filter(FeedbackReport.user_id == user["id"])
                .order_by(FeedbackReport.id.desc())
                .all()
            )
            return [
                {
                    "id": r.id,
                    "text": r.message_text if r.message_text is not None else "[not retained]",
                    "model_version": r.model_version,
                    "predicted_verdict": r.predicted_verdict,
                    "suggested_label": r.suggested_label,
                    "status": r.status,
                    "created_at": r.created_at.isoformat() if r.created_at else None,
                }
                for r in rows
            ]

    @app.delete("/api/v1/feedback/{feedback_id}")
    def delete_my_feedback(feedback_id: int, request: Request, user: dict[str, Any] = Depends(require_user)) -> dict[str, bool]:
        verify_csrf(request)
        with SessionLocal() as session:
            rep = (
                session.query(FeedbackReport)
                .filter(FeedbackReport.id == feedback_id, FeedbackReport.user_id == user["id"])
                .first()
            )
            if rep is None:
                raise HTTPException(status_code=404, detail="Feedback record not found")
            session.delete(rep)
            session.commit()
        return {"ok": True}

    @app.get("/api/v1/admin/feedback")
    def list_review_queue(status: str = "pending", reviewer: dict[str, Any] = Depends(require_reviewer)) -> list[dict[str, Any]]:
        with SessionLocal() as session:
            rows = (
                session.query(FeedbackReport)
                .filter(FeedbackReport.status == status)
                .order_by(FeedbackReport.id.asc())
                .limit(100)
                .all()
            )
            return [
                {
                    "id": r.id,
                    "text": r.message_text,
                    "consent_given": r.consent_given,
                    "model_version": r.model_version,
                    "predicted_score": r.predicted_score,
                    "predicted_verdict": r.predicted_verdict,
                    "suggested_label": r.suggested_label,
                    "language": r.language,
                    "notes": r.notes,
                    "status": r.status,
                    "created_at": r.created_at.isoformat() if r.created_at else None,
                }
                for r in rows
            ]

    @app.post("/api/v1/admin/feedback/{feedback_id}/review")
    def review_feedback(
        feedback_id: int,
        body: FeedbackReviewRequest,
        request: Request,
        reviewer: dict[str, Any] = Depends(require_reviewer),
    ) -> dict[str, Any]:
        verify_csrf(request)
        with SessionLocal() as session:
            rep = session.query(FeedbackReport).filter(FeedbackReport.id == feedback_id).first()
            if rep is None:
                raise HTTPException(status_code=404, detail="Feedback record not found")
            rep.status = body.status
            rep.reviewer_id = reviewer["id"]
            rep.review_notes = body.review_notes
            rep.reviewed_at = datetime.now(timezone.utc)
            if body.redact_text:
                rep.message_text = None
            session.add(
                AuditLog(
                    actor_user_id=reviewer["id"],
                    action="review_feedback",
                    detail_json=json.dumps({"feedback_id": feedback_id, "status": body.status}),
                )
            )
            session.commit()
            return {"id": rep.id, "status": rep.status}

    return app


app = create_app(load_models_on_startup=True)


def run() -> None:
    import uvicorn

    s = get_settings()
    uvicorn.run("ifg.api.main:app", host=s.host, port=s.port, reload=False)


if __name__ == "__main__":
    run()
