"""Authentication, password hashing, strict validation, CSRF, and sliding-window rate limiting."""
from __future__ import annotations

import hashlib
import hmac
import re
import secrets
import threading
import time
from collections import defaultdict, deque
from typing import Any

from fastapi import Depends, HTTPException, Request

from ifg.api.db import ApiKey, User

EMAIL_RE = re.compile(r"^[A-Za-z0-9.!#$%&'*+/=?^_`{|}~-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+$")


def hash_password(password: str, salt: bytes) -> bytes:
    return hashlib.scrypt(password.encode("utf-8"), salt=salt, n=2**14, r=8, p=1)


def verify_password(password: str, salt: bytes, expected_hash: bytes) -> bool:
    actual = hash_password(password, salt)
    return hmac.compare_digest(actual, expected_hash)


def validate_email(raw: str) -> str:
    email = raw.strip().lower()
    if not email or len(email) > 254 or ".." in email or not EMAIL_RE.match(email):
        raise ValueError("Enter a valid email address")
    return email


def validate_display_name(raw: str) -> str:
    cleaned = raw.strip()
    if not cleaned:
        raise ValueError("Name must contain non-whitespace characters")
    if len(cleaned) > 60:
        raise ValueError("Name must be at most 60 characters")
    return cleaned


def validate_password(raw: str) -> str:
    if not raw or not raw.strip():
        raise ValueError("Password cannot be blank or whitespace-only")
    if len(raw) < 8:
        raise ValueError("Password must be at least 8 characters")
    if len(raw) > 200:
        raise ValueError("Password must be at most 200 characters")
    return raw


class SlidingWindowLimiter:
    """Thread-safe in-memory sliding-window rate limiter (per-key per-minute)."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._buckets: dict[str, deque[float]] = defaultdict(deque)

    def check(self, key: str, limit: int, window_sec: float = 60.0) -> None:
        now = time.monotonic()
        cutoff = now - window_sec
        with self._lock:
            q = self._buckets[key]
            while q and q[0] < cutoff:
                q.popleft()
            if len(q) >= limit:
                raise HTTPException(status_code=429, detail="Rate limit exceeded. Please wait before retrying.")
            q.append(now)

    def clear(self) -> None:
        with self._lock:
            self._buckets.clear()


def ensure_csrf_token(request: Request) -> str:
    tok = request.session.get("csrf")
    if not tok:
        tok = secrets.token_urlsafe(32)
        request.session["csrf"] = tok
    return str(tok)


def verify_csrf(request: Request) -> None:
    expected = request.session.get("csrf")
    provided = request.headers.get("X-CSRF-Token")
    if not expected or not provided or not hmac.compare_digest(str(expected), str(provided)):
        raise HTTPException(status_code=403, detail="Invalid or missing CSRF token")


def get_current_user(request: Request) -> dict[str, Any] | None:
    uid = request.session.get("uid")
    if not uid:
        return None
    SessionLocal = request.app.state.SessionLocal
    with SessionLocal() as session:
        user = session.query(User).filter(User.id == int(uid)).first()
        if user is None:
            return None
        return {"id": user.id, "email": user.email, "name": user.name, "role": user.role}


def require_user(request: Request) -> dict[str, Any]:
    user = get_current_user(request)
    if user is None:
        raise HTTPException(status_code=401, detail="Please sign in")
    return user


def require_reviewer(user: dict[str, Any] = Depends(require_user)) -> dict[str, Any]:
    if user.get("role") not in {"reviewer", "admin"}:
        raise HTTPException(status_code=403, detail="Reviewer privileges required")
    return user


def generate_api_key() -> tuple[str, str, str]:
    """Return (raw_key_shown_once, key_prefix, sha256_hash)."""
    raw = f"ifg_{secrets.token_urlsafe(30)}"
    prefix = raw[:12]
    digest = hash_api_key(raw)
    return raw, prefix, digest


def hash_api_key(raw_key: str) -> str:
    return hashlib.sha256(raw_key.encode("utf-8")).hexdigest()


def require_api_key(request: Request) -> dict[str, Any]:
    raw_key = request.headers.get("X-API-Key", "").strip()
    if not raw_key or not raw_key.startswith("ifg_"):
        raise HTTPException(status_code=401, detail="Valid X-API-Key header required")
    digest = hash_api_key(raw_key)
    SessionLocal = request.app.state.SessionLocal
    from datetime import datetime, timezone

    with SessionLocal() as session:
        rec = session.query(ApiKey).filter(ApiKey.key_hash == digest, ApiKey.revoked == False).first()  # noqa: E712
        if rec is None:
            raise HTTPException(status_code=401, detail="Invalid or revoked API key")
        rec.last_used_at = datetime.now(timezone.utc)
        session.commit()
        return {"id": rec.id, "user_id": rec.user_id, "name": rec.name, "scopes": rec.scopes, "prefix": rec.key_prefix}
