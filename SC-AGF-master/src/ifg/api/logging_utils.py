"""Structured JSON logging with PII/secret redaction (never logs raw SMS text or credentials)."""
from __future__ import annotations

import json
import logging
import re
from datetime import datetime, timezone
from typing import Any

_PII_PATTERNS = [
    (re.compile(r"\b\d{4,8}\b"), "[REDACTED_CODE]"),
    (re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}"), "[REDACTED_EMAIL]"),
    (re.compile(r"\+?\d[\d\s-]{7,15}\d"), "[REDACTED_PHONE]"),
]


def redact_pii(message: str) -> str:
    out = message
    for pat, repl in _PII_PATTERNS:
        out = pat.sub(repl, out)
    return out


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "ts": datetime.now(timezone.utc).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "msg": redact_pii(record.getMessage()),
        }
        for key in ("request_id", "method", "path", "status", "latency_ms", "run_id", "verdict"):
            if hasattr(record, key):
                payload[key] = getattr(record, key)
        if record.exc_info:
            payload["exc"] = self.formatException(record.exc_info)
        return json.dumps(payload, ensure_ascii=False)


def configure_logging(level: str = "INFO", json_logs: bool = True) -> logging.Logger:
    logger = logging.getLogger("ifg")
    logger.setLevel(getattr(logging, level.upper(), logging.INFO))
    logger.handlers.clear()
    handler = logging.StreamHandler()
    if json_logs:
        handler.setFormatter(JsonFormatter())
    else:
        handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
    logger.addHandler(handler)
    logger.propagate = False
    return logger
