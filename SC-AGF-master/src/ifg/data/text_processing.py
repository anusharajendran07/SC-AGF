"""Global Unicode-safe text preprocessing and deduplication keys."""
from __future__ import annotations

import hashlib
import unicodedata

import regex as re

_NON_ALNUM_UNICODE = re.compile(r"[^\p{L}\p{N}]+")


def preprocess_text(text: str, *, normalize_nfkc: bool = False) -> str:
    """Validate and deterministically trim SMS text without mutating internal semantics."""
    if not isinstance(text, str):
        raise TypeError("Text must be a string")
    cleaned = text.replace("\ufffd", "").strip()
    if normalize_nfkc:
        cleaned = unicodedata.normalize("NFKC", cleaned).strip()
    if not cleaned:
        raise ValueError("Text must contain non-whitespace characters")
    return cleaned


def preprocess_texts(texts: list[str], *, normalize_nfkc: bool = False) -> list[str]:
    return [preprocess_text(text, normalize_nfkc=normalize_nfkc) for text in texts]


def dedup_key(text: str) -> str:
    """Unicode-aware normalized key for deduplication.

    Falls back to a deterministic hash of the trimmed text when alphanumeric stripping
    would produce an empty string (e.g., emoji-only or punctuation-only strings).
    """
    cleaned = preprocess_text(text, normalize_nfkc=True)
    key = _NON_ALNUM_UNICODE.sub("", cleaned.casefold())
    if key:
        return key
    digest = hashlib.sha256(cleaned.encode("utf-8")).hexdigest()[:16]
    return f"__non_alnum_{digest}"
