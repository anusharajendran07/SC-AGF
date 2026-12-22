"""Optional local OCR adapter for SMS screenshot inspection (zero cloud uploads)."""
from __future__ import annotations

import io
import threading
from typing import Any

from ifg.config import get_settings

ALLOWED_IMAGE_TYPES = {"image/png", "image/jpeg", "image/webp"}
MAX_IMAGE_BYTES = 4 * 1024 * 1024  # 4 MB

_RAPID_OCR_LOCK = threading.Lock()
_RAPID_OCR_INSTANCE: Any = None


def _get_rapid_ocr() -> Any:
    global _RAPID_OCR_INSTANCE
    if _RAPID_OCR_INSTANCE is None:
        with _RAPID_OCR_LOCK:
            if _RAPID_OCR_INSTANCE is None:
                from rapidocr_onnxruntime import RapidOCR  # type: ignore[import-not-found]

                _RAPID_OCR_INSTANCE = RapidOCR()
    return _RAPID_OCR_INSTANCE


def reset_ocr_cache() -> None:
    """Reset the cached OCR engine instance (useful for tests)."""
    global _RAPID_OCR_INSTANCE
    with _RAPID_OCR_LOCK:
        _RAPID_OCR_INSTANCE = None


def extract_text_from_image(
    image_bytes: bytes,
    content_type: str = "image/png",
    *,
    join_lines: bool = False,
) -> dict[str, Any]:
    """Extract text from an uploaded SMS screenshot using configured local OCR backend."""
    if content_type.lower() not in ALLOWED_IMAGE_TYPES:
        raise ValueError(f"Unsupported image type {content_type!r}. Use PNG, JPEG, or WEBP.")
    if not image_bytes:
        raise ValueError("Uploaded image is empty.")
    if len(image_bytes) > MAX_IMAGE_BYTES:
        raise ValueError(f"Image exceeds max allowed size ({MAX_IMAGE_BYTES // (1024 * 1024)} MB).")

    engine = get_settings().ocr_engine.lower()
    if engine in {"tesseract", "auto"}:
        try:
            import pytesseract  # type: ignore[import-not-found]
            from PIL import Image  # type: ignore[import-not-found]

            img = Image.open(io.BytesIO(image_bytes))
            extracted = str(pytesseract.image_to_string(img)).strip()
            lines = [ln.strip() for ln in extracted.splitlines() if ln.strip()]
            text = " ".join(lines) if join_lines else "\n".join(lines)
            return {"engine": "pytesseract", "text": text, "lines": lines, "available": True}
        except ImportError:
            pass
    if engine in {"rapidocr", "auto"}:
        try:
            ocr = _get_rapid_ocr()
            res, _ = ocr(image_bytes)
            lines = [str(row[1]).strip() for row in (res or []) if len(row) >= 2 and str(row[1]).strip()]
            text = " ".join(lines) if join_lines else "\n".join(lines)
            return {"engine": "rapidocr", "text": text, "lines": lines, "available": True}
        except ImportError:
            pass

    raise RuntimeError(
        "No local OCR engine is installed. Install 'pytesseract' + 'pillow' (with Tesseract binary) "
        "or 'rapidocr-onnxruntime' to enable screenshot text extraction."
    )
