"""Compatibility wrapper forwarding to ifg.data.text_processing."""
from ifg.data.text_processing import dedup_key, preprocess_text, preprocess_texts

__all__ = ["dedup_key", "preprocess_text", "preprocess_texts"]
