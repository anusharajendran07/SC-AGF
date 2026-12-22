"""Compatibility wrapper forwarding to ifg.ml.features."""
from ifg.ml.features import (
    FEATURE_NAMES,
    IDX_IRONY,
    IDX_TRAP,
    N_FEATURES,
    describe_signals,
    extract,
    extract_many,
    spans_for,
)

__all__ = [
    "FEATURE_NAMES",
    "IDX_IRONY",
    "IDX_TRAP",
    "N_FEATURES",
    "describe_signals",
    "extract",
    "extract_many",
    "spans_for",
]
