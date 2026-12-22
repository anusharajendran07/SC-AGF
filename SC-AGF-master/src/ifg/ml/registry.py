"""Checkpoint metadata, SHA-256 verification, and model registry management."""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field


class CheckpointMetadata(BaseModel):
    run_id: str
    slot: str = "champion"
    model_type: str = "scagf"  # "scagf" | "hf_seq_cls"
    mode: str = "gated"
    drop: str = "none"
    backbone_name: str
    tokenizer_name: str
    max_len: int
    proj_dim: int = 256
    num_classes: int = 2
    class_names: list[str] = Field(default_factory=lambda: ["non_smishing", "smishing"])
    feature_schema_version: str = "2.0.0"
    feature_names: list[str] = Field(default_factory=list)
    seed: int = 42
    data_version: str = "v2"
    calibrated: bool = False
    calibration_method: str = "none"
    temperature: float = 1.0
    threshold: float = 0.5
    metrics: dict[str, Any] = Field(default_factory=dict)
    checkpoint_file: str
    sha256: str = ""
    created_at_utc: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())


def compute_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def metadata_path_for(checkpoint_path: Path) -> Path:
    return checkpoint_path.with_suffix(".meta.json")


def save_metadata(checkpoint_path: Path, meta: CheckpointMetadata) -> Path:
    meta.checkpoint_file = checkpoint_path.name
    if checkpoint_path.exists() and not meta.sha256:
        meta.sha256 = compute_sha256(checkpoint_path)
    mpath = metadata_path_for(checkpoint_path)
    mpath.parent.mkdir(parents=True, exist_ok=True)
    with open(mpath, "w", encoding="utf-8") as fh:
        json.dump(meta.model_dump(), fh, indent=2)
    return mpath


def load_metadata(checkpoint_path: Path, verify_hash: bool = True) -> CheckpointMetadata:
    mpath = metadata_path_for(checkpoint_path)
    if not mpath.exists():
        raise FileNotFoundError(f"Missing checkpoint metadata: {mpath}")
    with open(mpath, "r", encoding="utf-8") as fh:
        meta = CheckpointMetadata(**json.load(fh))
    if verify_hash and meta.sha256 and checkpoint_path.exists():
        actual = compute_sha256(checkpoint_path)
        if actual != meta.sha256:
            raise ValueError(f"Checksum mismatch for {checkpoint_path}: expected {meta.sha256}, got {actual}")
    return meta


def validate_compatibility(
    meta: CheckpointMetadata,
    expected_feature_names: list[str],
) -> None:
    if meta.model_type == "scagf" and meta.mode != "text" and meta.feature_names:
        if meta.feature_names != expected_feature_names:
            raise ValueError(
                f"Feature schema mismatch for run {meta.run_id}: checkpoint expects {len(meta.feature_names)} "
                f"features {meta.feature_names[:5]}..., current extractor has {len(expected_feature_names)}"
            )


class ModelRegistryEntry(BaseModel):
    slot: str
    run_id: str
    checkpoint_path: str
    active: bool = True
    shadow: bool = False


class ModelRegistry(BaseModel):
    version: int = 1
    entries: list[ModelRegistryEntry] = Field(default_factory=list)
    updated_at_utc: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())


def load_registry(models_dir: Path) -> ModelRegistry:
    reg_file = models_dir / "registry.json"
    if reg_file.exists():
        with open(reg_file, "r", encoding="utf-8") as fh:
            return ModelRegistry(**json.load(fh))

    # Auto-discover metadata or known checkpoints in models_dir without hardcoding fixed names
    entries: list[ModelRegistryEntry] = []
    if models_dir.exists():
        for pt in sorted(models_dir.glob("*.pt")):
            meta_file = metadata_path_for(pt)
            run_id = pt.stem
            slot = "baseline" if "baseline" in run_id else run_id
            if meta_file.exists():
                with open(meta_file, "r", encoding="utf-8") as fh:
                    meta_data = json.load(fh)
                slot = meta_data.get("slot", slot)
                run_id = meta_data.get("run_id", run_id)
            entries.append(
                ModelRegistryEntry(
                    slot=slot,
                    run_id=run_id,
                    checkpoint_path=pt.name,
                    active=True,
                    shadow=False,
                )
            )
    return ModelRegistry(entries=entries)


def save_registry(models_dir: Path, registry: ModelRegistry) -> Path:
    models_dir.mkdir(parents=True, exist_ok=True)
    registry.updated_at_utc = datetime.now(timezone.utc).isoformat()
    reg_file = models_dir / "registry.json"
    with open(reg_file, "w", encoding="utf-8") as fh:
        json.dump(registry.model_dump(), fh, indent=2)
    return reg_file
