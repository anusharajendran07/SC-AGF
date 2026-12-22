"""Model loading service, batched inference, comparison, robustness, and external evaluation."""
from __future__ import annotations

import argparse
import csv
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from ifg.config import get_model_config, get_settings
from ifg.data.external import prepare_unlabeled_external_rows, summarize_unlabeled_predictions
from ifg.data.text_processing import preprocess_text, preprocess_texts
from ifg.ml.architecture import SCAGF, load_checkpoint_weights
from ifg.ml.calibration import apply_temperature, compute_binary_metrics, mcnemar_exact
from ifg.ml.features import FEATURE_NAMES, IDX_IRONY, IDX_TRAP, N_FEATURES, extract_many
from ifg.ml.registry import (
    CheckpointMetadata,
    load_metadata,
    load_registry,
    metadata_path_for,
    validate_compatibility,
)


@dataclass
class LoadedModel:
    slot: str
    run_id: str
    model: torch.nn.Module
    tokenizer: Any
    meta: CheckpointMetadata
    device: str


def _infer_legacy_metadata(ckpt_path: Path, cfg: dict[str, Any], results_dir: Path) -> CheckpointMetadata:
    stem = ckpt_path.stem.replace("_best", "")
    res_file = results_dir / f"{stem}_results.json"
    backbone = cfg["backbone_name"]
    # Legacy checkpoints in this repo were trained on deberta-v3-base, maxlen=128
    legacy_backbone = "microsoft/deberta-v3-base"
    if "baseline" in stem:
        return CheckpointMetadata(
            run_id=stem,
            slot="baseline",
            model_type="hf_seq_cls",
            mode="text",
            backbone_name=legacy_backbone,
            tokenizer_name=legacy_backbone,
            max_len=128,
            num_classes=2,
            calibrated=False,
            threshold=float(cfg["calibration"]["default_threshold"]),
            checkpoint_file=ckpt_path.name,
        )
    mode = "gated"
    drop = "none"
    if res_file.exists():
        with open(res_file, "r", encoding="utf-8") as fh:
            info = json.load(fh)
        mode = info.get("mode", mode)
        drop = info.get("drop", drop)
    return CheckpointMetadata(
        run_id=stem,
        slot=stem,
        model_type="scagf",
        mode=mode,
        drop=drop,
        backbone_name=legacy_backbone,
        tokenizer_name=legacy_backbone,
        max_len=128,
        num_classes=2,
        feature_names=list(FEATURE_NAMES),
        calibrated=False,
        threshold=float(cfg["calibration"]["default_threshold"]),
        checkpoint_file=ckpt_path.name,
    )


class ModelRuntime:
    """Process-local model manager supporting dynamic registry, batched inference, and readiness checks."""

    def __init__(self) -> None:
        self.models: dict[str, LoadedModel] = {}
        self.shadow_models: dict[str, LoadedModel] = {}
        self.error: str | None = None
        self.loaded: bool = False

    def is_ready(self) -> bool:
        return self.loaded and self.error is None and len(self.models) > 0

    def load_all(self, device: str | None = None) -> None:
        settings = get_settings()
        cfg = get_model_config()
        assert settings.models_dir is not None and settings.results_dir is not None
        dev = device or ("cuda" if torch.cuda.is_available() else "cpu")

        self.models.clear()
        self.shadow_models.clear()
        self.error = None
        self.loaded = False

        try:
            from transformers import AutoModelForSequenceClassification, AutoTokenizer

            reg = load_registry(settings.models_dir)
            if not reg.entries:
                raise FileNotFoundError(f"No registered checkpoints found in {settings.models_dir}")

            tok_cache: dict[str, Any] = {}
            for entry in reg.entries:
                if not entry.active and not entry.shadow:
                    continue
                ckpt_path = settings.models_dir / entry.checkpoint_path
                if not ckpt_path.exists():
                    continue
                if metadata_path_for(ckpt_path).exists():
                    meta = load_metadata(ckpt_path, verify_hash=True)
                else:
                    meta = _infer_legacy_metadata(ckpt_path, cfg, settings.results_dir)
                validate_compatibility(meta, FEATURE_NAMES)

                if meta.tokenizer_name not in tok_cache:
                    tok_cache[meta.tokenizer_name] = AutoTokenizer.from_pretrained(
                        meta.tokenizer_name, local_files_only=settings.hf_offline
                    )
                tok = tok_cache[meta.tokenizer_name]

                if meta.model_type == "hf_seq_cls":
                    m: torch.nn.Module = AutoModelForSequenceClassification.from_pretrained(
                        meta.backbone_name, num_labels=meta.num_classes, local_files_only=settings.hf_offline
                    ).float()
                else:
                    m = SCAGF.from_pretrained_backbone(
                        meta.backbone_name,
                        n_features=N_FEATURES,
                        mode=meta.mode,
                        proj_dim=meta.proj_dim,
                        num_classes=meta.num_classes,
                        idx_irony=IDX_IRONY,
                        idx_trap=IDX_TRAP,
                        local_files_only=settings.hf_offline,
                    )
                m.load_state_dict(load_checkpoint_weights(ckpt_path, map_location=dev))
                m.to(dev).eval()
                lm = LoadedModel(slot=entry.slot, run_id=meta.run_id, model=m, tokenizer=tok, meta=meta, device=dev)
                if entry.shadow:
                    self.shadow_models[entry.slot] = lm
                elif entry.active:
                    self.models[entry.slot] = lm

            if not self.models:
                raise FileNotFoundError(f"No loadable checkpoint files found in {settings.models_dir}")
            self.loaded = True
        except Exception as exc:
            self.error = f"{type(exc).__name__}: {exc}"
            raise

    @torch.no_grad()
    def predict_batch(self, texts: list[str], *, batch_size: int | None = None) -> dict[str, list[dict[str, Any]]]:
        if not self.is_ready():
            raise RuntimeError(self.error or "No models loaded")
        settings = get_settings()
        bs = batch_size or settings.batch_size
        cleaned = preprocess_texts(texts)
        sig_all = extract_many(cleaned)
        thr_override = settings.threshold_override

        results: dict[str, list[dict[str, Any]]] = {slot: [] for slot in self.models}
        for slot, lm in self.models.items():
            sig_m = sig_all.copy()
            if lm.meta.drop in ("irony", "both"):
                sig_m[:, IDX_IRONY] = 0.0
            if lm.meta.drop in ("trap", "both"):
                sig_m[:, IDX_TRAP] = 0.0

            thr = float(thr_override if thr_override is not None else lm.meta.threshold)
            for i in range(0, len(cleaned), bs):
                chunk = cleaned[i : i + bs]
                enc = lm.tokenizer(
                    chunk,
                    truncation=True,
                    max_length=lm.meta.max_len,
                    padding=True,
                    return_tensors="pt",
                )
                enc_dev = {k: v.to(lm.device) for k, v in enc.items()}
                if lm.meta.model_type == "hf_seq_cls":
                    logits = lm.model(**enc_dev).logits.cpu().numpy()
                    text_logits = logits
                    sig_logits = None
                    gates = np.full(len(chunk), np.nan)
                else:
                    sig_t = torch.tensor(sig_m[i : i + bs], dtype=torch.float32, device=lm.device)
                    dec = lm.model.forward_decomposed(enc_dev["input_ids"], enc_dev["attention_mask"], sig_t)
                    assert dec["fused"] is not None
                    logits = dec["fused"].cpu().numpy()
                    text_logits = dec["text"].cpu().numpy() if dec["text"] is not None else None
                    sig_logits = dec["signal"].cpu().numpy() if dec["signal"] is not None else None
                    gates = dec["gate"].cpu().numpy() if dec["gate"] is not None else np.full(len(chunk), np.nan)

                probs = apply_temperature(logits, lm.meta.temperature)
                t_probs = apply_temperature(text_logits, lm.meta.temperature) if text_logits is not None else None
                s_probs = apply_temperature(sig_logits, lm.meta.temperature) if sig_logits is not None else None
                smish_idx = 2 if lm.meta.num_classes == 3 else 1
                for row_idx in range(len(chunk)):
                    p_smish = float(probs[row_idx, smish_idx])
                    g_val = None if np.isnan(gates[row_idx]) else round(float(gates[row_idx]), 4)
                    text_score = None if t_probs is None else round(float(t_probs[row_idx, smish_idx]), 6)
                    sig_score = None if s_probs is None else round(float(s_probs[row_idx, smish_idx]), 6)
                    dominant = "balanced"
                    if g_val is not None:
                        dominant = "text" if g_val >= 0.58 else ("signals" if g_val <= 0.42 else "balanced")
                    stream_conflict = bool(
                        text_score is not None and sig_score is not None and abs(text_score - sig_score) >= 0.35
                    )
                    class_probs = {cname: round(float(probs[row_idx, ci]), 6) for ci, cname in enumerate(lm.meta.class_names)}
                    results[slot].append(
                        {
                            "run_id": lm.run_id,
                            "score": round(p_smish, 6),
                            "calibrated": lm.meta.calibrated,
                            "threshold": round(thr, 4),
                            "smishing": bool(p_smish >= thr),
                            "gate": g_val,
                            "stream_breakdown": {
                                "text_score": text_score,
                                "signal_score": sig_score,
                                "fused_score": round(p_smish, 6),
                                "gate": g_val,
                                "dominant_stream": dominant,
                                "stream_conflict": stream_conflict,
                            },
                            "class_probs": class_probs,
                        }
                    )
        return results

    def predict_one(self, text: str) -> dict[str, dict[str, Any]]:
        cleaned = preprocess_text(text)
        batch_out = self.predict_batch([cleaned], batch_size=1)
        return {slot: rows[0] for slot, rows in batch_out.items()}


def compare_registered_runs(tags: list[str] | None = None) -> dict[str, Any]:
    """Evaluate all loaded models across labeled v2/dev/heldout splits and unlabeled external data."""
    settings = get_settings()
    cfg = get_model_config()
    assert settings.data_dir is not None and settings.results_dir is not None

    rt = ModelRuntime()
    rt.load_all()

    split_dir = settings.data_dir / "v2" if (settings.data_dir / "v2").exists() else settings.data_dir
    datasets: dict[str, tuple[list[dict[str, str]], bool]] = {}
    for name, path in (
        ("test", split_dir / "test.csv"),
        ("D_edge", settings.data_dir / "D_edge_starter.csv"),
        ("heldout", settings.data_dir / "heldout_families.csv"),
        ("sarcastic_hard", settings.data_dir / "sarcastic_hard.csv"),
    ):
        if path.exists():
            with open(path, "r", encoding="utf-8", errors="replace", newline="") as fh:
                datasets[name] = (list(csv.DictReader(fh)), True)

    ext_path = settings.data_dir / "analysisdataset.csv"
    if ext_path.exists():
        with open(ext_path, "r", encoding="utf-8", errors="replace", newline="") as fh:
            ext_rows = prepare_unlabeled_external_rows(list(csv.DictReader(fh)))
        datasets["external_unlabeled"] = (ext_rows, False)

    target_slots = tags or list(rt.models.keys())
    summary: dict[str, Any] = {"runs": {}, "pairwise_mcnemar": {}}
    cached_probs: dict[str, dict[str, np.ndarray]] = {}

    for dname, (rows, is_labeled) in datasets.items():
        texts = [r["TEXT"] if is_labeled else r["text"] for r in rows]
        preds = rt.predict_batch(texts)
        cached_probs[dname] = {}
        for slot in target_slots:
            if slot not in preds:
                continue
            probs = np.array([x["score"] for x in preds[slot]])
            thr = preds[slot][0]["threshold"]
            cached_probs[dname][slot] = probs
            summary["runs"].setdefault(slot, {})
            if not is_labeled:
                summary["runs"][slot][dname] = summarize_unlabeled_predictions(probs, threshold=thr)
            else:
                y_bin = np.array([int(r["IS_SMISHING"]) for r in rows])
                labels_str = [r.get("LABEL", "") for r in rows]
                summary["runs"][slot][dname] = compute_binary_metrics(y_bin, probs, threshold=thr, labels_str=labels_str)

        if is_labeled and len(cached_probs[dname]) >= 2:
            y_bin = np.array([int(r["IS_SMISHING"]) for r in rows])
            slot_list = list(cached_probs[dname].keys())
            summary["pairwise_mcnemar"][dname] = {}
            for i in range(len(slot_list)):
                for j in range(i + 1, len(slot_list)):
                    sa, sb = slot_list[i], slot_list[j]
                    ta = rt.models[sa].meta.threshold
                    tb = rt.models[sb].meta.threshold
                    summary["pairwise_mcnemar"][dname][f"{sa}_vs_{sb}"] = mcnemar_exact(
                        y_bin, cached_probs[dname][sa], cached_probs[dname][sb], thr_a=ta, thr_b=tb
                    )

    settings.results_dir.mkdir(parents=True, exist_ok=True)
    with open(settings.results_dir / "compare.json", "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)
    return summary


def run_external_eval() -> dict[str, Any]:
    """Run unlabeled external prediction rate summary across all active loaded models."""
    settings = get_settings()
    assert settings.data_dir is not None and settings.results_dir is not None
    ext_path = settings.data_dir / "analysisdataset.csv"
    if not ext_path.exists():
        raise FileNotFoundError(f"Missing external dataset: {ext_path}")

    with open(ext_path, "r", encoding="utf-8", errors="replace", newline="") as fh:
        rows = prepare_unlabeled_external_rows(list(csv.DictReader(fh)))
    if not rows:
        raise ValueError("No usable messages in external dataset")

    rt = ModelRuntime()
    rt.load_all()
    preds = rt.predict_batch([r["text"] for r in rows])

    out: dict[str, Any] = {"n": len(rows), "models": {}, "by_category": {}}
    for slot, slot_preds in preds.items():
        probs = np.array([x["score"] for x in slot_preds])
        thr = slot_preds[0]["threshold"]
        out["models"][slot] = summarize_unlabeled_predictions(probs, threshold=thr)

        if "Message Categories" in rows[0]:
            by_cat: dict[str, list[float]] = {}
            for r, p in zip(rows, probs):
                cat = r.get("Message Categories") or "Unknown"
                by_cat.setdefault(cat, []).append(float(p))
            out["by_category"][slot] = {
                cat: summarize_unlabeled_predictions(vals, threshold=thr) for cat, vals in sorted(by_cat.items())
            }

    settings.results_dir.mkdir(parents=True, exist_ok=True)
    with open(settings.results_dir / "external_summary.json", "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=2)
    return out


def run_robustness(seed: int = 42, n_non_smish: int = 100) -> dict[str, Any]:
    """Evaluate wording-perturbation robustness, strictly separating ham vs spam false alarms."""
    import random

    settings = get_settings()
    assert settings.data_dir is not None and settings.results_dir is not None
    split_dir = settings.data_dir / "v2" if (settings.data_dir / "v2").exists() else settings.data_dir
    with open(split_dir / "test.csv", "r", encoding="utf-8", errors="replace", newline="") as fh:
        test_rows = list(csv.DictReader(fh))

    edits = {
        "prefix 'Hey you!'": lambda t: f"Hey you! {t}",
        "prefix 'Dear customer,'": lambda t: f"Dear customer, {t}",
        "suffix 'have a nice day'": lambda t: f"{t} (thanks, have a nice day)",
        "suffix 'lol'": lambda t: f"{t} lol",
        "suffix smiley": lambda t: f"{t} :)",
        "suffix 'official message'": lambda t: f"{t} This is an official message.",
        "lowercase": lambda t: t.lower(),
    }

    rng = random.Random(seed)
    smish = [r["TEXT"] for r in test_rows if r["IS_SMISHING"] == "1"]
    ham_pool = [r["TEXT"] for r in test_rows if r.get("LABEL", "").lower() == "ham"]
    spam_pool = [r["TEXT"] for r in test_rows if r.get("LABEL", "").lower() == "spam"]
    ham_sample = rng.sample(ham_pool, min(n_non_smish, len(ham_pool)))

    rt = ModelRuntime()
    rt.load_all()
    groups = [("smishing", smish, False, "evasion"), ("ham", ham_sample, True, "ham_false_alarm"), ("spam", spam_pool, True, "spam_false_alarm")]

    summary: dict[str, Any] = {}
    flips: list[dict[str, str]] = []
    for gname, texts, bad_when, metric_key in groups:
        if not texts:
            continue
        orig = rt.predict_batch(texts)
        for ename, fn in edits.items():
            edited_texts = [fn(t) for t in texts]
            new = rt.predict_batch(edited_texts)
            summary.setdefault(ename, {})
            for slot in rt.models:
                summary[ename].setdefault(slot, {})
                o_flag = np.array([x["smishing"] for x in orig[slot]])
                n_flag = np.array([x["smishing"] for x in new[slot]])
                start = o_flag == (not bad_when)
                hit = start & (n_flag == bad_when)
                k, n = int(hit.sum()), int(start.sum())
                summary[ename][slot][metric_key] = f"{k}/{n}"
                summary[ename][slot][f"{metric_key}_counts"] = {"k": k, "n": n}
                for idx in np.where(hit)[0]:
                    flips.append(
                        {"model": slot, "group": gname, "edit": ename, "original": texts[idx], "edited": edited_texts[idx]}
                    )

    settings.results_dir.mkdir(parents=True, exist_ok=True)
    with open(settings.results_dir / "robustness.json", "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)
    with open(settings.results_dir / "robustness_flips.csv", "w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=["model", "group", "edit", "original", "edited"])
        writer.writeheader()
        writer.writerows(flips)
    return summary


def main_compare() -> None:
    ap = argparse.ArgumentParser(description="Compare registered runs.")
    ap.add_argument("tags", nargs="*")
    args = ap.parse_args()
    print(json.dumps(compare_registered_runs(args.tags or None), indent=2))


def main_external() -> None:
    print(json.dumps(run_external_eval(), indent=2))


def main_robustness() -> None:
    print(json.dumps(run_robustness(), indent=2))
