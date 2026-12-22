"""Config-driven deterministic training, calibration, and checkpoint registration."""
from __future__ import annotations

import argparse
import csv
import json
import os
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from ifg.config import get_model_config, get_settings
from ifg.data.text_processing import preprocess_texts
from ifg.data.validate import validate_all
from ifg.ml.architecture import (
    SCAGF,
    compute_conflict_aware_gate_loss,
    compute_gate_balance_loss,
    load_checkpoint_weights,
)
from ifg.ml.calibration import apply_temperature, compute_binary_metrics, fit_temperature, select_cost_threshold
from ifg.ml.features import FEATURE_NAMES, IDX_IRONY, IDX_TRAP, N_FEATURES, SCHEMA_VERSION, extract_many
from ifg.ml.registry import CheckpointMetadata, ModelRegistryEntry, load_registry, save_metadata, save_registry


def seed_everything(seed: int) -> None:
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def _read_csv_rows(path: Path) -> list[dict[str, str]]:
    with open(path, "r", encoding="utf-8", errors="replace", newline="") as fh:
        return list(csv.DictReader(fh))


def _signal_matrix(texts: list[str], drop: str) -> np.ndarray:
    s = extract_many(texts)
    if drop in ("irony", "both"):
        s[:, IDX_IRONY] = 0.0
    if drop in ("trap", "both"):
        s[:, IDX_TRAP] = 0.0
    return s


def _make_loader(
    rows: list[dict[str, str]],
    tok: Any,
    max_len: int,
    batch_size: int,
    mode: str,
    drop: str,
    num_classes: int,
    shuffle: bool,
) -> DataLoader:
    texts = preprocess_texts([r["TEXT"] for r in rows])
    enc = tok(texts, truncation=True, max_length=max_len)
    sig = _signal_matrix(texts, drop) if mode != "text" else None
    if num_classes == 3 and "CLASS_ID" in rows[0]:
        labels = [int(r["CLASS_ID"]) for r in rows]
    else:
        labels = [int(r["IS_SMISHING"]) for r in rows]

    def collate(idx: list[int]) -> dict[str, torch.Tensor]:
        batch = tok.pad(
            [{"input_ids": enc["input_ids"][i], "attention_mask": enc["attention_mask"][i]} for i in idx],
            return_tensors="pt",
        )
        if sig is not None:
            batch["sig"] = torch.tensor(sig[idx], dtype=torch.float32)
        batch["labels"] = torch.tensor([labels[i] for i in idx], dtype=torch.long)
        return batch

    return DataLoader(list(range(len(rows))), batch_size=batch_size, shuffle=shuffle, collate_fn=collate)


@torch.no_grad()
def predict_logits(
    model: SCAGF,
    loader: DataLoader,
    device: str,
) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    logits_list: list[np.ndarray] = []
    gates_list: list[np.ndarray] = []
    for batch in loader:
        ids = batch["input_ids"].to(device)
        mask = batch["attention_mask"].to(device)
        sig = batch["sig"].to(device) if "sig" in batch else None
        logits, g = model(ids, mask, sig)
        logits_list.append(logits.cpu().numpy())
        if g is not None:
            gates_list.append(g.cpu().numpy())
        else:
            gates_list.append(np.full(len(logits), np.nan))
    return np.concatenate(logits_list, axis=0), np.concatenate(gates_list, axis=0)


def _smishing_probs(probs: np.ndarray, num_classes: int) -> np.ndarray:
    return probs[:, 2] if num_classes == 3 else probs[:, 1]


def train_run(
    *,
    mode: str | None = None,
    drop: str = "none",
    tag: str | None = None,
    seed: int | None = None,
    epochs: int | None = None,
    extra: bool = False,
    data_version: str = "v2",
    backbone: str | None = None,
    num_classes: int | None = None,
    slot: str = "challenger",
) -> dict[str, Any]:
    from transformers import AutoTokenizer, get_linear_schedule_with_warmup

    settings = get_settings()
    cfg = get_model_config()
    tcfg = cfg["training"]
    ccfg = cfg["calibration"]
    assert settings.data_dir is not None and settings.models_dir is not None and settings.results_dir is not None

    mode = mode or cfg["default_mode"]
    seed = int(seed if seed is not None else tcfg["seeds"][0])
    epochs = int(epochs if epochs is not None else tcfg["epochs"])
    backbone = backbone or cfg["backbone_name"]
    num_classes = int(num_classes if num_classes is not None else cfg["default_num_classes"])
    max_len = int(cfg["max_len"])
    proj_dim = int(cfg["proj_dim"])
    dropout = float(cfg["dropout"])
    bs = int(tcfg["batch_size"])
    ebs = int(tcfg["eval_batch_size"])
    lr = float(tcfg["lr"])
    wd = float(tcfg["weight_decay"])
    gate_reg_w = float(tcfg.get("gate_balance_loss_weight", 0.0))
    aux_sig_w = float(tcfg.get("aux_signal_loss_weight", 0.0))
    conflict_w = float(tcfg.get("gate_conflict_loss_weight", 0.0))

    tag = tag or f"{mode}{'_extra' if extra else ''}_s{seed}"
    seed_everything(seed)

    # Mandatory pre-training validation gate
    errs = validate_all(settings.data_dir, check_v2=(data_version == "v2"))
    if errs:
        raise RuntimeError("Dataset validation failed:\n" + "\n".join(errs))

    split_dir = settings.data_dir / "v2" if (data_version == "v2" and (settings.data_dir / "v2").exists()) else settings.data_dir
    train_rows = _read_csv_rows(split_dir / "train.csv")
    val_rows = _read_csv_rows(split_dir / "val.csv")
    test_rows = _read_csv_rows(split_dir / "test.csv")
    dedge_path = settings.data_dir / "D_edge_starter.csv"
    dedge_rows = _read_csv_rows(dedge_path) if dedge_path.exists() else []

    if extra:
        extra_path = settings.data_dir / "train_extra.csv"
        if not extra_path.exists():
            raise FileNotFoundError(f"--extra requested but {extra_path} does not exist")
        train_rows.extend(_read_csv_rows(extra_path))

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(backbone, local_files_only=settings.hf_offline)
    model = SCAGF.from_pretrained_backbone(
        backbone,
        n_features=N_FEATURES,
        mode=mode,
        proj_dim=proj_dim,
        dropout=dropout,
        num_classes=num_classes,
        idx_irony=IDX_IRONY,
        idx_trap=IDX_TRAP,
        local_files_only=settings.hf_offline,
    ).to(device)

    train_loader = _make_loader(train_rows, tok, max_len, bs, mode, drop, num_classes, shuffle=True)
    val_loader = _make_loader(val_rows, tok, max_len, ebs, mode, drop, num_classes, shuffle=False)
    test_loader = _make_loader(test_rows, tok, max_len, ebs, mode, drop, num_classes, shuffle=False)
    dedge_loader = _make_loader(dedge_rows, tok, max_len, ebs, mode, drop, num_classes, shuffle=False) if dedge_rows else None

    y_train_cls = np.array([int(r["CLASS_ID"]) if num_classes == 3 and "CLASS_ID" in r else int(r["IS_SMISHING"]) for r in train_rows])
    counts = np.bincount(y_train_cls, minlength=num_classes).astype(float)
    counts = np.maximum(counts, 1.0)
    raw_weights = (counts.max() / counts) ** float(tcfg["class_weight_power"])
    loss_fn = nn.CrossEntropyLoss(weight=torch.tensor(raw_weights, dtype=torch.float32, device=device))

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    total_steps = max(epochs * len(train_loader), 1)
    sched = get_linear_schedule_with_warmup(opt, int(float(tcfg["warmup_ratio"]) * total_steps), total_steps)

    settings.models_dir.mkdir(parents=True, exist_ok=True)
    settings.results_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = settings.models_dir / f"{tag}_best.pt"

    best_score = -1.0
    saved_any = False
    y_val_bin = np.array([int(r["IS_SMISHING"]) for r in val_rows])
    val_labels_str = [r["LABEL"] for r in val_rows]
    history: list[dict[str, Any]] = []
    t0 = time.time()

    for ep in range(1, epochs + 1):
        model.train()
        ep_loss = 0.0
        for step_idx, batch in enumerate(train_loader, start=1):
            ids = batch["input_ids"].to(device)
            mask = batch["attention_mask"].to(device)
            sig = batch["sig"].to(device) if "sig" in batch else None
            y = batch["labels"].to(device)
            if mode in ("gated", "residual_film") and (aux_sig_w > 0 or conflict_w > 0):
                dec = model.forward_decomposed(ids, mask, sig)
                logits = dec["fused"]
                g = dec["gate"]
                assert logits is not None
                loss = loss_fn(logits, y)
                if aux_sig_w > 0 and dec["signal"] is not None:
                    loss = loss + aux_sig_w * loss_fn(dec["signal"], y)
                if conflict_w > 0 and g is not None:
                    loss = loss + conflict_w * compute_conflict_aware_gate_loss(g, sig, IDX_IRONY, IDX_TRAP)
            else:
                logits, g = model(ids, mask, sig)
                loss = loss_fn(logits, y)
            if g is not None and gate_reg_w > 0:
                loss = loss + gate_reg_w * compute_gate_balance_loss(g)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), float(tcfg["grad_clip"]))
            opt.step()
            sched.step()
            opt.zero_grad()
            ep_loss += float(loss.item())
            if step_idx % 40 == 0 or step_idx == len(train_loader):
                print(
                    f"[train {tag}] epoch {ep}/{epochs} step {step_idx}/{len(train_loader)} "
                    f"loss={loss.item():.4f} elapsed={time.time() - t0:.1f}s",
                    flush=True,
                )

        v_logits, v_gates = predict_logits(model, val_loader, device)
        v_probs = _smishing_probs(apply_temperature(v_logits, 1.0), num_classes)
        vm = compute_binary_metrics(y_val_bin, v_probs, threshold=0.5, labels_str=val_labels_str)
        gate_stats = None
        if not np.isnan(v_gates).all():
            gate_stats = {
                "min": round(float(np.nanmin(v_gates)), 4),
                "mean": round(float(np.nanmean(v_gates)), 4),
                "max": round(float(np.nanmax(v_gates)), 4),
                "std": round(float(np.nanstd(v_gates)), 4),
            }
        history.append({"epoch": ep, "train_loss": round(ep_loss / max(len(train_loader), 1), 4), "val": vm, "gate": gate_stats})
        ap_val = vm.get("pr_auc")
        if ap_val is not None and np.isfinite(ap_val) and ap_val > best_score:
            best_score = float(ap_val)
            torch.save(model.state_dict(), ckpt_path)
            saved_any = True

    if not saved_any:
        raise RuntimeError("No finite validation PR-AUC observed; checkpoint was not saved.")

    model.load_state_dict(load_checkpoint_weights(ckpt_path, map_location=device))

    # Calibrate temperature & select cost threshold strictly on validation split
    v_logits, _ = predict_logits(model, val_loader, device)
    y_val_cls = np.array([int(r["CLASS_ID"]) if num_classes == 3 and "CLASS_ID" in r else int(r["IS_SMISHING"]) for r in val_rows])
    temp = fit_temperature(v_logits, y_val_cls)
    v_cal_probs = _smishing_probs(apply_temperature(v_logits, temp), num_classes)
    thr_info = select_cost_threshold(
        y_val_bin,
        v_cal_probs,
        cost_fp=settings.cost_fp,
        cost_fn=settings.cost_fn,
        steps=int(ccfg["threshold_grid_steps"]),
    )
    opt_thr = float(thr_info["threshold"])

    t_logits, t_gates = predict_logits(model, test_loader, device)
    t_probs_cal = _smishing_probs(apply_temperature(t_logits, temp), num_classes)
    y_test_bin = np.array([int(r["IS_SMISHING"]) for r in test_rows])
    test_metrics = compute_binary_metrics(y_test_bin, t_probs_cal, threshold=opt_thr, labels_str=[r["LABEL"] for r in test_rows])

    dedge_metrics: dict[str, Any] = {}
    dedge_by_type: dict[str, Any] = {}
    if dedge_loader is not None and dedge_rows:
        e_logits, e_gates = predict_logits(model, dedge_loader, device)
        e_probs_cal = _smishing_probs(apply_temperature(e_logits, temp), num_classes)
        y_e_bin = np.array([int(r["IS_SMISHING"]) for r in dedge_rows])
        dedge_metrics = compute_binary_metrics(y_e_bin, e_probs_cal, threshold=opt_thr, labels_str=[r["LABEL"] for r in dedge_rows])

        by_type: dict[str, list[tuple[int, float, float]]] = {}
        for r, p, g in zip(dedge_rows, e_probs_cal, e_gates):
            by_type.setdefault(r["EDGE_TYPE"], []).append((int(r["IS_SMISHING"]), float(p), float(g)))
        for kind, vals in sorted(by_type.items()):
            k = sum(1 for _, p, _ in vals if p >= opt_thr)
            n = len(vals)
            gs = [g for _, _, g in vals if not np.isnan(g)]
            dedge_by_type[kind] = {
                "k": k,
                "n": n,
                "metric": "false_positive_rate" if vals[0][0] == 0 else "recall",
                "value": round(k / n, 4),
                "mean_gate": round(float(np.mean(gs)), 4) if gs else None,
            }

    res = {
        "tag": tag,
        "mode": mode,
        "drop": drop,
        "seed": seed,
        "extra": extra,
        "data_version": data_version,
        "backbone": backbone,
        "num_classes": num_classes,
        "calibrated": True,
        "calibration_method": ccfg["method"],
        "temperature": temp,
        "threshold": opt_thr,
        "threshold_cost": thr_info,
        "elapsed_sec": round(time.time() - t0, 2),
        "history": history,
        "test": test_metrics,
        "d_edge_overall": dedge_metrics,
        "d_edge_by_type": dedge_by_type,
    }

    with open(settings.results_dir / f"{tag}_results.json", "w", encoding="utf-8") as fh:
        json.dump(res, fh, indent=2)

    class_names = ["ham", "spam", "smishing"] if num_classes == 3 else ["non_smishing", "smishing"]
    meta = CheckpointMetadata(
        run_id=tag,
        slot=slot,
        model_type="scagf",
        mode=mode,
        drop=drop,
        backbone_name=backbone,
        tokenizer_name=backbone,
        max_len=max_len,
        proj_dim=proj_dim,
        num_classes=num_classes,
        class_names=class_names,
        feature_schema_version=SCHEMA_VERSION,
        feature_names=list(FEATURE_NAMES),
        seed=seed,
        data_version=data_version,
        calibrated=True,
        calibration_method=str(ccfg["method"]),
        temperature=temp,
        threshold=opt_thr,
        metrics={"test": test_metrics, "d_edge_overall": dedge_metrics},
        checkpoint_file=ckpt_path.name,
    )
    save_metadata(ckpt_path, meta)

    reg = load_registry(settings.models_dir)
    reg.entries = [e for e in reg.entries if e.run_id != tag]
    reg.entries.append(ModelRegistryEntry(slot=slot, run_id=tag, checkpoint_path=ckpt_path.name, active=True, shadow=False))
    save_registry(settings.models_dir, reg)
    return res


def main() -> None:
    ap = argparse.ArgumentParser(description="Train and calibrate a config-driven SC-AGF model.")
    ap.add_argument("--mode", choices=["text", "concat", "gated", "residual_film"], default=None)
    ap.add_argument("--drop", choices=["none", "irony", "trap", "both"], default="none")
    ap.add_argument("--tag", default=None)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--extra", action="store_true")
    ap.add_argument("--data-version", choices=["v2", "v1"], default="v2")
    ap.add_argument("--backbone", default=None)
    ap.add_argument("--num-classes", type=int, choices=[2, 3], default=None)
    ap.add_argument("--slot", default="challenger")
    args = ap.parse_args()
    res = train_run(
        mode=args.mode,
        drop=args.drop,
        tag=args.tag,
        seed=args.seed,
        epochs=args.epochs,
        extra=args.extra,
        data_version=args.data_version,
        backbone=args.backbone,
        num_classes=args.num_classes,
        slot=args.slot,
    )
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
