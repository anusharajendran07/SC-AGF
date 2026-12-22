"""Canonical SC-AGF neural architecture shared across training, evaluation, and serving."""
from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn


class SCAGF(nn.Module):
    """Two-stream adaptive gated fusion classifier.

    Modes:
      - text: encoder + masked mean pooling + projection + classifier (no unused signal layers)
      - concat: text projection + signal projection concatenated
      - gated: element-wise sigmoid gate combining text & signal streams
      - residual_film: FiLM (scale + shift) modulation of text stream conditioned on signals
    """

    def __init__(
        self,
        encoder: nn.Module,
        n_features: int,
        mode: str = "gated",
        proj_dim: int = 256,
        dropout: float = 0.1,
        num_classes: int = 2,
        idx_irony: int = 0,
        idx_trap: int = 1,
    ) -> None:
        super().__init__()
        if mode not in {"text", "concat", "gated", "residual_film"}:
            raise ValueError(f"Unsupported mode: {mode}")
        self.mode = mode
        self.n_features = n_features
        self.proj_dim = proj_dim
        self.num_classes = num_classes
        self.idx_irony = idx_irony
        self.idx_trap = idx_trap

        self.enc = encoder
        h = int(self.enc.config.hidden_size)
        self.pt = nn.Sequential(nn.Linear(h, proj_dim), nn.GELU(), nn.Dropout(dropout))

        if mode != "text":
            self.ps = nn.Sequential(
                nn.Linear(n_features, proj_dim),
                nn.LayerNorm(proj_dim),
                nn.GELU(),
                nn.Dropout(dropout),
            )
            if mode == "gated":
                self.text_norm = nn.LayerNorm(proj_dim)
                self.gate = nn.Linear(2 * proj_dim + 2, proj_dim)
            elif mode == "residual_film":
                self.film = nn.Linear(proj_dim, 2 * proj_dim)

        cls_in = 2 * proj_dim if mode == "concat" else proj_dim
        self.cls = nn.Linear(cls_in, num_classes)

    @classmethod
    def from_pretrained_backbone(
        cls,
        backbone_name: str,
        n_features: int,
        mode: str = "gated",
        proj_dim: int = 256,
        dropout: float = 0.1,
        num_classes: int = 2,
        idx_irony: int = 0,
        idx_trap: int = 1,
        local_files_only: bool = False,
    ) -> "SCAGF":
        from transformers import AutoModel

        enc = AutoModel.from_pretrained(backbone_name, local_files_only=local_files_only).float()
        return cls(
            encoder=enc,
            n_features=n_features,
            mode=mode,
            proj_dim=proj_dim,
            dropout=dropout,
            num_classes=num_classes,
            idx_irony=idx_irony,
            idx_trap=idx_trap,
        )

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        sig: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        out = self.enc(input_ids=input_ids, attention_mask=attention_mask)
        x = out.last_hidden_state
        m = attention_mask.unsqueeze(-1).float()
        denom = m.sum(dim=1).clamp(min=1e-9)
        ht = self.pt((x * m).sum(dim=1) / denom)

        if self.mode == "text":
            return self.cls(ht), None

        if sig is None:
            raise ValueError(f"Signal tensor 'sig' is required for mode={self.mode!r}")

        zs = self.ps(sig.float())
        if self.mode == "concat":
            return self.cls(torch.cat([ht, zs], dim=-1)), None

        if self.mode == "residual_film":
            gamma, beta = self.film(zs).chunk(2, dim=-1)
            fused = ht * (1.0 + torch.tanh(gamma)) + beta
            gate_proxy = torch.sigmoid(gamma).mean(dim=1)
            return self.cls(fused), gate_proxy

        ht_n = self.text_norm(ht)
        cue_pair = sig[:, [self.idx_irony, self.idx_trap]].float()
        g = torch.sigmoid(self.gate(torch.cat([ht_n, zs, cue_pair], dim=-1)))
        fused = g * ht_n + (1.0 - g) * zs
        return self.cls(fused), g.mean(dim=1)

    def forward_decomposed(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        sig: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor | None]:
        """Return fused, text-only, and signal-only logits plus mean gate value (zero new weights)."""
        out = self.enc(input_ids=input_ids, attention_mask=attention_mask)
        x = out.last_hidden_state
        m = attention_mask.unsqueeze(-1).float()
        denom = m.sum(dim=1).clamp(min=1e-9)
        ht = self.pt((x * m).sum(dim=1) / denom)

        if self.mode == "text":
            lg = self.cls(ht)
            return {"fused": lg, "text": lg, "signal": None, "gate": None}

        if sig is None:
            raise ValueError(f"Signal tensor 'sig' is required for mode={self.mode!r}")

        zs = self.ps(sig.float())
        if self.mode == "concat":
            return {"fused": self.cls(torch.cat([ht, zs], dim=-1)), "text": None, "signal": None, "gate": None}

        if self.mode == "residual_film":
            gamma, beta = self.film(zs).chunk(2, dim=-1)
            fused = ht * (1.0 + torch.tanh(gamma)) + beta
            return {
                "fused": self.cls(fused),
                "text": self.cls(ht),
                "signal": self.cls(zs),
                "gate": torch.sigmoid(gamma).mean(dim=1),
            }

        ht_n = self.text_norm(ht)
        cue_pair = sig[:, [self.idx_irony, self.idx_trap]].float()
        g = torch.sigmoid(self.gate(torch.cat([ht_n, zs, cue_pair], dim=-1)))
        fused = g * ht_n + (1.0 - g) * zs
        return {
            "fused": self.cls(fused),
            "text": self.cls(ht_n),
            "signal": self.cls(zs),
            "gate": g.mean(dim=1),
        }


def compute_gate_balance_loss(gate_values: torch.Tensor | None, target_mean: float = 0.5) -> torch.Tensor:
    """Optional regularizer encouraging non-collapsed, input-sensitive gate behavior."""
    if gate_values is None:
        return torch.tensor(0.0)
    mean_pen = (gate_values.mean() - target_mean) ** 2
    var_bonus = gate_values.var(unbiased=False) if gate_values.numel() > 1 else torch.tensor(0.0, device=gate_values.device)
    return mean_pen - 0.1 * var_bonus


def compute_conflict_aware_gate_loss(
    gate_values: torch.Tensor | None,
    sig: torch.Tensor | None,
    idx_irony: int,
    idx_trap: int,
) -> torch.Tensor:
    """Guide gate toward signals on trap conflicts (g -> 0.25) and balanced/text on literal msgs (g -> 0.70)."""
    if gate_values is None or sig is None:
        return torch.tensor(0.0)
    s_trap = sig[:, idx_trap].float()
    s_irony = sig[:, idx_irony].float()
    # Trap scams need strong signal weight (0.25); ironic legit leans slightly signal-aware (0.35); plain literal trusts text (0.70)
    target = torch.full_like(gate_values, 0.70)
    target = torch.where(s_irony > 0.2, torch.full_like(target, 0.35), target)
    target = torch.where(s_trap > 0.5, torch.full_like(target, 0.25), target)
    return torch.mean((gate_values - target) ** 2)


def load_checkpoint_weights(path: Any, map_location: str = "cpu") -> dict[str, torch.Tensor]:
    """Load PyTorch state_dict safely with weights_only=True."""
    return torch.load(path, map_location=map_location, weights_only=True)
