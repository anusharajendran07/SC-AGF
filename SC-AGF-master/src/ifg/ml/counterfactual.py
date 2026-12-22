"""Validated minimal counterfactual generator (only reports edits verified to flip the model)."""
from __future__ import annotations

import re
from typing import Any, Callable

from ifg.config import get_settings
from ifg.data.text_processing import preprocess_text
from ifg.ml.features import spans_for

PredictBatchFn = Callable[[list[str]], dict[str, list[dict[str, Any]]]]


def _generate_single_edit_candidates(text: str) -> list[tuple[str, str]]:
    """Produce human-readable minimal candidate edits from detected spans and salient words."""
    candidates: list[tuple[str, str]] = []
    seen: set[str] = {text}

    def _add(label: str, edited: str) -> None:
        cleaned = re.sub(r"\s{2,}", " ", edited).strip(" ,;:-")
        if cleaned and cleaned not in seen:
            try:
                cleaned = preprocess_text(cleaned)
            except ValueError:
                return
            if cleaned not in seen:
                seen.add(cleaned)
                candidates.append((label, cleaned))

    for sp in spans_for(text):
        snippet = text[sp["start"] : sp["end"]]
        removed = text[: sp["start"]] + text[sp["end"] :]
        _add(f"remove {sp['category']}: {snippet!r}", removed)
        if sp["category"] == "link":
            _add("replace link with neutral placeholder", text[: sp["start"]] + "[official portal]" + text[sp["end"] :])
        elif sp["category"] == "asks for a secret":
            _add("neutralize credential request", text[: sp["start"]] + "verify in the official app" + text[sp["end"] :])

    # Also test individual high-salience tokens (up to 12 words)
    words = text.split()
    if len(words) > 1:
        for i in range(min(len(words), 12)):
            edited = " ".join(words[:i] + words[i + 1 :])
            _add(f"remove word {words[i]!r}", edited)

    return candidates


def find_counterfactual(
    text: str,
    predict_batch: PredictBatchFn,
    *,
    target_slot: str | None = None,
    max_edits: int | None = None,
) -> dict[str, Any]:
    """Search for a minimal edit whose live model verdict differs from the original verdict."""
    settings = get_settings()
    budget = int(max_edits if max_edits is not None else settings.counterfactual_max_edits)
    orig_text = preprocess_text(text)

    orig_res = predict_batch([orig_text])
    if not orig_res:
        raise RuntimeError("No active model available for counterfactual search")
    slot = target_slot if (target_slot and target_slot in orig_res) else next(iter(orig_res.keys()))
    orig_pred = orig_res[slot][0]
    orig_verdict = bool(orig_pred["smishing"])

    current_text = orig_text
    applied_edits: list[str] = []

    for step in range(1, budget + 1):
        cands = _generate_single_edit_candidates(current_text)
        if not cands:
            break
        batch_out = predict_batch([c[1] for c in cands])[slot]

        # Check for an immediate verified verdict flip
        flips = [
            (label, cand_txt, pred)
            for (label, cand_txt), pred in zip(cands, batch_out)
            if bool(pred["smishing"]) != orig_verdict
        ]
        if flips:
            # Prefer the single edit that shifts the verdict most decisively into the opposite class
            flips.sort(
                key=lambda item: (
                    float(item[2]["score"]) if orig_verdict else -float(item[2]["score"]),
                    -len(item[1]),
                )
            )
            best_label, best_txt, best_pred = flips[0]
            applied_edits.append(best_label)
            return {
                "found": True,
                "slot": slot,
                "original_verdict": orig_verdict,
                "original_score": orig_pred["score"],
                "new_verdict": bool(best_pred["smishing"]),
                "new_score": best_pred["score"],
                "edits": applied_edits,
                "counterfactual_text": best_txt,
                "steps_used": step,
                "disclaimer": (
                    "Verified model sensitivity probe: this edited text flips the live model verdict, "
                    "not a guarantee of semantic equivalence."
                ),
            }

        # Greedy step toward opposite class if no single-edit flip yet
        if orig_verdict:
            best_idx = min(range(len(batch_out)), key=lambda i: float(batch_out[i]["score"]))
        else:
            best_idx = max(range(len(batch_out)), key=lambda i: float(batch_out[i]["score"]))
        applied_edits.append(cands[best_idx][0])
        current_text = cands[best_idx][1]

    return {
        "found": False,
        "slot": slot,
        "original_verdict": orig_verdict,
        "original_score": orig_pred["score"],
        "edits_attempted": applied_edits,
        "max_edits": budget,
        "disclaimer": "No minimal edit within the configured edit budget flipped the live model verdict.",
    }
