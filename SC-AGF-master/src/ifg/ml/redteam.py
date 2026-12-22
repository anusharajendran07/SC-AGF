"""Built-in Red-Team adversarial evasion stress-tester (config-driven mutations)."""
from __future__ import annotations

import re
from functools import lru_cache
from typing import Any, Callable

from ifg.config import get_settings, load_yaml
from ifg.data.text_processing import preprocess_text
from ifg.ml.features import find_urls

PredictBatchFn = Callable[[list[str]], dict[str, list[dict[str, Any]]]]


@lru_cache(maxsize=1)
def get_adversarial_config() -> dict[str, Any]:
    settings = get_settings()
    assert settings.config_dir is not None
    return load_yaml(settings.config_dir / "adversarial.yaml")


def reset_adversarial_cache() -> None:
    get_adversarial_config.cache_clear()


def _obfuscate_zero_width(text: str, targets: list[str]) -> str:
    pat = re.compile(r"\b(" + "|".join(re.escape(t) for t in targets) + r")\b", re.IGNORECASE)
    return pat.sub(lambda m: m.group(0)[0] + "\u200b" + m.group(0)[1:] if len(m.group(0)) > 1 else m.group(0), text)


def _obfuscate_leetspeak(text: str, targets: list[str], leet_map: dict[str, str]) -> str:
    pat = re.compile(r"\b(" + "|".join(re.escape(t) for t in targets) + r")\b", re.IGNORECASE)
    return pat.sub(lambda m: "".join(leet_map.get(c.lower(), c) for c in m.group(0)), text)


def generate_mutations(text: str) -> list[dict[str, str]]:
    cfg = get_adversarial_config()
    targets = [str(t) for t in cfg.get("obfuscate_targets", [])]
    leet_map = {str(k).lower(): str(v) for k, v in cfg.get("leetspeak_map", {}).items()}
    urls = find_urls(text)

    out: list[dict[str, str]] = []
    for spec in cfg.get("mutations", []):
        mid = spec["id"]
        mutated = text
        if mid == "zero_width_obfuscation":
            mutated = _obfuscate_zero_width(text, targets)
        elif mid == "leetspeak_homoglyph":
            mutated = _obfuscate_leetspeak(text, targets, leet_map)
        elif mid == "url_shortener_swap":
            if not urls:
                continue
            repl = str(spec.get("replacement_url", "https://bit.ly/3x9k2a"))
            a, b, _, _ = urls[0]
            mutated = text[:a] + repl + text[b:]
        elif mid == "lowercase_spacing":
            mutated = text.lower() + str(spec.get("suffix", ""))
        else:
            pref = str(spec.get("prefix", ""))
            suf = str(spec.get("suffix", ""))
            mutated = f"{pref}{text}{suf}"

        mutated = mutated.strip()
        if not mutated or mutated == text:
            continue
        out.append(
            {
                "id": mid,
                "name": spec["name"],
                "kind": spec["kind"],
                "description": spec.get("description", ""),
                "mutated_text": mutated,
            }
        )
    return out


def run_redteam_stress_test(
    text: str,
    predict_batch: PredictBatchFn,
    *,
    target_slot: str | None = None,
) -> dict[str, Any]:
    """Run all configured evasion mutations through live batched inference and compute resilience."""
    cleaned = preprocess_text(text)
    mutations = generate_mutations(cleaned)
    all_texts = [cleaned] + [m["mutated_text"] for m in mutations]
    batched = predict_batch(all_texts)
    if not batched:
        raise RuntimeError("No active model available for red-team stress testing")

    slot = target_slot if (target_slot and target_slot in batched) else next(iter(batched.keys()))
    preds = batched[slot]
    orig = preds[0]
    orig_verdict = bool(orig["smishing"])
    orig_score = float(orig["score"])

    results: list[dict[str, Any]] = []
    bypasses = 0
    for mut, pred in zip(mutations, preds[1:]):
        m_verdict = bool(pred["smishing"])
        m_score = float(pred["score"])
        flipped = m_verdict != orig_verdict
        if flipped:
            bypasses += 1
        results.append(
            {
                **mut,
                "score": round(m_score, 4),
                "verdict": m_verdict,
                "delta": round(m_score - orig_score, 4),
                "flipped": flipped,
            }
        )

    total = len(results)
    resilience = round((total - bypasses) / total, 4) if total else 1.0
    return {
        "slot": slot,
        "run_id": orig.get("run_id"),
        "original_text": cleaned,
        "original_score": round(orig_score, 4),
        "original_verdict": orig_verdict,
        "total_attacks": total,
        "resisted": total - bypasses,
        "bypassed": bypasses,
        "resilience_rate": resilience,
        "attacks": results,
    }
