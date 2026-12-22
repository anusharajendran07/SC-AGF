"""Config-driven social-engineering playbook classifier and safe-action advisor."""
from __future__ import annotations

from functools import lru_cache
from typing import Any

from ifg.config import get_settings, load_yaml


@lru_cache(maxsize=1)
def get_playbooks_config() -> dict[str, Any]:
    settings = get_settings()
    assert settings.config_dir is not None
    return load_yaml(settings.config_dir / "playbooks.yaml")


def reset_playbooks_cache() -> None:
    get_playbooks_config.cache_clear()


def classify_playbooks(text: str, signals: dict[str, float]) -> dict[str, Any]:
    """Match extracted signal dict + text against declarative config/playbooks.yaml."""
    cfg = get_playbooks_config()
    low = text.lower()
    active_sigs = {k for k, v in signals.items() if float(v) > 0.0}

    matched: list[dict[str, Any]] = []
    for pb in cfg.get("playbooks", []):
        if pb["id"] == "general_clean":
            continue
        req_all = set(pb.get("all_signals") or [])
        req_any = set(pb.get("any_signals") or [])
        any_kw = [str(w).lower() for w in (pb.get("any_keywords") or [])]

        if req_all and not req_all.issubset(active_sigs):
            continue
        if req_any and not (req_any & active_sigs):
            continue
        kw_hits = [w for w in any_kw if w in low]
        if any_kw and not kw_hits:
            continue

        matched.append(
            {
                "id": pb["id"],
                "title": pb["title"],
                "severity": pb["severity"],
                "kind": pb["kind"],
                "priority": int(pb.get("priority", 0)),
                "summary": pb["summary"],
                "actions": list(pb.get("actions") or []),
                "matched_signals": sorted(req_all | (req_any & active_sigs)),
                "matched_keywords": kw_hits,
            }
        )

    matched.sort(key=lambda item: item["priority"], reverse=True)
    if not matched:
        fallback = next((p for p in cfg.get("playbooks", []) if p["id"] == "general_clean"), None)
        if fallback:
            matched.append(
                {
                    "id": fallback["id"],
                    "title": fallback["title"],
                    "severity": fallback["severity"],
                    "kind": fallback["kind"],
                    "priority": 0,
                    "summary": fallback["summary"],
                    "actions": list(fallback.get("actions") or []),
                    "matched_signals": [],
                    "matched_keywords": [],
                }
            )

    primary = matched[0]
    risk_matches = [m for m in matched if m["kind"] == "risk"]
    return {
        "primary": primary,
        "all_matched": matched,
        "has_risk_playbook": bool(risk_matches),
        "recommended_actions": primary["actions"],
    }
