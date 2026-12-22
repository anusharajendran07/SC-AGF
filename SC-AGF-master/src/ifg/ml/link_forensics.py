"""Zero-click URL, homoglyph, brand-impersonation, and SSRF-safe RDAP/redirect forensics."""
from __future__ import annotations

import ipaddress
import json
import re
import socket
import time
import urllib.request
from datetime import datetime, timezone
from difflib import SequenceMatcher
from functools import lru_cache
from typing import Any
from urllib.parse import urlparse

from ifg.config import get_settings, load_yaml
from ifg.ml.features import find_urls

_LIVE_CACHE: dict[str, tuple[float, dict[str, Any]]] = {}


@lru_cache(maxsize=1)
def get_brands_config() -> dict[str, Any]:
    settings = get_settings()
    assert settings.config_dir is not None
    return load_yaml(settings.config_dir / "brands.yaml")


def reset_brands_cache() -> None:
    get_brands_config.cache_clear()
    _LIVE_CACHE.clear()


def _fold_confusables(text: str, conf_map: dict[str, str]) -> str:
    # Handle punycode decoding safely first
    out = text.lower()
    if "xn--" in out:
        try:
            out = out.encode("ascii").decode("idna").lower()
        except Exception:
            pass
    out = out.replace("rn", "m")
    return "".join(conf_map.get(ch, ch) for ch in out)


def _registered_domain(host: str, suffix: str) -> str:
    h = host.lower().strip(".")
    s = suffix.lower().strip(".")
    if s and h.endswith("." + s):
        base = h[: -(len(s) + 1)]
        label = base.rsplit(".", 1)[-1]
        return f"{label}.{s}"
    parts = h.split(".")
    return ".".join(parts[-2:]) if len(parts) >= 2 else h


def _is_official(reg_domain: str, host: str, official_domains: list[str]) -> bool:
    for od in official_domains:
        od_l = od.lower()
        if reg_domain == od_l or host == od_l or host.endswith("." + od_l):
            return True
    return False


def _is_public_routable_host(host: str) -> bool:
    """SSRF guard: reject reserved TLDs, localhost, private, loopback, and link-local IPs."""
    low = host.lower().strip(".")
    if not low or low == "localhost" or low.endswith((".test", ".example", ".localhost", ".invalid", ".local")):
        return False
    try:
        ip = ipaddress.ip_address(low)
        return not (ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_reserved or ip.is_multicast)
    except ValueError:
        pass
    try:
        infos = socket.getaddrinfo(low, None)
        for info in infos:
            addr = info[4][0]
            ip = ipaddress.ip_address(addr)
            if ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_reserved or ip.is_multicast:
                return False
        return bool(infos)
    except Exception:
        return False


def _probe_live_url(url: str, reg_domain: str, cfg: dict[str, Any], timeout_sec: float) -> dict[str, Any]:
    """Optional SSRF-safe HEAD redirect unwrap + RDAP domain-age lookup."""
    scoring = cfg.get("scoring", {})
    ttl = float(scoring.get("cache_ttl_seconds", 3600))
    now = time.monotonic()
    if reg_domain in _LIVE_CACHE and now - _LIVE_CACHE[reg_domain][0] < ttl:
        return _LIVE_CACHE[reg_domain][1]

    result: dict[str, Any] = {"redirect_hops": [], "final_host": None, "domain_age_days": None, "rdap_error": None}
    parsed = urlparse(url if "://" in url else f"https://{url}")
    host = parsed.hostname or ""
    if not _is_public_routable_host(host):
        result["rdap_error"] = "skipped_non_public_host"
        return result

    # 1. HEAD redirect unshortening (no body read, no JS execution)
    max_hops = int(scoring.get("max_redirect_hops", 3))
    cur_url = parsed.geturl()
    for _ in range(max_hops):
        chost = urlparse(cur_url).hostname or ""
        if not _is_public_routable_host(chost):
            break
        try:
            class _NoRedirect(urllib.request.HTTPRedirectHandler):
                def redirect_request(self, req, fp, code, msg, headers, newurl):
                    return None

            opener = urllib.request.build_opener(_NoRedirect())
            req = urllib.request.Request(cur_url, method="HEAD", headers={"User-Agent": "IntelliFusionGuard-LinkProbe/2.0"})
            try:
                with opener.open(req, timeout=timeout_sec) as resp:
                    result["final_host"] = urlparse(resp.geturl()).hostname
                    break
            except urllib.error.HTTPError as he:
                loc = he.headers.get("Location")
                if he.code in (301, 302, 303, 307, 308) and loc:
                    result["redirect_hops"].append(loc)
                    cur_url = loc
                    result["final_host"] = urlparse(loc).hostname
                else:
                    break
        except Exception:
            break

    # 2. Public RDAP registration age check
    rdap_base = str(scoring.get("rdap_base_url", "https://rdap.org/domain")).rstrip("/")
    try:
        req = urllib.request.Request(
            f"{rdap_base}/{reg_domain}",
            headers={"Accept": "application/rdap+json", "User-Agent": "IntelliFusionGuard-LinkProbe/2.0"},
        )
        with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
            payload = json.loads(resp.read(65536).decode("utf-8", errors="replace"))
        for ev in payload.get("events", []):
            if ev.get("eventAction") == "registration" and ev.get("eventDate"):
                dt = datetime.fromisoformat(ev["eventDate"].replace("Z", "+00:00"))
                age_days = max(0, (datetime.now(timezone.utc) - dt).days)
                result["domain_age_days"] = age_days
                break
    except Exception as exc:
        result["rdap_error"] = type(exc).__name__

    _LIVE_CACHE[reg_domain] = (now, result)
    return result


def analyze_links(text: str, *, enable_live_probe: bool | None = None, timeout_sec: float | None = None) -> list[dict[str, Any]]:
    """Perform zero-click structural, homoglyph, and brand-impersonation forensics on all SMS URLs."""
    settings = get_settings()
    cfg = get_brands_config()
    conf_map: dict[str, str] = cfg.get("confusables", {})
    risk_kws = [str(k).lower() for k in cfg.get("subdomain_risk_keywords", [])]
    scoring = cfg.get("scoring", {})
    sim_thr = float(scoring.get("similarity_threshold", 0.80))
    weights = scoring.get("weights", {})
    young_days = int(scoring.get("rdap_young_domain_days", 30))

    live = settings.enable_live_link_probe if enable_live_probe is None else enable_live_probe
    timeout = float(settings.link_probe_timeout_sec if timeout_sec is None else timeout_sec)

    if not text:
        return []

    # Detect protected brands claimed in the message body (supports whole-word and OCR-glued UPPER tokens >= 4 chars)
    mentioned_brands: list[dict[str, Any]] = []
    for brand in cfg.get("brands", []):
        tokens = [str(t) for t in brand.get("tokens", []) if str(t).strip()]
        hit = False
        for bt in tokens:
            bt_l = bt.lower()
            if re.search(rf"\b{re.escape(bt_l)}\b", text, flags=re.IGNORECASE):
                hit = True
                break
            # Catch OCR-glued uppercase/mixed brand names like "yourFEDEX" without matching substrings like "groups"
            if len(bt_l) >= 4 and re.search(rf"(?<![A-Z]){re.escape(bt.upper())}(?![A-Z])", text):
                hit = True
                break
        if hit:
            mentioned_brands.append(brand)

    findings: list[dict[str, Any]] = []
    for start, end, raw, info in find_urls(text):
        host = info["host"]
        suffix = info["suffix"]
        reg_domain = _registered_domain(host, suffix)
        folded_host = _fold_confusables(host, conf_map)
        folded_labels = [tok for tok in re.split(r"[.\-_]+", folded_host) if tok]

        reasons: list[str] = []
        flags: list[str] = []
        impersonated_brand: str | None = None
        score = 0.0

        if info["is_ip"]:
            flags.append("raw_ip_host")
            reasons.append("Uses a raw IP address instead of a registered domain.")
            score += float(weights.get("raw_ip_host", 0.45))

        if info["is_punycode"]:
            flags.append("punycode_idn")
            reasons.append("Contains punycode/IDN characters (possible visual homoglyph attack).")
            score += float(weights.get("punycode_idn", 0.35))

        if info["is_shortener"]:
            flags.append("url_shortener")
            reasons.append("Uses a URL shortener that hides the final destination.")
            score += float(weights.get("url_shortener", 0.25))

        if info["is_suspicious_tld"]:
            flags.append("suspicious_tld")
            reasons.append(f"Uses higher-risk TLD '.{suffix}'.")
            score += float(weights.get("suspicious_tld", 0.20))

        # Brand impersonation & confusable lookalike check
        is_official_any = False
        for brand in cfg.get("brands", []):
            official = brand.get("official_domains", [])
            if _is_official(reg_domain, host, official):
                is_official_any = True
                break
            tokens = [str(t).lower() for t in brand.get("tokens", [])]
            for lbl in folded_labels:
                if len(lbl) < 3:
                    continue
                for bt in tokens:
                    if lbl == bt or (len(lbl) >= 4 and len(bt) >= 4 and SequenceMatcher(None, lbl, bt).ratio() >= sim_thr):
                        impersonated_brand = brand["name"]
                        flags.append("lookalike_brand")
                        reasons.append(
                            f"Domain '{reg_domain}' resembles protected brand '{brand['name']}' "
                            f"but does not match its official domains ({', '.join(official[:2])})."
                        )
                        score += float(weights.get("lookalike_brand", 0.55))
                        break
                if impersonated_brand:
                    break
            if impersonated_brand:
                break

        # Brand-vs-link mismatch: SMS claims a protected brand (e.g. FedEx) while linking to an unrelated domain
        if not is_official_any and not impersonated_brand and mentioned_brands:
            claimed = mentioned_brands[0]
            official = claimed.get("official_domains", [])
            impersonated_brand = claimed["name"]
            flags.append("brand_link_mismatch")
            reasons.append(
                f"Message references '{claimed['name']}', but links to unrelated domain '{reg_domain}' "
                f"(official: {', '.join(official[:2])})."
            )
            score += float(weights.get("brand_link_mismatch", 0.45))

        # Keyword-stuffed subdomain/domain (skip official domains)
        if not is_official_any and not info["is_ip"]:
            kw_hits = [kw for kw in risk_kws if kw in folded_labels]
            if kw_hits:
                flags.append("keyword_stuffed_domain")
                reasons.append(f"Non-official domain embeds high-risk keywords: {', '.join(kw_hits[:4])}.")
                score += float(weights.get("keyword_stuffed_domain", 0.20))

        live_info: dict[str, Any] | None = None
        if live and not info["is_ip"]:
            live_info = _probe_live_url(raw, reg_domain, cfg, timeout)
            age = live_info.get("domain_age_days")
            if age is not None and age < young_days:
                flags.append("young_domain")
                reasons.append(f"Domain was registered only {age} day(s) ago.")
                score += float(weights.get("young_domain", 0.40))

        bounded_score = round(min(1.0, score), 4)
        risk_level = "high" if bounded_score >= 0.55 else ("medium" if bounded_score >= 0.20 else "low")
        findings.append(
            {
                "url": raw,
                "start": start,
                "end": end,
                "host": host,
                "registered_domain": reg_domain,
                "suffix": suffix,
                "official_brand_match": is_official_any,
                "impersonated_brand": impersonated_brand,
                "flags": flags,
                "reasons": reasons,
                "risk_score": bounded_score,
                "risk_level": risk_level,
                "live_probe": live_info,
            }
        )
    return findings
