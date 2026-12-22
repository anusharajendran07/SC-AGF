"""Global, configuration-driven feature and span extractor (zero hardcoded lexicons/TLDs/phones)."""
from __future__ import annotations

import ipaddress
import math
from dataclasses import dataclass
from functools import lru_cache
from typing import Any
from urllib.parse import urlparse

import numpy as np
import regex as re

from ifg.config import get_settings, load_yaml
from ifg.data.text_processing import preprocess_text

try:
    import phonenumbers  # type: ignore[import-not-found]
    _HAS_PHONENUMBERS = True
except ImportError:  # pragma: no cover
    phonenumbers = None
    _HAS_PHONENUMBERS = False

try:
    import tldextract  # type: ignore[import-not-found]
    _TLD_EXTRACTOR = tldextract.TLDExtract(suffix_list_urls=())
    _HAS_TLDEXTRACT = True
except Exception:  # pragma: no cover
    _TLD_EXTRACTOR = None
    _HAS_TLDEXTRACT = False

FEATURE_NAMES = [
    "has_link",
    "has_phone",
    "asks_action",
    "ask_secret",
    "asks_money",
    "threat",
    "reassure",
    "casual",
    "irony_cues",
    "emoji",
    "tone_intent_mismatch",
    "reassure_and_asks",
    "s_irony",
    "s_trap",
    "len_log",
    "digit_ratio",
    "excl",
]
IDX_IRONY = FEATURE_NAMES.index("s_irony")
IDX_TRAP = FEATURE_NAMES.index("s_trap")
N_FEATURES = len(FEATURE_NAMES)
SCHEMA_VERSION = "2.0.0"

_EMOJI_RE = re.compile(r"[\U0001F300-\U0001FAFF\u2600-\u27BF]")
_URL_CANDIDATE_RE = re.compile(
    r"(?:https?://\S+|www\.[^\s<>\"']+|(?<![@\w])(?:[\p{L}\p{N}-]+\.)+[\p{L}]{2,}(?:/[^\s<>\"']*)?)",
    re.IGNORECASE,
)
_MASKED_PHONE_RE = re.compile(r"\b\d{2}x{4,}\d+\b", re.IGNORECASE)
_INTL_PHONE_FALLBACK_RE = re.compile(
    r"(?<!\w)(?:\+\d{1,3}[-.\s]?(?:\(?\d{1,4}\)?[-.\s]?){2,4}\d{2,5}|0\d{2,4}[-.\s]?\d{3,4}[-.\s]?\d{3,4})\b"
)
_CONTEXT_PHONE_RE = re.compile(
    r"\b(?:call|dial|text|sms|whatsapp|helpline|contact|reach|number|no\.?)\s*(?:on|at|:|=)?\s*(\+?\d[\d\s-]{6,15}\d)\b",
    re.IGNORECASE,
)
_SENTENCE_SPLIT_RE = re.compile(r"[^\n.!?]+")


@dataclass(frozen=True)
class SignalSpec:
    schema_version: str
    url_shorteners: frozenset[str]
    suspicious_tlds: frozenset[str]
    known_extra_tlds: frozenset[str]
    non_url_dotted_fps: frozenset[str]
    default_phone_regions: tuple[str, ...]
    currency_codes: tuple[str, ...]
    action_re: re.Pattern[str]
    secret_nouns_re: re.Pattern[str]
    ask_secret_verbs_re: re.Pattern[str]
    negation_guard_re: re.Pattern[str]
    money_re: re.Pattern[str]
    threat_re: re.Pattern[str]
    reassure_re: re.Pattern[str]
    casual_re: re.Pattern[str]
    irony_re: re.Pattern[str]
    quoted_alert_re: re.Pattern[str]


def _compile_word_union(terms: list[str], *, block_leading_dot: bool = False) -> re.Pattern[str]:
    joined = "|".join(f"(?:{t})" for t in terms)
    lead = r"(?<![\w.])" if block_leading_dot else r"\b"
    return re.compile(rf"{lead}(?:{joined})\b", re.IGNORECASE)


@lru_cache(maxsize=1)
def get_signal_spec() -> SignalSpec:
    settings = get_settings()
    assert settings.config_dir is not None
    net = load_yaml(settings.config_dir / "signals" / "network.yaml")
    lex = load_yaml(settings.config_dir / "signals" / "lexicon.yaml")
    pats = lex["patterns"]

    cur_codes = tuple(c.upper() for c in net.get("currency_codes", []))
    cur_alt = "|".join(re.escape(c) for c in cur_codes) if cur_codes else "USD"
    money_terms = "|".join(f"(?:{t})" for t in pats["money_words"]["terms"])
    money_pat = (
        rf"(?:\p{{Sc}}\s?\d[\d,.]*|\b(?:{cur_alt})\.?\s?\d[\d,.]*|\b\d[\d,.]*\s?(?:{cur_alt})\b|"
        rf"\b(?:{money_terms})\b)"
    )

    regions = tuple(settings.default_phone_regions or net.get("default_phone_regions", ["US", "GB", "IN"]))

    return SignalSpec(
        schema_version=str(lex.get("version", SCHEMA_VERSION)),
        url_shorteners=frozenset(s.lower() for s in net.get("url_shorteners", [])),
        suspicious_tlds=frozenset(t.lower() for t in net.get("suspicious_tlds", [])),
        known_extra_tlds=frozenset(t.lower() for t in net.get("known_extra_tlds", [])),
        non_url_dotted_fps=frozenset(x.lower() for x in net.get("non_url_dotted_false_positives", [])),
        default_phone_regions=regions,
        currency_codes=cur_codes,
        action_re=_compile_word_union(pats["action"]["terms"]),
        secret_nouns_re=_compile_word_union(pats["secret_nouns"]["terms"]),
        ask_secret_verbs_re=_compile_word_union(pats["ask_secret_verbs"]["terms"]),
        negation_guard_re=_compile_word_union(pats["negation_guard"]["terms"]),
        money_re=re.compile(money_pat, re.IGNORECASE),
        threat_re=_compile_word_union(pats["threat"]["terms"]),
        reassure_re=_compile_word_union(pats["reassure"]["terms"]),
        casual_re=_compile_word_union(pats["casual"]["terms"], block_leading_dot=True),
        irony_re=_compile_word_union(pats["irony"]["terms"]),
        quoted_alert_re=re.compile(pats["quoted_alert"]["pattern"], re.IGNORECASE),
    )


def reset_signal_cache() -> None:
    get_signal_spec.cache_clear()


def find_urls(text: str, spec: SignalSpec | None = None) -> list[tuple[int, int, str, dict[str, Any]]]:
    """Detect URLs globally using urllib.parse + optional tldextract public suffix list."""
    spec = spec or get_signal_spec()
    found: list[tuple[int, int, str, dict[str, Any]]] = []
    for m in _URL_CANDIDATE_RE.finditer(text):
        raw = m.group(0).rstrip(".,;:!?)\"'")
        end = m.start() + len(raw)
        low = raw.lower()
        if low in spec.non_url_dotted_fps:
            continue
        has_scheme = low.startswith(("http://", "https://", "www."))
        probe = raw if "://" in raw else f"http://{raw}"
        parsed = urlparse(probe)
        host = (parsed.hostname or "").lower()
        if not host:
            continue
        is_ip = False
        try:
            ipaddress.ip_address(host)
            is_ip = True
        except ValueError:
            pass

        suffix = ""
        reg_domain = host
        if _HAS_TLDEXTRACT and _TLD_EXTRACTOR is not None:
            ext = _TLD_EXTRACTOR(host)
            suffix = ext.suffix.lower()
            if ext.domain and ext.suffix:
                reg_domain = f"{ext.domain}.{ext.suffix}".lower()
        elif "." in host:
            suffix = host.rsplit(".", 1)[-1].lower()
            parts = host.split(".")
            if len(parts) >= 2:
                reg_domain = f"{parts[-2]}.{parts[-1]}".lower()

        if not has_scheme and not is_ip:
            # Avoid matching prose abbreviations like "foo.bar" unless TLD is recognized or path exists
            has_path = "/" in raw
            valid_tld = suffix in spec.known_extra_tlds or (_HAS_TLDEXTRACT and bool(suffix))
            if not valid_tld and not has_path:
                continue
            if suffix not in spec.known_extra_tlds and len(suffix) > 6 and not has_path:
                continue

        info = {
            "host": host,
            "suffix": suffix,
            "is_ip": is_ip,
            "is_punycode": "xn--" in host,
            "is_shortener": host in spec.url_shorteners or reg_domain in spec.url_shorteners,
            "is_suspicious_tld": suffix in spec.suspicious_tlds,
        }
        found.append((m.start(), end, raw, info))
    return found


def find_phones(text: str, spec: SignalSpec | None = None) -> list[tuple[int, int, str]]:
    """Detect phone numbers globally using phonenumbers when installed, else context/international rules."""
    spec = spec or get_signal_spec()
    spans: list[tuple[int, int, str]] = []
    seen: list[tuple[int, int]] = []

    def _add(a: int, b: int, val: str) -> None:
        if any(not (b <= sa or a >= sb) for sa, sb in seen):
            return
        seen.append((a, b))
        spans.append((a, b, val))

    if _HAS_PHONENUMBERS and phonenumbers is not None:
        for region in spec.default_phone_regions:
            try:
                for match in phonenumbers.PhoneNumberMatcher(text, region):
                    _add(match.start, match.end, match.raw_string)
            except Exception:
                continue

    for m in _INTL_PHONE_FALLBACK_RE.finditer(text):
        _add(m.start(), m.end(), m.group(0))
    for m in _MASKED_PHONE_RE.finditer(text):
        _add(m.start(), m.end(), m.group(0))
    for m in _CONTEXT_PHONE_RE.finditer(text):
        _add(m.start(1), m.end(1), m.group(1))
    return sorted(spans, key=lambda s: s[0])


def find_ask_secret_spans(text: str, spec: SignalSpec | None = None) -> list[tuple[int, int, str]]:
    """Detect secret/credential solicitation within sentence bounds, suppressing safety advisories."""
    spec = spec or get_signal_spec()
    spans: list[tuple[int, int, str]] = []
    for sent in _SENTENCE_SPLIT_RE.finditer(text):
        chunk = sent.group(0)
        base = sent.start()
        if spec.negation_guard_re.search(chunk):
            continue
        sec_matches = list(spec.secret_nouns_re.finditer(chunk))
        verb_matches = list(spec.ask_secret_verbs_re.finditer(chunk))
        if not sec_matches:
            # Allow generic "code" only when paired closely with a secret-solicitation verb
            if verb_matches:
                for cm in re.finditer(r"\bcode\b", chunk, re.IGNORECASE):
                    for vm in verb_matches:
                        if abs(vm.start() - cm.start()) <= 35:
                            a = min(vm.start(), cm.start())
                            b = max(vm.end(), cm.end())
                            spans.append((base + a, base + b, chunk[a:b]))
                            break
            continue
        if not verb_matches:
            continue
        for vm in verb_matches:
            for sm in sec_matches:
                dist = abs(vm.start() - sm.start())
                if dist <= 60:
                    a = min(vm.start(), sm.start())
                    b = max(vm.end(), sm.end())
                    spans.append((base + a, base + b, chunk[a:b]))
                    break
    return spans


def _is_legit_warning_context(text: str, spec: SignalSpec) -> bool:
    """Detect defensive security notices like 'Do not share OTP' or 'block the card in the official app'."""
    has_neg = bool(spec.negation_guard_re.search(text))
    has_official_app = bool(re.search(r"\b(?:in|via|through|at)\s+(?:the\s+)?official\s+(?:app|portal|branch|website)\b", text, re.IGNORECASE))
    return has_neg or has_official_app


def spans_for(text: str) -> list[dict[str, Any]]:
    """Return non-overlapping priority-ordered cue spans with exact character offsets."""
    cleaned = preprocess_text(text)
    spec = get_signal_spec()
    taken = np.zeros(len(cleaned), dtype=bool)
    out: list[dict[str, Any]] = []

    def _claim(a: int, b: int, category: str, group: str) -> None:
        if b > a and not taken[a:b].any():
            taken[a:b] = True
            out.append({"start": a, "end": b, "category": category, "group": group, "text": cleaned[a:b]})

    for a, b, _ in find_ask_secret_spans(cleaned, spec):
        _claim(a, b, "asks for a secret", "request")
    for m in spec.reassure_re.finditer(cleaned):
        _claim(m.start(), m.end(), "reassurance", "tone")
    for m in spec.threat_re.finditer(cleaned):
        _claim(m.start(), m.end(), "threat or urgency", "pressure")
    for m in spec.money_re.finditer(cleaned):
        _claim(m.start(), m.end(), "money", "request")
    for a, b, _, _ in find_urls(cleaned, spec):
        _claim(a, b, "link", "request")
    for a, b, _ in find_phones(cleaned, spec):
        _claim(a, b, "phone number", "request")
    for m in spec.action_re.finditer(cleaned):
        _claim(m.start(), m.end(), "asks you to act", "request")
    for m in spec.quoted_alert_re.finditer(cleaned):
        _claim(m.start(), m.end(), "quoted alert", "tone")
    for m in spec.irony_re.finditer(cleaned):
        _claim(m.start(), m.end(), "irony cue", "tone")
    for m in spec.casual_re.finditer(cleaned):
        _claim(m.start(), m.end(), "casual tone", "tone")
    for m in _EMOJI_RE.finditer(cleaned):
        _claim(m.start(), m.end(), "emoji", "tone")

    return sorted(out, key=lambda s: s["start"])


def extract(text: str) -> np.ndarray:
    """Extract normalized 17-dim signal vector strictly bounded in [0.0, 1.0]."""
    settings = get_settings()
    spec = get_signal_spec()
    t = preprocess_text(text)

    urls = find_urls(t, spec)
    phones = find_phones(t, spec)
    secret_spans = find_ask_secret_spans(t, spec)

    link = bool(urls)
    phone = bool(phones)
    action = bool(spec.action_re.search(t))
    secret = bool(secret_spans)
    money = bool(spec.money_re.search(t))
    threat = bool(spec.threat_re.search(t))
    reassure = bool(spec.reassure_re.search(t))
    has_emoji = bool(_EMOJI_RE.search(t))
    casual = bool(spec.casual_re.search(t)) or has_emoji
    n_irony = len(spec.irony_re.findall(t))
    has_quoted_alert = bool(spec.quoted_alert_re.search(t))

    asks = action or secret or money
    s_irony = min(1.0, 0.5 * n_irony + (0.5 if has_quoted_alert else 0.0))

    # s_trap requires reassurance paired with active secret/money/action+link request,
    # suppressed when the message explicitly tells the user NOT to share or to use the official app.
    defensive = _is_legit_warning_context(t, spec)
    solicits = secret or (action and link) or (money and (action or link) and not defensive)
    s_trap = 1.0 if (reassure and solicits and not (defensive and not secret and not link)) else 0.0

    max_chars = max(int(settings.max_input_chars), 10)
    len_log = min(1.0, float(math.log1p(len(t)) / math.log1p(max_chars)))
    digit_ratio = float(sum(c.isdigit() for c in t) / max(len(t), 1))
    excl = min(t.count("!"), 3) / 3.0

    return np.array(
        [
            float(link),
            float(phone),
            float(action),
            float(secret),
            float(money),
            float(threat),
            float(reassure),
            float(casual),
            min(n_irony, 3) / 3.0,
            float(has_emoji),
            float(casual and asks),
            float(reassure and asks),
            float(s_irony),
            float(s_trap),
            len_log,
            digit_ratio,
            excl,
        ],
        dtype=np.float32,
    )


def extract_many(texts: list[str]) -> np.ndarray:
    if not texts:
        return np.zeros((0, N_FEATURES), dtype=np.float32)
    return np.stack([extract(t) for t in texts])


def describe_signals(text: str) -> dict[str, float]:
    vec = extract(text)
    return {name: round(float(val), 4) for name, val in zip(FEATURE_NAMES, vec) if val > 0.0}
