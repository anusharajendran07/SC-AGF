"""Smishing Campaign Radar: template skeletonization and wave clustering."""
from __future__ import annotations

import hashlib
import re
from collections import Counter, defaultdict
from typing import Any

from ifg.ml.features import find_phones, find_urls

_AMOUNT_RE = re.compile(r"(?:\$|£|€|₹|\brs\.?\s?|\busd\s?|\binr\s?|\beur\s?|\bgbp\s?)\s?\d[\d,.]*", re.IGNORECASE)
_CODE_RE = re.compile(r"\b\d{4,}\b")
_WORD_RE = re.compile(r"[a-z0-9<>]+")


def mask_template_skeleton(text: str) -> tuple[str, list[str]]:
    """Mask variable URLs, phones, amounts, and long numbers to reveal reusable scam templates."""
    domains: list[str] = []
    out = text
    # Replace URLs from right-to-left to preserve offsets
    for start, end, _raw, info in sorted(find_urls(out), key=lambda x: x[0], reverse=True):
        domains.append(info["host"])
        out = out[:start] + "<URL>" + out[end:]
    for start, end, _raw in sorted(find_phones(out), key=lambda x: x[0], reverse=True):
        out = out[:start] + "<PHONE>" + out[end:]
    out = _AMOUNT_RE.sub("<AMT>", out)
    out = _CODE_RE.sub("<NUM>", out)
    out = re.sub(r"\s+", " ", out).strip().lower()
    return out, sorted(set(domains))


def _token_jaccard(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


class _UnionFind:
    def __init__(self, n: int) -> None:
        self.parent = list(range(n))

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[rb] = ra


def cluster_campaigns(
    items: list[dict[str, Any]],
    *,
    jaccard_threshold: float = 0.45,
) -> list[dict[str, Any]]:
    """Group suspicious messages into coordinated campaign clusters by template + domain similarity.

    Each item must have keys: 'text', 'score', 'smishing', and optionally 'playbook'.
    """
    flagged = [it for it in items if bool(it.get("smishing"))]
    if not flagged:
        return []

    skeletons: list[str] = []
    token_sets: list[set[str]] = []
    domain_sets: list[set[str]] = []
    for it in flagged:
        sk, doms = mask_template_skeleton(str(it["text"]))
        skeletons.append(sk)
        token_sets.append(set(_WORD_RE.findall(sk)))
        domain_sets.append(set(doms))

    n = len(flagged)
    uf = _UnionFind(n)
    for i in range(n):
        for j in range(i + 1, n):
            same_skeleton = skeletons[i] == skeletons[j]
            shared_domain = bool(domain_sets[i] & domain_sets[j])
            sim = _token_jaccard(token_sets[i], token_sets[j])
            if same_skeleton or sim >= jaccard_threshold or (shared_domain and sim >= 0.25):
                uf.union(i, j)

    groups: dict[int, list[int]] = defaultdict(list)
    for idx in range(n):
        groups[uf.find(idx)].append(idx)

    clusters: list[dict[str, Any]] = []
    for idxs in groups.values():
        rep_sk = skeletons[idxs[0]]
        cid = hashlib.sha256(rep_sk.encode("utf-8")).hexdigest()[:10]
        dom_counts: Counter[str] = Counter()
        pb_counts: Counter[str] = Counter()
        scores: list[float] = []
        for idx in idxs:
            dom_counts.update(domain_sets[idx])
            if flagged[idx].get("playbook"):
                pb_counts[str(flagged[idx]["playbook"])] += 1
            scores.append(float(flagged[idx].get("score", 0.0)))

        clusters.append(
            {
                "cluster_id": f"cmp_{cid}",
                "size": len(idxs),
                "template_skeleton": rep_sk,
                "mean_score": round(sum(scores) / len(scores), 4),
                "domains": [d for d, _ in dom_counts.most_common(5)],
                "top_playbooks": [p for p, _ in pb_counts.most_common(3)],
            }
        )

    clusters.sort(key=lambda c: (c["size"], c["mean_score"]), reverse=True)
    return clusters
