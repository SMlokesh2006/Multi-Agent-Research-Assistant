"""Aspect decomposition, query/source aspect mapping, and empirical priority helpers."""

from __future__ import annotations

import math
import re
from typing import Any

from src.utils.chunk_ranker import tokenize

DEFAULT_COMPARISON_ASPECTS: list[str] = [
    "definitions/mechanics",
    "accuracy/empirical evidence",
    "cost and latency",
    "maintenance",
    "security/privacy",
    "hybrid approaches",
]

_COMPARISON_QUERY_RE = re.compile(
    r"\b(?:vs\.?|versus|compare|comparing|comparison|trade-?offs?)\b",
    re.IGNORECASE,
)

_ASPECT_KEYWORDS: dict[str, set[str]] = {
    "definitions/mechanics": {
        "definition",
        "definitions",
        "mechanics",
        "architecture",
        "how",
        "works",
        "mechanism",
        "retrieval",
        "embedding",
        "weights",
        "pipeline",
        "overview",
        "fundamentals",
    },
    "accuracy/empirical evidence": {
        "accuracy",
        "empirical",
        "benchmark",
        "benchmarks",
        "evaluation",
        "eval",
        "hallucination",
        "hallucinations",
        "f1",
        "precision",
        "recall",
        "mmlu",
        "knowledge",
        "injection",
        "performance",
        "experiment",
        "study",
        "paper",
        "ablation",
        "arxiv",
    },
    "cost and latency": {
        "cost",
        "costs",
        "pricing",
        "tco",
        "latency",
        "p95",
        "p99",
        "throughput",
        "token",
        "tokens",
        "compute",
        "gpu",
        "memory",
        "inference",
        "training",
        "budget",
    },
    "maintenance": {
        "maintenance",
        "maintain",
        "operations",
        "operational",
        "update",
        "updates",
        "freshness",
        "drift",
        "reindex",
        "retraining",
        "lifecycle",
        "monitoring",
        "deployment",
        "complexity",
    },
    "security/privacy": {
        "security",
        "privacy",
        "compliance",
        "gdpr",
        "hipaa",
        "rbac",
        "access",
        "control",
        "poisoning",
        "injection",
        "manipulation",
        "leakage",
        "pii",
        "governance",
        "attack",
    },
    "hybrid approaches": {
        "hybrid",
        "raft",
        "combined",
        "combine",
        "both",
        "integration",
        "retrieval-augmented",
        "fine-tuned",
        "adapter",
        "lora",
        "qlora",
        "rerank",
    },
}

_EMPIRICAL_TERMS = {
    "empirical",
    "benchmark",
    "benchmarks",
    "evaluation",
    "accuracy",
    "ablation",
    "experiment",
    "experiments",
    "dataset",
    "knowledge",
    "injection",
    "outperforms",
    "score",
    "scores",
    "f1",
    "exact",
    "match",
}


def is_comparison_query(query: str) -> bool:
    """Return True if ``query`` asks to compare approaches or trade-offs."""
    return bool(_COMPARISON_QUERY_RE.search(query or ""))


def get_default_aspects(query: str) -> list[str]:
    """Return default required aspects for ``query`` (full 6-aspect rubric for comparisons)."""
    if is_comparison_query(query):
        return list(DEFAULT_COMPARISON_ASPECTS)
    return [
        "definitions/mechanics",
        "empirical evidence",
        "cost and performance",
        "limitations and risks",
    ]


def classify_aspect(
    text: str,
    required_aspects: list[str] | None = None,
) -> str:
    """Map a query, gap, or source title to its closest aspect label."""
    aspects = [a.strip() for a in (required_aspects or []) if str(a).strip()]
    if not aspects:
        aspects = list(DEFAULT_COMPARISON_ASPECTS)

    text_tokens = set(tokenize(text))
    if not text_tokens:
        return aspects[0]

    best_aspect = aspects[0]
    best_score = -1.0
    for aspect in aspects:
        low_aspect = aspect.lower()
        kw_pool = set(tokenize(low_aspect))
        for known_name, kws in _ASPECT_KEYWORDS.items():
            if low_aspect == known_name or (set(tokenize(known_name)) & kw_pool):
                kw_pool |= kws
        overlap = len(text_tokens & kw_pool)
        # Prefer direct aspect-name word matches slightly over generic keywords
        direct = len(text_tokens & set(tokenize(low_aspect))) * 0.5
        score = overlap + direct
        if score > best_score:
            best_score = score
            best_aspect = aspect

    return best_aspect


def build_comparison_empirical_queries(query: str) -> list[str]:
    """Build head-to-head empirical paper queries (e.g. for arXiv) on comparison topics."""
    low = (query or "").lower()
    if "rag" in low and ("fine-tun" in low or "finetun" in low or "fine tun" in low):
        return [
            "RAG vs fine-tuning knowledge injection",
            "retrieval-augmented fine-tuning benchmark",
        ]

    # Generic comparison fallback extracting core tokens
    tokens = tokenize(query)
    core = " ".join(tokens[:5]) or (query or "").strip()
    return [
        f"{core} empirical benchmark comparison",
        f"{core} accuracy evaluation study",
    ]


def get_source_aspect(
    source: dict[str, Any],
    required_aspects: list[str] | None = None,
) -> str:
    """Return the aspect assigned to a SourceDocument, classifying lazily if missing."""
    meta = source.get("metadata") or {}
    explicit = str(meta.get("aspect") or "").strip()
    if explicit:
        return explicit
    probe = f"{source.get('title', '')} {meta.get('query', '')}".strip()
    return classify_aspect(probe, required_aspects)


def compute_aspect_source_counts(
    sources: dict[str, dict[str, Any]],
    required_aspects: list[str] | None = None,
) -> dict[str, int]:
    """Count retrieved sources per aspect."""
    counts: dict[str, int] = {}
    for src in sources.values():
        if not isinstance(src, dict):
            continue
        aspect = get_source_aspect(src, required_aspects)
        counts[aspect] = counts.get(aspect, 0) + 1
    return counts


def is_aspect_at_cap(
    aspect: str,
    sources: dict[str, dict[str, Any]],
    *,
    required_aspects: list[str] | None = None,
    max_share: float = 0.30,
    min_sources_before_cap: int = 4,
) -> bool:
    """Return True if ``aspect`` already holds >= ``max_share`` of retrieved sources."""
    total = len(sources)
    if total < min_sources_before_cap:
        return False
    counts = compute_aspect_source_counts(sources, required_aspects)
    max_allowed = max(1, math.floor(total * max_share))
    return counts.get(aspect, 0) >= max_allowed


def has_primary_empirical_accuracy_source(
    sources: dict[str, dict[str, Any]],
    evidence: dict[str, dict[str, Any]] | None = None,
    required_aspects: list[str] | None = None,
) -> bool:
    """Return True if at least one primary empirical source covers accuracy/benchmarks."""
    evidence = evidence or {}
    for sid, src in sources.items():
        if not isinstance(src, dict):
            continue
        tier = str(src.get("source_tier") or "secondary").lower()
        st = str(src.get("source_type") or "web").lower()
        if tier != "primary" and st != "arxiv":
            continue

        aspect = get_source_aspect(src, required_aspects).lower()
        title_tokens = set(tokenize(str(src.get("title", ""))))
        chunk_tokens: set[str] = set()
        for c in evidence.values():
            if isinstance(c, dict) and c.get("source_id") == sid:
                chunk_tokens |= set(tokenize(str(c.get("text", ""))))

        combined = title_tokens | chunk_tokens
        if (
            "accuracy" in aspect
            or "empirical" in aspect
            or bool(combined & _EMPIRICAL_TERMS)
        ):
            return True
    return False
