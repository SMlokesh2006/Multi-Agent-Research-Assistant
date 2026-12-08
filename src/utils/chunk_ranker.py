"""Lightweight BM25-style chunk relevance ranker and source-tier preference helper.

Selects the most relevant EvidenceChunks across ALL chunk positions (not just -C1/-C2)
without requiring external embedding or ML dependencies.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from typing import Any

from src.config import settings

_TOKEN_RE = re.compile(r"[a-z0-9][a-z0-9_-]{1,}")
_STOPWORDS = {
    "a",
    "an",
    "and",
    "are",
    "as",
    "at",
    "be",
    "between",
    "by",
    "compare",
    "comparing",
    "do",
    "does",
    "for",
    "from",
    "how",
    "in",
    "is",
    "it",
    "of",
    "on",
    "or",
    "that",
    "the",
    "their",
    "this",
    "to",
    "using",
    "versus",
    "vs",
    "what",
    "when",
    "where",
    "which",
    "why",
    "with",
}

_TIER_MULTIPLIER = {
    "primary": 1.35,
    "secondary": 1.0,
    "low": 0.65,
}


def tokenize(text: str) -> list[str]:
    """Tokenize text into lowercase content terms, filtering stopwords."""
    return [
        tok
        for tok in _TOKEN_RE.findall((text or "").lower())
        if tok not in _STOPWORDS
    ]


def _chunk_index_num(chunk_id: str) -> int:
    tail = chunk_id.rsplit("-C", 1)[-1]
    return int(tail) if tail.isdigit() else 999999


def select_relevant_chunk_ids(
    query: str,
    evidence: dict[str, dict[str, Any]],
    sources: dict[str, dict[str, Any]] | None = None,
    subquestions: list[str] | None = None,
    max_chunks: int = 45,
    max_per_source: int | None = None,
    max_low_tier_sources: int | None = None,
) -> list[str]:
    """Select top-ranked chunk IDs by BM25 relevance + source tier, respecting caps.

    Ensures deeper chunks (e.g. ``-C8``, ``-C15``) matching the query beat
    generic ``-C1`` intros, enforces ``max_low_tier_sources`` diversity, and
    avoids letting one source monopolize the entire prompt window.
    """
    if not evidence:
        return []

    sources = sources or {}
    per_source_cap = (
        max_per_source
        if max_per_source is not None
        else settings.research.max_chunks_per_source_prompt
    )
    low_tier_cap = (
        max_low_tier_sources
        if max_low_tier_sources is not None
        else settings.source_quality.max_low_tier_sources
    )

    combined_query = " ".join([query or "", *(subquestions or [])]).strip()
    query_tokens = tokenize(combined_query)
    if not query_tokens:
        query_tokens = [tok for tok in _TOKEN_RE.findall(combined_query.lower())]

    docs: dict[str, list[str]] = {}
    doc_freq: Counter[str] = Counter()
    total_len = 0

    for cid, raw_chunk in evidence.items():
        loc = raw_chunk.get("location")
        loc_str = str(loc) if loc else ""
        tokens = tokenize(f"{loc_str} {raw_chunk.get('text', '')}")
        docs[cid] = tokens
        total_len += len(tokens)
        for term in set(tokens):
            doc_freq[term] += 1

    num_docs = len(docs)
    avg_dl = (total_len / num_docs) if num_docs else 1.0
    k1 = 1.5
    b = 0.75

    scored: list[tuple[float, str, str]] = []
    for cid, tokens in docs.items():
        raw_chunk = evidence[cid]
        sid = str(raw_chunk.get("source_id") or cid.split("-")[0])
        src = sources.get(sid) or {}
        tier = str(src.get("source_tier") or (src.get("metadata") or {}).get("source_tier") or "secondary")
        tier_mult = _TIER_MULTIPLIER.get(tier, 1.0)

        tf_counts = Counter(tokens)
        dl = len(tokens) or 1
        bm25 = 0.0
        for qt in set(query_tokens):
            tf = tf_counts.get(qt, 0)
            if tf == 0:
                continue
            df = doc_freq.get(qt, 0)
            idf = math.log(1.0 + (num_docs - df + 0.5) / (df + 0.5))
            denom = tf + k1 * (1.0 - b + b * (dl / max(avg_dl, 1.0)))
            bm25 += idf * ((tf * (k1 + 1.0)) / max(denom, 1e-6))

        # Slight location/heading bonus for targeted sections (e.g. Risk Factors, Abstract)
        loc_tokens = set(tokenize(str(raw_chunk.get("location") or "")))
        if loc_tokens & set(query_tokens):
            bm25 += 0.5

        final_score = bm25 * tier_mult
        # Deterministic tie-breaker: prefer primary tier, then earlier chunk index
        scored.append((final_score, sid, cid))

    # Sort descending by score, then primary tier, then chunk id
    scored.sort(key=lambda item: (-item[0], -_TIER_MULTIPLIER.get(
        str((sources.get(item[1]) or {}).get("source_tier") or "secondary"), 1.0
    ), _chunk_index_num(item[2]), item[2]))

    selected: list[str] = []
    per_source_counts: dict[str, int] = {}
    selected_low_tier_sids: set[str] = set()

    for score, sid, cid in scored:
        if len(selected) >= max_chunks:
            break
        src = sources.get(sid) or {}
        tier = str(src.get("source_tier") or (src.get("metadata") or {}).get("source_tier") or "secondary")
        if tier == "low" and sid not in selected_low_tier_sids and len(selected_low_tier_sids) >= low_tier_cap:
            continue
        if per_source_counts.get(sid, 0) >= per_source_cap:
            continue
        selected.append(cid)
        per_source_counts[sid] = per_source_counts.get(sid, 0) + 1
        if tier == "low":
            selected_low_tier_sids.add(sid)

    # Second pass if caps left budget unused and no other primary/secondary chunks existed
    if len(selected) < max_chunks:
        selected_set = set(selected)
        for _, sid, cid in scored:
            if len(selected) >= max_chunks:
                break
            if cid in selected_set:
                continue
            src = sources.get(sid) or {}
            tier = str(src.get("source_tier") or (src.get("metadata") or {}).get("source_tier") or "secondary")
            if tier == "low" and sid not in selected_low_tier_sids and len(selected_low_tier_sids) >= low_tier_cap:
                continue
            selected.append(cid)
            selected_set.add(cid)
            if tier == "low":
                selected_low_tier_sids.add(sid)

    return selected


def log_evidence_depth(
    stage: str,
    sources: dict[str, dict[str, Any]],
    all_evidence: dict[str, dict[str, Any]],
    selected_chunk_ids: list[str],
    logger_obj: Any,
) -> dict[str, dict[str, int]]:
    """Log per-source chunk counts created vs sent to ``stage`` (analyst/writer/critic)."""
    created_counts: Counter[str] = Counter()
    for cid, raw in all_evidence.items():
        sid = str(raw.get("source_id") or cid.split("-")[0])
        created_counts[sid] += 1

    sent_counts: Counter[str] = Counter()
    for cid in selected_chunk_ids:
        raw = all_evidence.get(cid) or {}
        sid = str(raw.get("source_id") or cid.split("-")[0])
        sent_counts[sid] += 1

    summary: dict[str, dict[str, int]] = {}
    for sid in sorted(
        set(sources.keys()) | set(created_counts.keys()),
        key=lambda s: (0, int(s[1:])) if s.startswith("S") and s[1:].isdigit() else (1, 0),
    ):
        summary[sid] = {
            "created": created_counts.get(sid, 0),
            f"sent_to_{stage}": sent_counts.get(sid, 0),
        }

    logger_obj.info(
        "evidence_depth[%s]: total_created=%d, sent=%d, per_source=%s",
        stage,
        len(all_evidence),
        len(selected_chunk_ids),
        summary,
    )
    return summary


def rank_and_cap_search_candidates(
    candidates: list[Any],
    *,
    query: str,
    sources: dict[str, dict[str, Any]] | None = None,
    subquestions: list[str] | None = None,
    required_aspects: list[str] | None = None,
    max_candidates: int | None = None,
    max_aspect_share: float | None = None,
    max_low_tier_sources: int | None = None,
) -> list[Any]:
    """Rank search result candidates by query relevance + source tier and cap count.

    Respects ``max_aspect_share`` (when >= 4 candidates span multiple aspects) and
    ``max_low_tier_sources`` so Content Reader does not spend LLM calls on unused or
    off-balance URLs.
    """
    if not candidates:
        return []

    from src.state import classify_source_tier, extract_domain
    from src.utils.aspects import classify_aspect, get_source_aspect

    cap = (
        max_candidates
        if max_candidates is not None
        else settings.research.content_reader_max_sources
    )
    aspect_share = (
        max_aspect_share
        if max_aspect_share is not None
        else settings.research.max_aspect_source_share
    )
    low_cap = (
        max_low_tier_sources
        if max_low_tier_sources is not None
        else settings.source_quality.max_low_tier_sources
    )
    sources = sources or {}

    query_terms = set(tokenize(" ".join([query or "", *(subquestions or [])])))

    scored: list[tuple[float, int, Any, str, str, str]] = []
    for idx, item in enumerate(candidates):
        url = getattr(item, "url", None) if not isinstance(item, dict) else item.get("url", "")
        title = getattr(item, "title", "") if not isinstance(item, dict) else item.get("title", "")
        snippet = (
            getattr(item, "snippet", "")
            if not isinstance(item, dict)
            else item.get("snippet", item.get("content", ""))
        )
        sid = (
            getattr(item, "source_id", "")
            if not isinstance(item, dict)
            else item.get("source_id", "")
        )
        raw_score = float(
            getattr(item, "score", 0.0) if not isinstance(item, dict) else item.get("score", 0.0)
        )
        src = sources.get(sid) or {}
        tier = str(src.get("source_tier") or classify_source_tier(url or "", "web"))
        tier_mult = _TIER_MULTIPLIER.get(tier, 1.0)
        aspect = (
            get_source_aspect(src, required_aspects)
            if src
            else classify_aspect(f"{title} {snippet}", required_aspects)
        )

        item_terms = set(tokenize(f"{title} {snippet}"))
        overlap = (len(query_terms & item_terms) / max(len(query_terms), 1)) if query_terms else 0.0
        combined = (overlap * 2.0 + raw_score) * tier_mult
        scored.append((combined, idx, item, tier, aspect, extract_domain(url or "")))

    scored.sort(key=lambda row: (-row[0], row[1]))

    selected: list[Any] = []
    aspect_counts: dict[str, int] = {}
    low_domains: set[str] = set()
    distinct_aspects = {row[4] for row in scored if row[4]}
    enforce_aspect_cap = len(scored) >= 4 and len(distinct_aspects) > 1 and cap >= 4
    per_aspect_cap = max(1, math.floor(cap * aspect_share))

    for _, _, item, tier, aspect, dom in scored:
        if len(selected) >= cap:
            break
        if tier == "low" and dom not in low_domains and len(low_domains) >= low_cap:
            continue
        if enforce_aspect_cap and aspect_counts.get(aspect, 0) >= per_aspect_cap:
            continue
        selected.append(item)
        aspect_counts[aspect] = aspect_counts.get(aspect, 0) + 1
        if tier == "low" and dom:
            low_domains.add(dom)

    # Backfill if strict caps left budget below target
    if len(selected) < cap:
        selected_ids = {id(x) for x in selected}
        for _, _, item, tier, _, dom in scored:
            if len(selected) >= cap:
                break
            if id(item) in selected_ids:
                continue
            if tier == "low" and dom not in low_domains and len(low_domains) >= low_cap:
                continue
            selected.append(item)
            selected_ids.add(id(item))
            if tier == "low" and dom:
                low_domains.add(dom)

    return selected


def rank_and_cap_sources(
    query: str,
    sources: dict[str, dict[str, Any]],
    evidence: dict[str, dict[str, Any]],
    *,
    subquestions: list[str] | None = None,
    required_aspects: list[str] | None = None,
    max_sources: int | None = None,
    max_aspect_share: float | None = None,
    max_low_tier_sources: int | None = None,
) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
    """Rank retrieved sources by relevance + tier, enforce aspect-share cap, and trim."""
    if not sources:
        return {}, dict(evidence)

    from src.utils.aspects import get_source_aspect

    cap = max_sources if max_sources is not None else settings.research.analyst_max_sources
    aspect_share = (
        max_aspect_share
        if max_aspect_share is not None
        else settings.research.max_aspect_source_share
    )
    low_cap = (
        max_low_tier_sources
        if max_low_tier_sources is not None
        else settings.source_quality.max_low_tier_sources
    )

    if len(sources) <= cap:
        return dict(sources), dict(evidence)

    query_terms = set(tokenize(" ".join([query or "", *(subquestions or [])])))
    chunks_by_sid: dict[str, list[dict[str, Any]]] = {}
    for chunk in evidence.values():
        if isinstance(chunk, dict):
            chunks_by_sid.setdefault(str(chunk.get("source_id", "")), []).append(chunk)

    scored: list[tuple[float, str, str, str]] = []
    for sid, src in sources.items():
        if not isinstance(src, dict):
            continue
        tier = str(src.get("source_tier") or "secondary").lower()
        tier_mult = _TIER_MULTIPLIER.get(tier, 1.0)
        aspect = get_source_aspect(src, required_aspects)
        text_parts = [str(src.get("title", ""))]
        for ch in chunks_by_sid.get(sid, [])[:5]:
            text_parts.append(str(ch.get("text", "")))
        src_terms = set(tokenize(" ".join(text_parts)))
        overlap = (len(query_terms & src_terms) / max(len(query_terms), 1)) if query_terms else 0.0
        chunk_bonus = 0.25 if chunks_by_sid.get(sid) else 0.0
        score = (overlap + chunk_bonus) * tier_mult
        scored.append((score, sid, tier, aspect))

    scored.sort(key=lambda row: (-row[0], row[1]))

    selected_sids: list[str] = []
    aspect_counts: dict[str, int] = {}
    low_count = 0
    distinct_aspects = {row[3] for row in scored if row[3]}
    enforce_aspect_cap = len(scored) >= 4 and len(distinct_aspects) > 1 and cap >= 4
    per_aspect_cap = max(1, math.floor(cap * aspect_share))

    for _, sid, tier, aspect in scored:
        if len(selected_sids) >= cap:
            break
        if tier == "low" and low_count >= low_cap:
            continue
        if enforce_aspect_cap and aspect_counts.get(aspect, 0) >= per_aspect_cap:
            continue
        selected_sids.append(sid)
        aspect_counts[aspect] = aspect_counts.get(aspect, 0) + 1
        if tier == "low":
            low_count += 1

    if len(selected_sids) < cap:
        selected_set = set(selected_sids)
        for _, sid, tier, _ in scored:
            if len(selected_sids) >= cap:
                break
            if sid in selected_set:
                continue
            if tier == "low" and low_count >= low_cap:
                continue
            selected_sids.append(sid)
            selected_set.add(sid)
            if tier == "low":
                low_count += 1

    keep_set = set(selected_sids)
    kept_sources = {sid: src for sid, src in sources.items() if sid in keep_set}
    kept_evidence = {
        cid: ch for cid, ch in evidence.items() if str(ch.get("source_id", "")) in keep_set
    }
    return kept_sources, kept_evidence
