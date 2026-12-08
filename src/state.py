"""Shared state schema for the Multi-Agent Research Assistant.

All agents read from and write to this state. Fields using `Annotated[list, operator.add]`
or custom merge reducers are safe for parallel agent execution — LangGraph merges results
automatically.
"""

from __future__ import annotations

import operator
import re
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Annotated, Any, Literal, TypedDict
from urllib.parse import parse_qsl, urlencode, urlparse, urlunparse

from langchain_core.messages import BaseMessage
from langgraph.graph.message import add_messages

SourceType = Literal["web", "arxiv", "edgar"]
SourceTier = Literal["primary", "secondary", "low"]

_TRACKING_PARAMS = {
    "utm_source",
    "utm_medium",
    "utm_campaign",
    "utm_term",
    "utm_content",
    "fbclid",
    "gclid",
    "mc_cid",
    "mc_eid",
}


# ── Helpers & Reducers ───────────────────────────────────────


def take_latest(left: Any, right: Any) -> Any:
    """Always take the newest value (right) over the old one (left)."""
    return right


def merge_dicts(
    left: dict[str, Any] | None,
    right: dict[str, Any] | None,
) -> dict[str, Any]:
    """Shallow-merge dictionaries preserving existing entries and adding new keys."""
    merged = dict(left or {})
    merged.update(right or {})
    return merged


def merge_any_true(left: bool | None, right: bool | None) -> bool:
    """Sticky boolean OR reducer: once degraded/true, stays true for the run."""
    return bool(left) or bool(right)


def empty_llm_stats() -> dict[str, Any]:
    """Return an initialized per-run LLM statistics dictionary."""
    return {
        "calls": 0,
        "attempts": 0,
        "retries": 0,
        "failures_by_status_code": {},
        "fallbacks_used": 0,
        "per_node_failures": {},
    }


def merge_llm_stats(
    left: dict[str, Any] | None,
    right: dict[str, Any] | None,
) -> dict[str, Any]:
    """Accumulate per-run LLM call, retry, fallback, and failure counters."""
    merged = empty_llm_stats()
    for src in (left, right):
        if not isinstance(src, dict):
            continue
        merged["calls"] += int(src.get("calls", 0) or 0)
        merged["attempts"] += int(src.get("attempts", 0) or 0)
        merged["retries"] += int(src.get("retries", 0) or 0)
        merged["fallbacks_used"] += int(src.get("fallbacks_used", 0) or 0)
        for code, count in (src.get("failures_by_status_code") or {}).items():
            key = str(code)
            merged["failures_by_status_code"][key] = (
                merged["failures_by_status_code"].get(key, 0) + int(count or 0)
            )
        for node_name, count in (src.get("per_node_failures") or {}).items():
            key = str(node_name)
            merged["per_node_failures"][key] = (
                merged["per_node_failures"].get(key, 0) + int(count or 0)
            )
    return merged


def merge_unique_strings(
    left: list[str] | None,
    right: list[str] | None,
) -> list[str]:
    """Accumulate unique strings preserving order (case-insensitive dedup)."""
    merged: list[str] = []
    seen: set[str] = set()
    for item in (*(left or ()), *(right or ())):
        text = str(item or "").strip()
        key = text.lower()
        if text and key not in seen:
            seen.add(key)
            merged.append(text)
    return merged


def extract_domain(url: str) -> str:
    """Return normalized lowercase host without leading ``www.``."""
    raw = (url or "").strip()
    if not raw:
        return ""
    host = urlparse(raw).netloc.lower().split(":")[0]
    return host[4:] if host.startswith("www.") else host


def _domain_matches(host: str, domains: list[str]) -> bool:
    return any(host == d or host.endswith(f".{d}") for d in domains)


def classify_source_tier(url: str, source_type: str = "web") -> SourceTier:
    """Classify a source into ``primary``, ``secondary``, or ``low`` quality tier."""
    st = (source_type or "web").lower()
    if st in ("arxiv", "edgar"):
        return "primary"

    from src.config import settings

    host = extract_domain(url)
    if not host:
        return "low"

    sq = settings.source_quality
    if _domain_matches(host, sq.primary_domains) or host.endswith((".gov", ".edu")):
        return "primary"
    if host.startswith("docs.") or "/docs" in (urlparse(url).path or "").lower():
        return "primary"
    if _domain_matches(host, sq.low_tier_domains):
        return "low"
    if _domain_matches(host, sq.secondary_domains):
        return "secondary"
    if "blog" in host or "/blog" in (urlparse(url).path or "").lower():
        return "low"
    return "secondary"


def describe_source_kind(url: str, source_type: str = "web") -> str:
    """Return an accurate human-readable source type description for Writer."""
    st = (source_type or "web").lower()
    if st == "arxiv":
        return "arXiv academic paper"
    if st == "edgar":
        return "SEC EDGAR filing"
    host = extract_domain(url)
    if host == "github.com":
        return "GitHub repository"
    if host in ("linkedin.com", "medium.com", "substack.com", "dev.to"):
        return f"social/blog post ({host})"
    if host.endswith((".gov", ".edu")) or host.startswith("docs."):
        return f"official/institutional source ({host})"
    if "blog" in host or "/blog" in (url or "").lower():
        return f"blog post ({host})"
    return f"web source ({host or 'unknown'})"


def normalize_url(url: str) -> str:
    """Normalize a URL for reliable source deduplication."""
    raw = (url or "").strip()
    if not raw:
        return ""
    parsed = urlparse(raw)
    scheme = (parsed.scheme or "https").lower()
    netloc = parsed.netloc.lower()
    if netloc.endswith(":80") and scheme == "http":
        netloc = netloc[:-3]
    elif netloc.endswith(":443") and scheme == "https":
        netloc = netloc[:-4]

    path = parsed.path.rstrip("/") if parsed.path not in ("", "/") else ""
    filtered_query = [
        (k, v) for k, v in parse_qsl(parsed.query, keep_blank_values=True)
        if k.lower() not in _TRACKING_PARAMS
    ]
    filtered_query.sort()
    query = urlencode(filtered_query)
    return urlunparse((scheme, netloc, path, "", query, ""))


_ARXIV_URL_RE = re.compile(r"arxiv\.org/(?:abs|pdf|html)/([0-9]{4}\.[0-9]{4,5})(?:v\d+)?", re.I)
_EDGAR_ACC_URL_RE = re.compile(r"sec\.gov/Archives/edgar/data/\d+/(\d{18})", re.I)


def _canonical_arxiv_id(raw_id: str) -> str:
    """Strip version suffix (e.g. 'v2') for canonical arXiv ID matching."""
    return re.sub(r"v\d+$", "", raw_id.strip().lower())


def _canonical_accession(raw_acc: str) -> str:
    """Strip hyphens from an SEC accession number for canonical matching."""
    return re.sub(r"[^0-9]", "", raw_acc.strip())


def normalize_source_key(source: dict[str, Any]) -> str:
    """Build a source-agnostic deduplication key across web, arXiv, and EDGAR."""
    source_type = (source.get("source_type") or "web").lower()
    metadata = source.get("metadata") or {}
    url = str(source.get("url", "") or "")

    if metadata.get("arxiv_id"):
        return f"arxiv:{_canonical_arxiv_id(str(metadata['arxiv_id']))}"
    arxiv_match = _ARXIV_URL_RE.search(url)
    if arxiv_match:
        return f"arxiv:{_canonical_arxiv_id(arxiv_match.group(1))}"

    if metadata.get("accession_number"):
        acc = _canonical_accession(str(metadata["accession_number"]))
        if acc:
            return f"edgar:{acc}"
    edgar_match = _EDGAR_ACC_URL_RE.search(url)
    if edgar_match:
        return f"edgar:{edgar_match.group(1)}"

    norm = normalize_url(url)
    if norm:
        return f"{source_type}:{norm}"
    return f"{source_type}:id:{source.get('source_id', '')}"


def _next_source_id(existing: dict[str, dict[str, Any]]) -> str:
    """Return the next unused sequential source ID (S1, S2, ...)."""
    max_num = 0
    for sid in existing:
        match = re.fullmatch(r"S(\d+)", str(sid))
        if match:
            max_num = max(max_num, int(match.group(1)))
    return f"S{max_num + 1}"


_PROVISIONAL_SID_RE = re.compile(r"^b\d+_S\d+$")
_PROVISIONAL_CID_RE = re.compile(r"^b\d+_S\d+-C\d+$")


def merge_sources(
    left: dict[str, dict[str, Any]] | None,
    right: dict[str, dict[str, Any]] | None,
) -> dict[str, dict[str, Any]]:
    """Merge source dicts from parallel branches with URL/ID deduplication.

    Preserves existing canonical source IDs in ``left``, allows provisional
    ``b<n>_S<m>`` IDs to survive fan-in until ``reconcile_citation_ids`` runs,
    and drops provisional keys once replaced by canonical ``S<m>`` entries.
    """
    merged: dict[str, dict[str, Any]] = {
        sid: dict(src) for sid, src in (left or {}).items() if isinstance(src, dict)
    }
    key_to_sid: dict[str, str] = {
        normalize_source_key(src): sid for sid, src in merged.items()
    }

    for incoming_sid, raw_src in (right or {}).items():
        if not isinstance(raw_src, dict):
            continue
        src = dict(raw_src)
        dedup_key = normalize_source_key(src)
        candidate_sid = str(src.get("source_id") or incoming_sid)

        if dedup_key in key_to_sid:
            existing_sid = key_to_sid[dedup_key]
            existing = merged[existing_sid]
            # Upgrade provisional branch ID -> canonical S<n> ID during reconciliation
            if _PROVISIONAL_SID_RE.match(existing_sid) and re.fullmatch(r"S\d+", candidate_sid):
                merged.pop(existing_sid, None)
                if existing.get("metadata"):
                    merged_meta = dict(existing.get("metadata") or {})
                    merged_meta.update(src.get("metadata") or {})
                    src["metadata"] = merged_meta
                src["source_id"] = candidate_sid
                merged[candidate_sid] = src
                key_to_sid[dedup_key] = candidate_sid
                continue

            if not existing.get("title") and src.get("title"):
                existing["title"] = src["title"]
            if existing.get("source_type") == "web" and src.get("source_type") in ("arxiv", "edgar"):
                existing["source_type"] = src["source_type"]
            if src.get("metadata"):
                merged_meta = dict(existing.get("metadata") or {})
                for k, v in src["metadata"].items():
                    merged_meta.setdefault(k, v)
                existing["metadata"] = merged_meta
            continue

        is_valid_sid = bool(
            re.fullmatch(r"S\d+", candidate_sid) or _PROVISIONAL_SID_RE.match(candidate_sid)
        )
        if not is_valid_sid or candidate_sid in merged:
            candidate_sid = _next_source_id(merged)

        src["source_id"] = candidate_sid
        merged[candidate_sid] = src
        key_to_sid[dedup_key] = candidate_sid

    return merged


def merge_evidence(
    left: dict[str, dict[str, Any]] | None,
    right: dict[str, dict[str, Any]] | None,
) -> dict[str, dict[str, Any]]:
    """Merge EvidenceChunk dicts from parallel branches without overwriting distinct chunks."""
    merged: dict[str, dict[str, Any]] = {
        cid: dict(chunk) for cid, chunk in (left or {}).items() if isinstance(chunk, dict)
    }
    seen_texts: dict[tuple[str, str], str] = {
        (str(c.get("source_id", "")), str(c.get("text", ""))): cid
        for cid, c in merged.items()
    }
    text_to_provisional_cids: dict[str, list[str]] = {}
    for cid, c in merged.items():
        if _PROVISIONAL_CID_RE.match(str(cid)):
            text_to_provisional_cids.setdefault(str(c.get("text", "")), []).append(cid)

    for incoming_cid, raw_chunk in (right or {}).items():
        if not isinstance(raw_chunk, dict):
            continue
        chunk = dict(raw_chunk)
        cid = str(chunk.get("chunk_id") or incoming_cid)
        text = str(chunk.get("text", ""))
        sig = (str(chunk.get("source_id", "")), text)

        # Upgrade provisional chunk ID -> canonical S<n>-C<m> during reconciliation
        if not _PROVISIONAL_CID_RE.match(cid) and text in text_to_provisional_cids:
            for prov_cid in text_to_provisional_cids.pop(text):
                old_chunk = merged.pop(prov_cid, None)
                if old_chunk:
                    seen_texts.pop((str(old_chunk.get("source_id", "")), text), None)

        if sig in seen_texts:
            continue

        if cid in merged:
            source_id = str(chunk.get("source_id") or cid.split("-")[0] or "S0")
            idx = 1
            while f"{source_id}-C{idx}" in merged:
                idx += 1
            cid = f"{source_id}-C{idx}"
            chunk["chunk_id"] = cid

        merged[cid] = chunk
        seen_texts[sig] = cid

    return merged


def reconcile_citation_ids(
    sources: dict[str, dict[str, Any]] | None,
    evidence: dict[str, dict[str, Any]] | None,
) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
    """Normalize branch-scoped source/chunk IDs to sequential S1, S2, ... and S1-C1, ...

    Called after parallel Send retrieval branches converge so every SourceDocument
    has a canonical ``S<n>`` ID and every EvidenceChunk points to its reconciled
    ``source_id`` and ``chunk_id``.
    """
    raw_sources = dict(sources or {})
    raw_evidence = dict(evidence or {})

    canonical_sources: dict[str, dict[str, Any]] = {}
    key_to_sid: dict[str, str] = {}
    old_to_new_sid: dict[str, str] = {}

    # Preserve already-canonical S<n> entries first in numeric order
    def _sort_key(item: tuple[str, dict[str, Any]]) -> tuple[int, int, str]:
        sid = str(item[0])
        m = re.fullmatch(r"S(\d+)", sid)
        return (0, int(m.group(1)), sid) if m else (1, 0, sid)

    for old_sid, raw_src in sorted(raw_sources.items(), key=_sort_key):
        if not isinstance(raw_src, dict):
            continue
        src = dict(raw_src)
        dedup_key = normalize_source_key(src)

        if dedup_key in key_to_sid:
            existing_sid = key_to_sid[dedup_key]
            existing = canonical_sources[existing_sid]
            # Prefer specialized metadata (arxiv/edgar) over plain web when deduplicating
            if existing.get("source_type") == "web" and src.get("source_type") in ("arxiv", "edgar"):
                src["source_id"] = existing_sid
                merged_meta = dict(existing.get("metadata") or {})
                merged_meta.update(src.get("metadata") or {})
                src["metadata"] = merged_meta
                canonical_sources[existing_sid] = src
            old_to_new_sid[old_sid] = existing_sid
            continue

        if re.fullmatch(r"S\d+", old_sid) and old_sid not in canonical_sources:
            new_sid = old_sid
        else:
            new_sid = _next_source_id(canonical_sources)

        src["source_id"] = new_sid
        canonical_sources[new_sid] = src
        key_to_sid[dedup_key] = new_sid
        old_to_new_sid[old_sid] = new_sid

    canonical_evidence: dict[str, dict[str, Any]] = {}
    chunks_per_source: dict[str, int] = {}
    seen_chunk_sigs: set[tuple[str, str]] = set()

    def _chunk_sort_key(item: tuple[str, dict[str, Any]]) -> tuple[str, int, str]:
        cid = str(item[0])
        c_match = re.search(r"-C(\d+)$", cid)
        return (
            str(item[1].get("source_id", "")),
            int(c_match.group(1)) if c_match else 999999,
            cid,
        )

    for old_cid, raw_chunk in sorted(raw_evidence.items(), key=_chunk_sort_key):
        if not isinstance(raw_chunk, dict):
            continue
        chunk = dict(raw_chunk)
        old_sid = str(chunk.get("source_id", ""))
        new_sid = old_to_new_sid.get(old_sid, old_sid)
        text = str(chunk.get("text", ""))
        sig = (new_sid, text)
        if sig in seen_chunk_sigs:
            continue
        seen_chunk_sigs.add(sig)

        chunks_per_source[new_sid] = chunks_per_source.get(new_sid, 0) + 1
        new_cid = f"{new_sid}-C{chunks_per_source[new_sid]}"
        while new_cid in canonical_evidence:
            chunks_per_source[new_sid] += 1
            new_cid = f"{new_sid}-C{chunks_per_source[new_sid]}"

        chunk["source_id"] = new_sid
        chunk["chunk_id"] = new_cid
        canonical_evidence[new_cid] = chunk

    return canonical_sources, canonical_evidence


# ── Data Models ──────────────────────────────────────────────


@dataclass
class SourceDocument:
    """Source-agnostic citation metadata for web, arXiv, or SEC EDGAR documents."""

    source_id: str
    source_type: SourceType = "web"
    title: str = ""
    url: str = ""
    retrieved_at: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )
    metadata: dict[str, Any] = field(default_factory=dict)
    source_tier: SourceTier | None = None

    def __post_init__(self) -> None:
        if self.source_tier is None:
            self.source_tier = classify_source_tier(self.url, self.source_type)

    def to_dict(self) -> dict[str, Any]:
        return {
            "source_id": self.source_id,
            "source_type": self.source_type,
            "source_tier": self.source_tier,
            "title": self.title,
            "url": self.url,
            "retrieved_at": self.retrieved_at,
            "metadata": self.metadata,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> SourceDocument:
        source_type = data.get("source_type", "web")
        url = data.get("url", "")
        return cls(
            source_id=data["source_id"],
            source_type=source_type,
            title=data.get("title", ""),
            url=url,
            retrieved_at=data.get(
                "retrieved_at", datetime.now(timezone.utc).isoformat()
            ),
            metadata=dict(data.get("metadata") or {}),
            source_tier=data.get("source_tier") or classify_source_tier(url, source_type),
        )


@dataclass
class EvidenceChunk:
    """A quotable, traceable chunk of text belonging to a SourceDocument."""

    chunk_id: str
    source_id: str
    text: str
    location: str | dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "chunk_id": self.chunk_id,
            "source_id": self.source_id,
            "text": self.text,
            "location": self.location,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> EvidenceChunk:
        return cls(
            chunk_id=data["chunk_id"],
            source_id=data["source_id"],
            text=data["text"],
            location=data.get("location"),
        )


@dataclass
class Claim:
    """An analytical claim linked to supporting EvidenceChunk IDs."""

    claim_id: str
    text: str
    cited_chunk_ids: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "claim_id": self.claim_id,
            "text": self.text,
            "cited_chunk_ids": list(self.cited_chunk_ids),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Claim:
        return cls(
            claim_id=data["claim_id"],
            text=data["text"],
            cited_chunk_ids=list(data.get("cited_chunk_ids") or []),
        )


@dataclass
class SearchResult:
    """A single search result from Tavily."""

    url: str
    title: str
    snippet: str
    score: float = 0.0
    source_id: str = ""

    def to_dict(self) -> dict:
        data = {"url": self.url, "title": self.title, "snippet": self.snippet, "score": self.score}
        if self.source_id:
            data["source_id"] = self.source_id
        return data

    @classmethod
    def from_dict(cls, data: dict) -> SearchResult:
        return cls(
            url=data["url"],
            title=data["title"],
            snippet=data["snippet"],
            score=data.get("score", 0.0),
            source_id=data.get("source_id", ""),
        )


@dataclass
class PageContent:
    """Scraped and summarized content from a web page."""

    url: str
    title: str
    raw_content: str
    summary: str
    word_count: int = 0
    extraction_method: str = "tavily"  # "tavily" or "httpx"
    source_id: str = ""

    def to_dict(self) -> dict:
        data = {
            "url": self.url,
            "title": self.title,
            "raw_content": self.raw_content,
            "summary": self.summary,
            "word_count": self.word_count,
            "extraction_method": self.extraction_method,
        }
        if self.source_id:
            data["source_id"] = self.source_id
        return data

    @classmethod
    def from_dict(cls, data: dict) -> PageContent:
        return cls(
            url=data["url"],
            title=data["title"],
            raw_content=data["raw_content"],
            summary=data["summary"],
            word_count=data.get("word_count", 0),
            extraction_method=data.get("extraction_method", "tavily"),
            source_id=data.get("source_id", ""),
        )


@dataclass
class Finding:
    """A single research finding with source and chunk attribution."""

    claim: str
    evidence: str
    source_url: str = ""
    confidence: float = 0.0  # 0.0 to 1.0
    cited_chunk_ids: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "claim": self.claim,
            "evidence": self.evidence,
            "source_url": self.source_url,
            "confidence": self.confidence,
            "cited_chunk_ids": list(self.cited_chunk_ids),
        }

    @classmethod
    def from_dict(cls, data: dict) -> Finding:
        return cls(
            claim=data["claim"],
            evidence=data["evidence"],
            source_url=data.get("source_url", ""),
            confidence=data.get("confidence", 0.0),
            cited_chunk_ids=list(data.get("cited_chunk_ids") or []),
        )


@dataclass
class AnalysisResult:
    """Structured analysis output from the Analyst agent."""

    key_findings: list[Finding] = field(default_factory=list)
    conflicts: list[str] = field(default_factory=list)
    structured_conflicts: list[dict[str, Any]] = field(default_factory=list)
    knowledge_gaps: list[str] = field(default_factory=list)
    follow_up_queries: list[str] = field(default_factory=list)
    needs_human_review: bool = False
    review_reason: str = ""
    claims: list[Claim] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "key_findings": [f.to_dict() for f in self.key_findings],
            "conflicts": self.conflicts,
            "structured_conflicts": self.structured_conflicts,
            "knowledge_gaps": self.knowledge_gaps,
            "follow_up_queries": self.follow_up_queries,
            "needs_human_review": self.needs_human_review,
            "review_reason": self.review_reason,
            "claims": [c.to_dict() for c in self.claims],
        }

    @classmethod
    def from_dict(cls, data: dict) -> AnalysisResult:
        return cls(
            key_findings=[Finding.from_dict(f) for f in data.get("key_findings", [])],
            conflicts=data.get("conflicts", []),
            structured_conflicts=list(data.get("structured_conflicts") or []),
            knowledge_gaps=data.get("knowledge_gaps", []),
            follow_up_queries=data.get("follow_up_queries", []),
            needs_human_review=bool(data.get("needs_human_review", False)),
            review_reason=data.get("review_reason", ""),
            claims=[Claim.from_dict(c) for c in data.get("claims", [])],
        )


# ── Shared Research State ────────────────────────────────────


class ResearchState(TypedDict, total=False):
    """The shared state that all agents read from and write to.

    Fields annotated with `operator.add` or merge reducers support parallel writes —
    when multiple agents run simultaneously via LangGraph's Send API,
    their outputs are merged instead of overwritten.
    """

    # ── Input ────────────────────────────────────────────────
    query: str  # The user's research question
    needs_clarification: Annotated[bool, take_latest]
    clarification_question: Annotated[str, take_latest]

    # ── Search & citation sources ────────────────────────────
    search_queries: list[str]  # Sub-queries generated by the supervisor
    forced_sources: list[SourceType] | None  # Optional forced source override
    source_plan: Annotated[list[dict], take_latest]  # Per-query source routing plan
    search_results: Annotated[list[dict], operator.add]  # Search results (serialized)
    sources: Annotated[dict[str, dict], merge_sources]  # SourceDocument dicts keyed by source_id
    evidence: Annotated[dict[str, dict], merge_evidence]  # EvidenceChunk dicts keyed by chunk_id

    # ── Content extraction phase ─────────────────────────────
    scraped_content: Annotated[list[dict], operator.add]  # Extracted page content (serialized)

    # ── Analysis phase ───────────────────────────────────────
    analysis: dict | None  # Structured analysis (serialized AnalysisResult)
    claims: Annotated[list[dict], operator.add]  # Structured Claim dicts
    critique: Annotated[str, take_latest]  # Latest critique summary
    limitations_log: Annotated[list[dict], take_latest]  # Deduplicated gap log

    # ── Output & revision loop ───────────────────────────────
    report: str  # Final markdown report
    draft_version: Annotated[int, take_latest]
    critique_history: Annotated[list[dict], operator.add]
    revision_count: Annotated[int, take_latest]
    max_revisions: Annotated[int, take_latest]
    citation_support_rate: Annotated[float, take_latest]
    citation_coverage: Annotated[float, take_latest]

    # ── Loop tracking & quality diagnostics ──────────────────
    required_aspects: Annotated[list[str], take_latest]
    query_aspect_map: Annotated[dict[str, str], merge_dicts]
    attempted_queries: Annotated[list[str], merge_unique_strings]
    attempted_gaps: Annotated[list[dict], take_latest]
    iteration_stats: Annotated[list[dict], operator.add]
    loop_exit_reason: Annotated[str, take_latest]
    evidence_depth_log: Annotated[dict[str, Any], take_latest]
    retrieval_stats: Annotated[dict[str, Any], take_latest]
    citation_map: Annotated[dict[str, int], take_latest]

    # ── Conversation & control flow ──────────────────────────
    messages: Annotated[list[BaseMessage], add_messages]  # LLM conversation history
    human_feedback: str | None  # Input from HITL interrupt
    status: Annotated[str, take_latest]  # Current pipeline stage
    errors: Annotated[list[str], operator.add]  # Error log for debugging
    degraded: Annotated[bool, merge_any_true]  # True if Analyst/Critic failed or run degraded
    degraded_reasons: Annotated[list[str], merge_unique_strings]
    llm_stats: Annotated[dict[str, Any], merge_llm_stats]

    # ── Routing (set by supervisor, read by graph edges) ────
    next: Annotated[str, take_latest]  # Next node to route to

    # ── Metadata ─────────────────────────────────────────────
    iteration: int  # Current research iteration (for loops)
    max_iterations: int  # Maximum allowed iterations


# ── Helper to create initial state ───────────────────────────


def create_initial_state(
    query: str,
    max_iterations: int | None = None,
    max_revisions: int | None = None,
    forced_sources: list[SourceType] | None = None,
) -> ResearchState:
    """Create a fresh ResearchState for a new research query."""
    from src.config import settings

    resolved_max_revisions = (
        settings.research.max_revisions if max_revisions is None else max_revisions
    )
    resolved_max_iterations = (
        settings.research.max_research_iterations if max_iterations is None else max_iterations
    )
    return ResearchState(
        query=query,
        needs_clarification=False,
        clarification_question="",
        search_queries=[],
        forced_sources=list(forced_sources) if forced_sources else None,
        source_plan=[],
        search_results=[],
        sources={},
        evidence={},
        scraped_content=[],
        analysis=None,
        claims=[],
        report="",
        draft_version=0,
        critique_history=[],
        revision_count=0,
        max_revisions=resolved_max_revisions,
        citation_support_rate=0.0,
        citation_coverage=0.0,
        required_aspects=[],
        query_aspect_map={},
        attempted_queries=[],
        attempted_gaps=[],
        iteration_stats=[],
        loop_exit_reason="",
        evidence_depth_log={},
        retrieval_stats={},
        citation_map={},
        messages=[],
        human_feedback=None,
        status="initialized",
        errors=[],
        degraded=False,
        degraded_reasons=[],
        llm_stats=empty_llm_stats(),
        iteration=0,
        max_iterations=resolved_max_iterations,
        limitations_log=[],
    )
