"""Writer agent — generates and revises structured markdown research reports.

Consumes ``analysis``, ``sources``, ``evidence``, and ``scraped_content`` from
state and uses Gemini Flash to produce a report with verifiable inline source
citations (``[S1]`` or ``[S1-C2]``). Post-processes every draft to:
- Validate citations against ``state["sources"]``
- Build the ``## References`` section deterministically by ``source_type``
- Enforce ``Conflicting Views`` domain-diversity wording (<2 independent domains)
- Reconcile ``Limitations & Gaps`` against the report body & ``attempted_gaps``
"""

from __future__ import annotations

import logging
import re
from typing import Any

from langchain_google_genai import ChatGoogleGenerativeAI

from src.agents.gap_checker import (
    _is_near_duplicate_gap,
    is_gap_covered_by_evidence,
)
from src.config import settings
from src.state import (
    AnalysisResult,
    EvidenceChunk,
    PageContent,
    ResearchState,
    SourceDocument,
    describe_source_kind,
    extract_domain,
)
from src.utils.cache import get_cache
from src.utils.chunk_ranker import (
    log_evidence_depth,
    select_relevant_chunk_ids,
    tokenize,
)
from src.utils.llm import LLMCallError, build_chat_model, invoke_llm, track_llm_node

logger = logging.getLogger(__name__)

_CITATION_BRACKET_RE = re.compile(r"\[([^\[\]\n()]+)\](?!\()")
_SINGLE_CITATION_RE = re.compile(r"^(S\d+)(?:-C(\d+))?$")
_SUSPICIOUS_SOURCE_TAG_RE = re.compile(r"^S[0-9A-Za-z_-]+$")
_REFERENCES_HEADING_RE = re.compile(
    r"(?im)^\s*#{1,3}\s+(?:references|sources)\s*$.*\Z",
    re.DOTALL,
)
_CONFLICTING_VIEWS_RE = re.compile(
    r"(?ims)(^##\s+Conflicting Views\s*\n)(.*?)(?=^##\s+|\Z)"
)
_LIMITATIONS_SECTION_RE = re.compile(
    r"(?ims)(^##\s+Limitations\s*&\s*Gaps\s*\n)(.*?)(?=^##\s+|\Z)"
)

_REPORT_PROMPT = """\
You are a professional research writer. Using the structured analysis and
verified evidence below, write a comprehensive markdown research report.

Research query: {query}

--- REQUIRED ASPECTS (MUST cover every listed aspect or state explicitly in Limitations & Gaps why it could not be covered) ---
{required_aspects_text}
--- END REQUIRED ASPECTS ---

--- ANALYSIS ---
Key Findings:
{findings_text}

Conflicting Views:
{conflicts_text}

Limitations Log:
{limitations_text}
--- END ANALYSIS ---

--- VERIFIED EVIDENCE CHUNKS ---
{evidence_text}
--- END EVIDENCE ---

--- AVAILABLE SOURCE IDS ---
{sources_text}
--- END SOURCES ---

Write the report with EXACTLY these sections (do NOT write a References or Sources section — it will be appended automatically):

# Research Report: {query}

## Executive Summary
A 2-3 paragraph overview of the key findings and conclusions.
CRITICAL RULE: The VERY FIRST paragraph MUST directly and concisely answer the user's research question by synthesizing the main comparison/trade-offs across the core subjects. Do NOT open with a narrow tangent, single-study anecdote, or isolated attack statistic.

## Key Findings
Detailed discussion of each finding (cover every REQUIRED ASPECT explicitly, citing empirical primary sources for accuracy claims).
Each finding should be a subsection (### heading) with supporting evidence.

## Detailed Analysis
Deeper exploration of the topic, synthesising information across sources with balanced trade-offs (never state a safety or performance benefit of one approach without noting its counterpart risk when present in the evidence).

## Conflicting Views
Discussion of contradictions ONLY where two distinct sources make conflicting claims on the same question.
If no valid two-source contradictions exist (and >=2 independent source domains were reviewed), explicitly write "No direct contradictions found across the reviewed sources."
If fewer than 2 independent source domains were compared, explicitly state that contradictions could not be assessed due to limited source diversity.

## Limitations & Gaps
Format this section using exactly these two sub-categories based ONLY on unresolved items from the Limitations Log (never list any gap in both categories or twice):
### Searched but Not Found
List gaps that were searched for but no sources contained the information.
### Not Attempted
List gaps that genuinely require primary research or were out of scope.

Strict Citation & Quality Rules:
- Cite ONLY using exact source or chunk IDs in square brackets, such as [S1] or [S1-C2].
- NEVER invent citations, URLs, or numeric citations like [1].
- Every factual sentence MUST include at least one citation from AVAILABLE SOURCE IDS / VERIFIED EVIDENCE CHUNKS.
- Only cite sources whose scope fits the claim (do NOT cite a narrow single-domain case study to back a broad universal claim).
- If a claim has no supporting evidence chunk, omit the claim or explicitly mark it [Unsupported].
- When citing an SEC EDGAR filing, ALWAYS include its filing year in the sentence (e.g., "In its 2025 Form 10-K [S1-C2]...").
- Describe every source accurately according to AVAILABLE SOURCE IDS (never describe a GitHub repo or personal blog as an institution or peer-reviewed study).
- Prefer primary sources (arXiv papers, SEC filings, official docs) over low-tier blog summaries.
- ENFORCE "SHOW DON'T TELL": state exact numbers, facts, and outcomes from the evidence.
- BANNED PHRASES: Do NOT use filler phrases such as "represents a complex, multi-systemic challenge", "is characterized by a tension between", "sheds light on", "delves into", or "is a multifaceted issue".
- Target 800-1500 words.

Write the full report body now:"""

_REVISION_PROMPT = """\
You are a professional research writer revising a draft report based on
feedback from the Research Critic.

Research query: {query}

--- PREVIOUS DRAFT ---
{previous_draft}
--- END PREVIOUS DRAFT ---

--- CRITIC ISSUES TO FIX ---
{issues_text}
--- END CRITIC ISSUES ---

--- CITED & RELEVANT EVIDENCE CHUNKS ---
{evidence_text}
--- END EVIDENCE ---

--- AVAILABLE SOURCE IDS ---
{sources_text}
--- END SOURCES ---

Instructions:
- Fix ONLY the issues flagged by the Critic above. Do NOT rewrite accurate sections from scratch.
- Ensure every factual sentence/paragraph has valid [Sx] or [Sx-Cy] citations, remove any unsupported figures or off-topic sections, and include filing years when citing EDGAR filings.
- If a flagged claim cannot be supported by the evidence above, remove it or mark it [Unsupported].
- Do NOT include a References or Sources section at the end; it is generated automatically in code.

Write the revised report body now:"""


# ── Helpers ──────────────────────────────────────────────────


def _build_llm(model: str | None = None) -> ChatGoogleGenerativeAI:
    """Create a Gemini Flash LLM instance from settings."""
    return build_chat_model(model=model)


def strip_references_section(draft: str) -> str:
    """Remove any trailing References/Sources section generated by an LLM."""
    return _REFERENCES_HEADING_RE.sub("", draft or "").rstrip()


def validate_and_format_citations(
    draft: str,
    sources: dict[str, dict],
    evidence: dict[str, dict] | None = None,
) -> tuple[str, list[str], list[str]]:
    """Validate every citation tag in ``draft`` against ``sources`` and ``evidence``."""
    valid_sources = set(sources.keys())
    valid_evidence = set((evidence or {}).keys())
    cited_sources_ordered: list[str] = []
    seen_sources: set[str] = set()
    invalid_citations: list[str] = []

    def _replace_bracket(match: re.Match[str]) -> str:
        inner = match.group(1).strip()
        parts = [p.strip() for p in inner.split(",") if p.strip()]
        if not parts:
            return match.group(0)

        if not any(_SUSPICIOUS_SOURCE_TAG_RE.match(p) for p in parts):
            return match.group(0)

        kept: list[str] = []
        for token in parts:
            m = _SINGLE_CITATION_RE.match(token)
            if not m:
                invalid_citations.append(token)
                continue

            sid = m.group(1)
            is_chunk = m.group(2) is not None

            if sid not in valid_sources:
                invalid_citations.append(token)
                continue

            if is_chunk and valid_evidence and token not in valid_evidence:
                invalid_citations.append(token)
                continue

            kept.append(token)
            if sid not in seen_sources:
                seen_sources.add(sid)
                cited_sources_ordered.append(sid)

        if not kept:
            return ""
        return f"[{', '.join(kept)}]"

    cleaned = _CITATION_BRACKET_RE.sub(_replace_bracket, draft)
    cleaned = re.sub(r"[ \t]+([.,;:!?])", r"\1", cleaned)
    cleaned = re.sub(r"[ \t]{2,}", " ", cleaned)
    return cleaned.strip(), cited_sources_ordered, invalid_citations


def _format_arxiv_authors(authors: list[str] | str | None) -> str:
    if not authors:
        return "Unknown Authors"
    if isinstance(authors, str):
        return authors
    cleaned = [str(a).strip() for a in authors if str(a).strip()]
    if not cleaned:
        return "Unknown Authors"
    if len(cleaned) == 1:
        return cleaned[0]
    if len(cleaned) <= 3:
        return ", ".join(cleaned)
    return f"{cleaned[0]} et al."


def _format_reference_line(label: str, src: SourceDocument) -> str:
    """Format a single reference entry line for either ``S<n>`` or numeric ``1`` labels."""
    title = src.title.strip() or src.url or label
    meta = src.metadata or {}
    if src.source_type == "arxiv":
        authors_str = _format_arxiv_authors(meta.get("authors"))
        published = str(meta.get("published") or "")
        year_match = re.search(r"(\d{4})", published)
        year = year_match.group(1) if year_match else "n.d."
        arxiv_id = str(meta.get("arxiv_id") or "").strip()
        id_part = f"arXiv:{arxiv_id}." if arxiv_id else ""
        url_part = f" {src.url}" if src.url else ""
        return f"- [{label}] {authors_str} ({year}). {title}. {id_part}{url_part}".rstrip()
    if src.source_type == "edgar":
        company = str(meta.get("company") or title).strip()
        form_type = str(meta.get("form_type") or "Filing").strip()
        filing_date = str(meta.get("filing_date") or "n.d.").strip()
        acc_no = str(meta.get("accession_number") or "N/A").strip()
        url_part = f" {src.url}" if src.url else ""
        return (
            f"- [{label}] {company}, Form {form_type}, filed {filing_date}, "
            f"Accession {acc_no}.{url_part}".rstrip()
        )
    if src.url:
        return f"- [{label}] {title}. {src.url}"
    return f"- [{label}] {title}"


def build_references_section(
    cited_source_ids: list[str],
    sources: dict[str, dict],
    *,
    citation_map: dict[str, int] | None = None,
) -> str:
    """Build the ``## References`` section deterministically from ``state.sources``."""
    lines = ["## References", ""]
    entries_added = 0

    for sid in cited_source_ids:
        raw_src = sources.get(sid)
        if not raw_src:
            continue
        src = SourceDocument.from_dict(raw_src)
        label = str(citation_map[sid]) if citation_map and sid in citation_map else sid
        lines.append(_format_reference_line(label, src))
        entries_added += 1

    if entries_added == 0:
        lines.append("_No verified sources cited._")

    return "\n".join(lines)


def renumber_citations(
    report: str,
    sources: dict[str, dict],
) -> tuple[str, dict[str, int]]:
    """Renumber ``[Sx]``/``[Sx-Cy]`` citations to ``[1]``, ``[2]``, ... by first appearance.

    Maps each sequential number back to its internal source ID in ``citation_map``
    (e.g. ``{"S7": 1, "S2": 2}``) and rebuilds ``## References`` in appearance order.
    """
    body = strip_references_section(report)
    citation_map: dict[str, int] = {}
    ordered_sids: list[str] = []

    def _replace_with_numbers(match: re.Match[str]) -> str:
        inner = match.group(1).strip()
        parts = [p.strip() for p in inner.split(",") if p.strip()]
        if not parts:
            return match.group(0)
        if not any(_SINGLE_CITATION_RE.match(p) for p in parts):
            return match.group(0)

        nums: list[str] = []
        seen_local: set[int] = set()
        for token in parts:
            m = _SINGLE_CITATION_RE.match(token)
            if not m:
                continue
            sid = m.group(1)
            if sid not in citation_map:
                citation_map[sid] = len(ordered_sids) + 1
                ordered_sids.append(sid)
            num = citation_map[sid]
            if num not in seen_local:
                seen_local.add(num)
                nums.append(str(num))

        if not nums:
            return match.group(0)
        return f"[{', '.join(nums)}]"

    renumbered_body = _CITATION_BRACKET_RE.sub(_replace_with_numbers, body)
    references = build_references_section(
        ordered_sids,
        sources,
        citation_map=citation_map,
    )
    final_text = f"{renumbered_body.strip()}\n\n{references}".strip()
    return final_text, citation_map


def count_independent_domains(
    cited_source_ids: list[str],
    sources: dict[str, dict],
) -> int:
    """Count distinct independent source domains/authorities across cited sources."""
    independent: set[str] = set()
    for sid in cited_source_ids:
        src = sources.get(sid)
        if not src:
            continue
        st = str(src.get("source_type") or "web").lower()
        meta = src.get("metadata") or {}
        if st == "arxiv":
            independent.add(f"arxiv:{meta.get('arxiv_id') or sid}")
        elif st == "edgar":
            independent.add(f"edgar:{meta.get('cik') or meta.get('company') or sid}")
        else:
            dom = extract_domain(src.get("url", ""))
            independent.add(f"web:{dom or sid}")
    return len(independent)


def enforce_conflicting_views_rule(
    body: str,
    cited_source_ids: list[str],
    sources: dict[str, dict],
) -> str:
    """Prevent claiming 'no contradictions' when fewer than 2 independent domains are cited."""
    domain_count = count_independent_domains(cited_source_ids, sources)
    if domain_count >= 2:
        return body

    match = _CONFLICTING_VIEWS_RE.search(body)
    if not match:
        return body

    content = match.group(2).strip()
    no_conflict_claims = re.search(
        r"\b(?:no\s+(?:direct|major|significant)?\s*(?:contradictions?|conflicts?)|largely\s+consistent)\b",
        content,
        re.I,
    )
    if no_conflict_claims or not content:
        replacement_text = (
            "Contradictions could not be assessed because fewer than two independent "
            "source domains were cited in this report.\n\n"
        )
        return body[: match.start(2)] + replacement_text + body[match.end(2) :]
    return body


def _body_without_limitations(body: str) -> str:
    """Return report prose excluding Limitations & Gaps and References."""
    no_lim = _LIMITATIONS_SECTION_RE.sub("", body)
    return strip_references_section(no_lim)


def _gap_answered_in_body(gap: str, report_prose: str) -> bool:
    """Check whether ``gap``'s core topic is already answered in cited report prose."""
    gap_tokens = set(tokenize(gap)) - {
        "specific",
        "quantitative",
        "missing",
        "detailed",
        "details",
        "comparative",
        "analysis",
        "information",
        "considerations",
        "overhead",
        "complexity",
    }
    if len(gap_tokens) < 2:
        gap_tokens = set(tokenize(gap))
    if not gap_tokens:
        return False

    for line in report_prose.splitlines():
        line_str = line.strip()
        if not line_str or line_str.startswith("#"):
            continue
        if not re.search(r"\[S\d+", line_str):
            continue
        line_tokens = set(tokenize(line_str))
        if len(gap_tokens & line_tokens) / len(gap_tokens) >= 0.5:
            return True
    return False


def _parse_limitations_bullets(section_text: str) -> tuple[list[str], list[str]]:
    """Extract bullets under Searched but Not Found and Not Attempted."""
    searched_not_found: list[str] = []
    not_attempted: list[str] = []
    bucket: list[str] | None = None

    for line in section_text.splitlines():
        s = line.strip()
        if re.match(r"^###\s+searched\s+but\s+not\s+found", s, re.I):
            bucket = searched_not_found
            continue
        if re.match(r"^###\s+not\s+attempted", s, re.I):
            bucket = not_attempted
            continue
        if s.startswith(("- ", "* ", "• ")):
            item = s[2:].strip()
            if item and bucket is not None:
                bucket.append(item)
    return searched_not_found, not_attempted


def reconcile_limitations_section(
    body: str,
    evidence: dict[str, dict] | None = None,
    attempted_gaps: list[dict[str, Any]] | None = None,
    similarity_threshold: float | None = None,
) -> str:
    """Reconcile Limitations & Gaps so it never contradicts the body or duplicates gaps.

    - Removes any gap answered with cited evidence in the report body (or in ``evidence``)
    - Places ``unresolved_after_search`` gaps ONLY in ``### Searched but Not Found``
    - Places never-searched ``open`` gaps ONLY in ``### Not Attempted``
    - Deduplicates near-duplicate items across and within both lists
    """
    match = _LIMITATIONS_SECTION_RE.search(body)
    prose = _body_without_limitations(body)
    threshold = (
        similarity_threshold
        if similarity_threshold is not None
        else settings.research.gap_similarity_threshold
    )
    evidence = evidence or {}

    searched_pool: list[str] = []
    not_attempted_pool: list[str] = []

    if attempted_gaps:
        for g in attempted_gaps:
            st = g.get("status")
            text = str(g.get("gap", "")).strip()
            if not text or st == "resolved":
                continue
            if st == "unresolved_after_search":
                searched_pool.append(text)
            elif st == "open" and not g.get("searched"):
                not_attempted_pool.append(text)
    elif match:
        searched_pool, not_attempted_pool = _parse_limitations_bullets(match.group(2))

    if not match and not searched_pool and not not_attempted_pool:
        return body

    def _filter_and_dedup(items: list[str], already_used: list[str]) -> list[str]:
        kept: list[str] = []
        for item in items:
            if _gap_answered_in_body(item, prose):
                continue
            if evidence and is_gap_covered_by_evidence(item, evidence):
                continue
            if any(_is_near_duplicate_gap(item, prev, threshold) for prev in already_used):
                continue
            if any(_is_near_duplicate_gap(item, prev, threshold) for prev in kept):
                continue
            kept.append(item)
            already_used.append(item)
        return kept

    used_all: list[str] = []
    clean_searched = _filter_and_dedup(searched_pool, used_all)
    clean_not_attempted = _filter_and_dedup(not_attempted_pool, used_all)

    lines = ["### Searched but Not Found", ""]
    if clean_searched:
        lines.extend(f"- {item}" for item in clean_searched)
    else:
        lines.append("- None.")
    lines.extend(["", "### Not Attempted", ""])
    if clean_not_attempted:
        lines.extend(f"- {item}" for item in clean_not_attempted)
    else:
        lines.append("- None.")
    rebuilt = "\n".join(lines) + "\n\n"

    if match:
        return body[: match.start(2)] + rebuilt + body[match.end(2) :]
    return body


def finalize_report(
    draft: str,
    sources: dict[str, dict],
    evidence: dict[str, dict] | None = None,
    attempted_gaps: list[dict[str, Any]] | None = None,
    *,
    renumber: bool = False,
) -> tuple[str, dict[str, Any]]:
    """Strip LLM references, validate citations, reconcile gaps/conflicts, and append References."""
    body = strip_references_section(draft)
    cleaned_body, cited_source_ids, invalid_citations = validate_and_format_citations(
        body, sources=sources, evidence=evidence
    )
    if invalid_citations:
        logger.warning("writer: stripped unknown citations: %s", invalid_citations)

    cleaned_body = enforce_conflicting_views_rule(cleaned_body, cited_source_ids, sources)
    cleaned_body = reconcile_limitations_section(
        cleaned_body, evidence=evidence, attempted_gaps=attempted_gaps
    )

    # Log retrieved vs cited sources
    cited_set = set(cited_source_ids)
    uncited_reasons: dict[str, str] = {}
    for sid, src in sources.items():
        if sid not in cited_set:
            if src.get("source_tier") == "low":
                uncited_reasons[sid] = "low_tier_deprioritized"
            elif not any(c.get("source_id") == sid for c in (evidence or {}).values()):
                uncited_reasons[sid] = "extraction_failed_or_empty"
            else:
                uncited_reasons[sid] = "writer_ignored_or_low_relevance"
    retrieval_stats = {
        "retrieved_sources": len(sources),
        "cited_sources": len(cited_source_ids),
        "uncited_sources": len(uncited_reasons),
    }
    logger.info(
        "writer: retrieval efficiency — retrieved=%d, cited=%d, uncited=%s",
        len(sources),
        len(cited_source_ids),
        uncited_reasons,
    )

    references = build_references_section(cited_source_ids, sources)
    final_report = f"{cleaned_body}\n\n{references}".strip()
    citation_map: dict[str, int] = {}
    if renumber:
        final_report, citation_map = renumber_citations(final_report, sources)

    meta = {
        "cited_source_ids": cited_source_ids,
        "invalid_citations": invalid_citations,
        "uncited_sources": uncited_reasons,
        "retrieval_stats": retrieval_stats,
        "citation_map": citation_map,
    }
    return final_report, meta


def _format_findings(analysis: AnalysisResult, pages: list[PageContent]) -> str:
    """Format key findings with cited chunk IDs for the prompt."""
    parts: list[str] = []
    for f in analysis.key_findings:
        if f.cited_chunk_ids:
            cite_str = ", ".join(f"[{cid}]" for cid in f.cited_chunk_ids)
        elif f.source_url:
            cite_str = f"[{f.source_url}]"
        else:
            cite_str = "[Unsupported]"
        parts.append(
            f"- {cite_str} {f.claim}\n"
            f"  Evidence: {f.evidence}\n"
            f"  Confidence: {f.confidence:.0%}"
        )
    return "\n".join(parts) if parts else "No key findings available."


def _format_sources_and_evidence(
    sources: dict[str, dict],
    evidence: dict[str, dict],
    pages: list[PageContent],
    query: str = "",
    subquestions: list[str] | None = None,
    max_chunks: int | None = None,
) -> tuple[str, str]:
    """Format available sources (with tier, kind, year) and relevance-ranked chunks."""
    budget = max_chunks if max_chunks is not None else settings.research.writer_max_chunks
    if sources:
        src_lines = []
        for sid in sorted(sources.keys(), key=lambda s: int(s[1:]) if s[1:].isdigit() else 9999):
            s = sources[sid]
            st = s.get("source_type", "web")
            tier = s.get("source_tier", "secondary")
            kind = describe_source_kind(s.get("url", ""), st)
            meta = s.get("metadata") or {}
            extra = ""
            if st == "edgar" and meta.get("filing_date"):
                extra = f" | filed {meta['filing_date']}"
            elif st == "arxiv" and meta.get("published"):
                extra = f" | {str(meta['published'])[:4]}"
            src_lines.append(
                f"[{sid}] ({tier} | {kind}{extra}) {s.get('title') or s.get('url', '')}"
            )
        sources_text = "\n".join(src_lines)
    else:
        sources_text = "\n".join(
            f"[S{i}] (secondary | web) {p.title} ({p.url})" for i, p in enumerate(pages, 1)
        )

    if evidence:
        selected_cids = select_relevant_chunk_ids(
            query=query,
            evidence=evidence,
            sources=sources,
            subquestions=subquestions,
            max_chunks=budget,
        )
        log_evidence_depth("writer", sources, evidence, selected_cids, logger)
        chunk_lines = []
        for cid in selected_cids:
            c = EvidenceChunk.from_dict(evidence[cid])
            src = sources.get(c.source_id) or {}
            src_type = src.get("source_type", "web")
            tier = src.get("source_tier", "secondary")
            loc = f", {c.location}" if c.location else ""
            chunk_lines.append(f"[{c.chunk_id}] ({src_type}/{tier} | from {c.source_id}{loc}): {c.text}")
        evidence_text = "\n\n".join(chunk_lines)
    else:
        evidence_text = "\n\n".join(
            f"[S{i}-C1] (web): {p.title}: {p.summary[:400]}" for i, p in enumerate(pages, 1)
        )

    return sources_text or "None", evidence_text or "None"


def _format_critique_issues(critique_history: list[dict]) -> str:
    """Format the latest Critic issues list for revision mode."""
    if not critique_history:
        return "No specific issues recorded."
    latest = critique_history[-1]
    issues = latest.get("issues") or []
    if not issues:
        return f"Overall score: {latest.get('overall_score', '?')}/10 — tighten claims, coverage, and citations."
    lines = []
    for idx, issue in enumerate(issues, 1):
        lines.append(
            f"{idx}. [{issue.get('type', 'issue')}] Location: {issue.get('location', 'N/A')}\n"
            f"   Problem: {issue.get('explanation', '')}\n"
            f"   Suggested fix: {issue.get('suggested_fix', '')}"
        )
    return "\n".join(lines)


# ── Main Node Function ───────────────────────────────────────


async def writer(state: ResearchState) -> dict[str, Any]:
    """Generate or revise a structured markdown report with verified citations."""
    analysis_dict = state.get("analysis")
    raw_pages = state.get("scraped_content", [])
    sources = dict(state.get("sources") or {})
    evidence = dict(state.get("evidence") or {})
    query = state.get("query", "")
    draft_version = state.get("draft_version", 0)
    critique_history = list(state.get("critique_history") or [])
    revision_count = state.get("revision_count", 0)
    existing_report = state.get("report", "")
    attempted_gaps = list(state.get("attempted_gaps") or [])

    if not analysis_dict:
        logger.warning("writer called with no analysis")
        return {
            "report": "",
            "errors": ["writer: no analysis available to write from"],
            "status": "report_complete",
        }

    analysis = AnalysisResult.from_dict(analysis_dict)
    pages = [PageContent.from_dict(p) for p in raw_pages]
    is_revision = bool(draft_version >= 1 and critique_history and existing_report)

    sources_text, evidence_text = _format_sources_and_evidence(
        sources,
        evidence,
        pages,
        query=query,
        subquestions=state.get("search_queries"),
    )

    cache = get_cache(
        db_path=settings.cache.db_path,
        search_ttl_hours=settings.cache.search_ttl_hours,
        page_ttl_hours=settings.cache.page_ttl_hours,
        llm_ttl_hours=settings.cache.llm_ttl_hours,
        arxiv_ttl_hours=settings.cache.arxiv_ttl_hours,
        edgar_ttl_hours=settings.cache.edgar_ttl_hours,
    )

    page_urls_key = "|".join(sorted(sources.keys())) if sources else "|".join(
        sorted(p.url for p in pages)
    )
    cache_key = f"report:v3:{query}:{page_urls_key}:{len(evidence)}"

    prior_failures = (state.get("llm_stats") or {}).get("per_node_failures") or {}
    prior_degraded = bool(state.get("degraded")) or bool(
        prior_failures.get("analyst") or prior_failures.get("critic")
    )
    degraded_reasons = list(state.get("degraded_reasons") or [])
    if prior_failures.get("analyst") and not any("analyst" in r.lower() for r in degraded_reasons):
        degraded_reasons.append("Report built after Analyst LLM failure")
    if prior_failures.get("critic") and not any("critic" in r.lower() for r in degraded_reasons):
        degraded_reasons.append("Report built after Critic LLM failure")

    if not is_revision:
        cached = await cache.get("llm", cache_key)
        if cached is not None:
            logger.info("writer: returning cached report")
            final_report, final_meta = finalize_report(
                cached.get("report", ""),
                sources=sources,
                evidence=evidence,
                attempted_gaps=attempted_gaps,
            )
            return {
                "report": final_report,
                "draft_version": draft_version + 1,
                "revision_count": revision_count,
                "retrieval_stats": final_meta["retrieval_stats"],
                "degraded": prior_degraded,
                "degraded_reasons": degraded_reasons,
                "status": "degraded" if prior_degraded else "report_complete",
                "errors": [],
            }

    if is_revision:
        logger.info(
            "writer: revising draft v%d (revision %d)", draft_version, revision_count + 1
        )
        previous_body = strip_references_section(existing_report)
        issues_text = _format_critique_issues(critique_history)
        prompt = _REVISION_PROMPT.format(
            query=query,
            previous_draft=previous_body,
            issues_text=issues_text,
            evidence_text=evidence_text,
            sources_text=sources_text,
        )
    else:
        logger.info("writer: generating initial report for '%s'", query[:60])
        findings_text = _format_findings(analysis, pages)
        conflicts_text = (
            "\n".join(f"- {c}" for c in analysis.conflicts)
            if analysis.conflicts
            else "No direct contradictions found across the reviewed sources."
        )
        required_aspects = list(state.get("required_aspects") or [])
        required_aspects_text = (
            "\n".join(f"- {a}" for a in required_aspects)
            if required_aspects
            else "Cover all core aspects of the query."
        )
        limitations_log = state.get("limitations_log", [])
        if limitations_log:
            limitations_text = "\n".join(
                f"- [{lim.get('category', 'unknown')}] {lim.get('gap', '')}"
                for lim in limitations_log
            )
        elif analysis.knowledge_gaps:
            limitations_text = "\n".join(
                f"- [not_attempted] {g}" for g in analysis.knowledge_gaps
            )
        else:
            limitations_text = "No major knowledge gaps identified."

        prompt = _REPORT_PROMPT.format(
            query=query,
            required_aspects_text=required_aspects_text,
            findings_text=findings_text,
            conflicts_text=conflicts_text,
            limitations_text=limitations_text,
            evidence_text=evidence_text,
            sources_text=sources_text,
        )

    errors: list[str] = []

    with track_llm_node("writer") as tracker:
        try:
            raw_draft = await invoke_llm(
                node="writer",
                prompt=prompt,
                build_llm=_build_llm,
                extract_text=True,
            )
            final_report, final_meta = finalize_report(
                raw_draft,
                sources=sources,
                evidence=evidence,
                attempted_gaps=attempted_gaps,
            )
            if not is_revision:
                await cache.set("llm", cache_key, {"report": raw_draft})

        except LLMCallError as exc:
            logger.exception("writer: LLM invocation failed: %s", exc)
            raise type(exc)(
                f"Writer failed: {exc.original_error or exc}",
                node="writer",
                model=exc.model,
                status_code=exc.status_code,
                attempts=exc.attempts,
                original_error=exc.original_error,
                is_retryable=exc.is_retryable,
            ) from exc
        except Exception as exc:
            logger.exception("writer: LLM invocation failed: %s", exc)
            tracker.record_node_failure("writer")
            raise LLMCallError(
                f"Writer failed: {exc}",
                node="writer",
                original_error=exc,
            ) from exc

    new_revision_count = revision_count + 1 if is_revision else revision_count
    logger.info(
        "writer: draft v%d ready (%d chars, revision_count=%d)",
        draft_version + 1,
        len(final_report),
        new_revision_count,
    )

    return {
        "report": final_report,
        "draft_version": draft_version + 1,
        "revision_count": new_revision_count,
        "retrieval_stats": final_meta["retrieval_stats"],
        "degraded": prior_degraded,
        "degraded_reasons": degraded_reasons,
        "llm_stats": tracker.delta,
        "status": "revision_complete" if is_revision else "report_complete",
        "errors": errors,
    }
