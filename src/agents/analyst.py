"""Analyst agent — synthesises evidence chunks into structured findings.

Takes ``evidence`` chunks (and ``scraped_content`` fallback) from state,
feeds them to Gemini Flash with a structured JSON output schema, and
extracts key findings and claims linked to specific ``chunk_id``s rather
than raw URLs, along with conflicting information, knowledge gaps, and
suggested follow-up queries.
"""

from __future__ import annotations

import json
import logging
import re
from typing import Any
from unittest.mock import Mock

from langchain_google_genai import ChatGoogleGenerativeAI
from pydantic import BaseModel, Field

from src.config import settings
from src.state import (
    AnalysisResult,
    Claim,
    EvidenceChunk,
    Finding,
    PageContent,
    ResearchState,
)
from src.utils import extract_text_content
from src.utils.cache import get_cache
from src.utils.chunk_ranker import (
    log_evidence_depth,
    rank_and_cap_sources,
    select_relevant_chunk_ids,
    tokenize,
)
from src.utils.llm import (
    LLMCallError,
    LLMStructuredOutputError,
    build_chat_model,
    invoke_llm,
    track_llm_node,
)

logger = logging.getLogger(__name__)
loop_logger = logging.getLogger("research.loop")

_MAX_CHUNKS_IN_PROMPT = 30

_ANALYSIS_PROMPT = """\
You are a senior research analyst. Analyse the following numbered evidence
chunks and produce a structured JSON analysis of the research topic.

Research query: {query}

--- EVIDENCE CHUNKS ---
{evidence_text}
--- END EVIDENCE ---

Return a JSON object with EXACTLY this structure (no markdown fences):
{{
  "key_findings": [
    {{
      "claim": "A clear factual claim or insight",
      "evidence": "Supporting quote or data from the chunk",
      "cited_chunk_ids": ["S1-C1"],
      "confidence": 0.85
    }}
  ],
  "conflicts": [
    {{
      "shared_question": "Specific question both sources directly address",
      "claim_a": "First source's claim on this exact question",
      "source_a": "S1",
      "claim_b": "Second distinct source's contradicting claim on the SAME question",
      "source_b": "S2"
    }}
  ],
  "knowledge_gaps": [
    "Topics or questions not adequately covered by the sources"
  ],
  "follow_up_queries": [
    "Suggested search queries to fill knowledge gaps"
  ]
}}

Guidelines:
- Include 3-8 key findings, each citing 1-3 exact chunk IDs from the evidence above (e.g. "S1-C1").
- NEVER invent chunk IDs. Only cite chunk IDs present in the EVIDENCE CHUNKS section.
- Confidence is 0.0-1.0 based on source reliability and corroboration.
- CONFLICT RULE: Only add an item to "conflicts" if TWO DISTINCT sources make contradictory claims about the EXACT SAME question. Provide shared_question, claim_a, source_a, claim_b, source_b. Do NOT pair claims about different topics; if none exist, return [].
- Note what information is missing or insufficiently covered.
- Suggest 1-3 follow-up queries only if there are real gaps.
- Be precise and factual — do not speculate.

JSON output:"""


class _AnalystFindingSchema(BaseModel):
    claim: str
    evidence: str
    cited_chunk_ids: list[str] = Field(default_factory=list)
    confidence: float = 0.7


class _AnalystConflictSchema(BaseModel):
    shared_question: str
    claim_a: str
    source_a: str
    claim_b: str
    source_b: str


class _AnalystOutputSchema(BaseModel):
    key_findings: list[_AnalystFindingSchema] = Field(default_factory=list)
    conflicts: list[_AnalystConflictSchema | str] = Field(default_factory=list)
    knowledge_gaps: list[str] = Field(default_factory=list)
    follow_up_queries: list[str] = Field(default_factory=list)


def _base_source_id(ref: str) -> str:
    raw = str(ref or "").strip()
    m = re.match(r"^(S\d+)", raw)
    return m.group(1) if m else raw.lower()


def validate_conflicts(raw_conflicts: list[Any] | None) -> tuple[list[str], list[dict[str, str]]]:
    """Validate candidate conflicts so only genuine two-source same-question contradictions survive."""
    valid_texts: list[str] = []
    valid_structs: list[dict[str, str]] = []

    for item in raw_conflicts or []:
        if isinstance(item, dict):
            shared_q = str(item.get("shared_question") or "").strip()
            claim_a = str(item.get("claim_a") or "").strip()
            source_a = str(item.get("source_a") or "").strip()
            claim_b = str(item.get("claim_b") or "").strip()
            source_b = str(item.get("source_b") or "").strip()

            if not (shared_q and claim_a and claim_b and source_a and source_b):
                continue
            if _base_source_id(source_a) == _base_source_id(source_b):
                continue

            q_toks = set(tokenize(shared_q))
            a_toks = set(tokenize(claim_a))
            b_toks = set(tokenize(claim_b))
            # Both claims must address the shared question and share topic terms
            if q_toks and (not (a_toks & q_toks) or not (b_toks & q_toks)):
                continue
            if a_toks and b_toks and not (a_toks & b_toks):
                continue

            struct = {
                "shared_question": shared_q,
                "claim_a": claim_a,
                "source_a": source_a,
                "claim_b": claim_b,
                "source_b": source_b,
            }
            valid_structs.append(struct)
            valid_texts.append(
                f"Question: {shared_q} — [{source_a}] {claim_a} vs [{source_b}] {claim_b}"
            )
        elif isinstance(item, str):
            text = item.strip()
            if text and not re.search(r"no\s+(?:direct\s+)?contradictions?", text, re.I):
                valid_texts.append(text)

    return valid_texts, valid_structs


def _build_llm(model: str | None = None) -> ChatGoogleGenerativeAI:
    """Create a Gemini Flash LLM instance from settings."""
    return build_chat_model(model=model)


def _format_evidence_chunks(
    evidence: dict[str, dict],
    sources: dict[str, dict],
    pages: list[PageContent],
    query: str = "",
    subquestions: list[str] | None = None,
) -> tuple[str, list[str]]:
    """Format relevance-selected EvidenceChunks (or PageContent summaries fallback)."""
    if evidence:
        selected_cids = select_relevant_chunk_ids(
            query=query,
            evidence=evidence,
            sources=sources,
            subquestions=subquestions,
            max_chunks=settings.research.analyst_max_chunks,
        )
        log_evidence_depth("analyst", sources, evidence, selected_cids, logger)
        parts: list[str] = []
        for chunk_id in selected_cids:
            chunk = EvidenceChunk.from_dict(evidence[chunk_id])
            src = sources.get(chunk.source_id, {})
            title = src.get("title", "Untitled")
            src_type = src.get("source_type", "web")
            tier = src.get("source_tier", "secondary")
            loc = f" | {chunk.location}" if chunk.location else ""
            parts.append(
                f"[{chunk.chunk_id}] ({src_type}/{tier} | Source {chunk.source_id}: {title}{loc})\n{chunk.text}\n"
            )
        return "\n---\n".join(parts), selected_cids

    parts = []
    for i, page in enumerate(pages, 1):
        sid = page.source_id or f"S{i}"
        parts.append(f"[{sid}-C1] (web | Source {sid}: {page.title})\n{page.summary}\n")
    return "\n---\n".join(parts), []


def _parse_analysis_json(raw_text: str) -> dict:
    """Robustly parse the LLM's JSON output, repairing minor syntax issues."""
    text = raw_text.strip()

    if text.startswith("```"):
        first_newline = text.find("\n")
        if first_newline != -1:
            text = text[first_newline + 1 :]
    text = text.removesuffix("```").strip()

    # Extract outermost JSON object if extra prose surrounds it
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end != -1 and end > start:
        text = text[start : end + 1]

    try:
        return json.loads(text)
    except json.JSONDecodeError:
        # Repair trailing commas before } or ] and retry with strict=False
        repaired = re.sub(r",\s*([}\]])", r"\1", text)
        return json.loads(repaired, strict=False)


async def analyst(state: ResearchState) -> dict[str, Any]:
    """Analyse evidence chunks and scraped content to produce structured findings."""
    raw_pages = state.get("scraped_content", [])
    evidence = dict(state.get("evidence") or {})
    sources = dict(state.get("sources") or {})
    query = state.get("query", "")

    if not raw_pages and not evidence:
        logger.warning("analyst called with no scraped_content or evidence")
        return {
            "analysis": AnalysisResult().to_dict(),
            "claims": [],
            "errors": ["analyst: no scraped content or evidence to analyse"],
            "status": "analysis_complete",
        }

    pages = [PageContent.from_dict(p) for p in raw_pages]
    logger.info(
        f"analyst: analysing {len(evidence)} chunks / {len(pages)} pages for '{query[:60]}'"
    )

    cache = get_cache(
        db_path=settings.cache.db_path,
        search_ttl_hours=settings.cache.search_ttl_hours,
        page_ttl_hours=settings.cache.page_ttl_hours,
        llm_ttl_hours=settings.cache.llm_ttl_hours,
    )

    chunk_keys = "|".join(sorted(evidence.keys())) if evidence else "|".join(
        sorted(p.url for p in pages)
    )
    cache_key = f"analysis:v2:{query}:{chunk_keys}"

    cached = await cache.get("llm", cache_key)
    if cached is not None:
        logger.info("analyst: returning cached analysis")
        return {
            "analysis": cached,
            "claims": cached.get("claims", []),
            "status": "analysis_complete",
            "errors": [],
        }

    ranked_sources, ranked_evidence = rank_and_cap_sources(
        query=query,
        sources=sources,
        evidence=evidence,
        subquestions=state.get("search_queries"),
        required_aspects=state.get("required_aspects"),
        max_sources=settings.research.analyst_max_sources,
    )
    if len(sources) > len(ranked_sources):
        logger.info(
            "analyst: ranked & capped candidate sources from %d down to %d before prompt",
            len(sources),
            len(ranked_sources),
        )

    evidence_text, _ = _format_evidence_chunks(
        ranked_evidence,
        ranked_sources,
        pages,
        query=query,
        subquestions=state.get("search_queries"),
    )
    prompt = _ANALYSIS_PROMPT.format(query=query, evidence_text=evidence_text)

    with track_llm_node("analyst") as tracker:
        try:
            raw_obj = await invoke_llm(
                node="analyst",
                prompt=prompt,
                build_llm=_build_llm,
                structured_schema=_AnalystOutputSchema,
                skip_structured_on_mock=True,
            )
            if isinstance(raw_obj, _AnalystOutputSchema):
                parsed = raw_obj.model_dump()
            elif isinstance(raw_obj, dict):
                parsed = raw_obj
            elif hasattr(raw_obj, "model_dump") and not isinstance(raw_obj, Mock):
                parsed = raw_obj.model_dump()
            else:
                raw_text = extract_text_content(getattr(raw_obj, "content", raw_obj))
                parsed = _parse_analysis_json(raw_text)
        except LLMCallError as exc:
            logger.exception("analyst: LLM invocation failed: %s", exc)
            raise type(exc)(
                f"Analyst failed: {exc.original_error or exc}",
                node="analyst",
                model=exc.model,
                status_code=exc.status_code,
                attempts=exc.attempts,
                original_error=exc.original_error,
                is_retryable=exc.is_retryable,
            ) from exc
        except (json.JSONDecodeError, ValueError) as exc:
            logger.exception("analyst: failed to parse LLM JSON: %s", exc)
            tracker.record_node_failure("analyst")
            raise LLMStructuredOutputError(
                f"Analyst failed to parse structured response: {exc}",
                node="analyst",
                original_error=exc,
            ) from exc
        except Exception as exc:
            logger.exception("analyst: LLM invocation failed: %s", exc)
            tracker.record_node_failure("analyst")
            raise LLMCallError(
                f"Analyst failed: {exc}",
                node="analyst",
                original_error=exc,
            ) from exc

    valid_chunk_ids = set(evidence.keys())
    findings: list[Finding] = []
    claims: list[Claim] = []

    for idx, raw_f in enumerate(parsed.get("key_findings", []), 1):
        raw_chunk_ids = [
            str(cid).strip()
            for cid in (raw_f.get("cited_chunk_ids") or [])
            if str(cid).strip()
        ]
        # Filter to known chunk IDs when evidence is populated
        cited_chunk_ids = (
            [cid for cid in raw_chunk_ids if cid in valid_chunk_ids]
            if valid_chunk_ids
            else raw_chunk_ids
        )

        # Derive a source URL from the first cited chunk for backward compatibility
        derived_url = str(raw_f.get("source_url", ""))
        if not derived_url and cited_chunk_ids and cited_chunk_ids[0] in evidence:
            sid = evidence[cited_chunk_ids[0]].get("source_id", "")
            derived_url = sources.get(sid, {}).get("url", "")

        claim_text = str(raw_f.get("claim", ""))
        findings.append(
            Finding(
                claim=claim_text,
                evidence=str(raw_f.get("evidence", "")),
                source_url=derived_url,
                confidence=float(raw_f.get("confidence", 0.0)),
                cited_chunk_ids=cited_chunk_ids,
            )
        )
        claims.append(
            Claim(
                claim_id=f"CLM-{idx}",
                text=claim_text,
                cited_chunk_ids=cited_chunk_ids,
            )
        )

    valid_conflicts, structured_conflicts = validate_conflicts(parsed.get("conflicts", []))

    analysis = AnalysisResult(
        key_findings=findings,
        conflicts=valid_conflicts,
        structured_conflicts=structured_conflicts,
        knowledge_gaps=parsed.get("knowledge_gaps", []),
        follow_up_queries=parsed.get("follow_up_queries", []),
        claims=claims,
    )

    analysis_dict = analysis.to_dict()
    await cache.set("llm", cache_key, analysis_dict)

    logger.info(
        f"analyst: {len(findings)} findings, "
        f"{len(analysis.conflicts)} conflicts"
    )
    loop_logger.info(
        json.dumps(
            {
                "event": "analyst_complete",
                "iteration": state.get("iteration", 0),
                "sources_count": len(sources),
                "evidence_chunks_count": len(evidence),
                "findings_count": len(findings),
                "gaps_produced": analysis.knowledge_gaps,
                "conflicts_count": len(analysis.conflicts),
            }
        )
    )

    return {
        "analysis": analysis_dict,
        "claims": [c.to_dict() for c in claims],
        "llm_stats": tracker.delta,
        "status": "analysis_complete",
        "errors": [],
    }
