"""Gap Checker agent — deduplicates gaps, checks existing evidence, and controls loop exit.

Implements:
- Gap normalization and token-Jaccard near-duplicate merging
- Pre-search evidence check (marks already-covered gaps ``resolved``)
- Dedicated follow-up query builder that avoids ``attempted_queries`` repeats
- Tracking of ``attempted_gaps`` (``open`` | ``resolved`` | ``unresolved_after_search``)
- Novelty stop when an iteration adds zero new evidence chunks
"""

from __future__ import annotations

import json
import logging
import re
from typing import Any

from langchain_google_genai import ChatGoogleGenerativeAI

from src.config import settings
from src.state import AnalysisResult, ResearchState
from src.utils.aspects import (
    build_comparison_empirical_queries,
    classify_aspect,
    get_default_aspects,
    is_aspect_at_cap,
    is_comparison_query,
    has_primary_empirical_accuracy_source,
)
from src.utils.chunk_ranker import tokenize
from src.utils.llm import (
    LLMCallError,
    LLMStructuredOutputError,
    build_chat_model,
    invoke_llm,
    track_llm_node,
)

logger = logging.getLogger(__name__)
loop_logger = logging.getLogger("research.loop")

_GAP_CHECK_PROMPT = """\
You are a senior Research Gap Evaluator. Review the research analysis and
identify ONLY genuinely missing aspects that are NOT already answered and NOT
already listed in Attempted Gaps.

Research query: {query}

--- REQUIRED ASPECTS (every follow-up query must map to an uncovered/under-cap aspect) ---
{required_aspects_text}
--- END REQUIRED ASPECTS ---

--- CURRENT ANALYSIS ---
Findings:
{findings}

Conflicts:
{conflicts}

Candidate Knowledge Gaps:
{gaps}
--- END ANALYSIS ---

--- ATTEMPTED GAPS (do NOT repeat resolved or already-searched gaps) ---
{attempted_gaps_text}
--- END ATTEMPTED GAPS ---

--- ALREADY ATTEMPTED QUERIES (do NOT repeat these) ---
{past_queries}
--- END ATTEMPTED QUERIES ---

Rules:
- If all major aspects are covered or remaining gaps were already searched, set "status" to "SUFFICIENT" and "open_gaps" to [].
- Do NOT target aspects already at the source-share cap ({capped_aspects_text}).
- Otherwise list 1-2 concise, distinct "open_gaps" that have NOT been searched or resolved yet.
- For each open gap, generate 1-2 concrete search queries mapped to an uncapped required aspect
  (e.g., benchmarks, TCO, p95 latency, memory/compute cost, security/compliance, architecture).
  NEVER repeat any query from ALREADY ATTEMPTED QUERIES.

Return ONLY JSON (no markdown fences):
{{
  "critique": "Brief evaluation summary",
  "status": "GAPS_FOUND or SUFFICIENT",
  "open_gaps": ["concise gap 1"],
  "follow_up_queries": ["concrete query 1", "concrete query 2"]
}}

JSON output:"""


def _build_llm(model: str | None = None) -> ChatGoogleGenerativeAI:
    return build_chat_model(model=model, temperature=0.2, max_output_tokens=1024)


def _parse_json(raw_text: str) -> dict:
    text = raw_text.strip()
    if text.startswith("```"):
        first_newline = text.find("\n")
        if first_newline != -1:
            text = text[first_newline + 1 :]
    text = text.removesuffix("```").strip()
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end != -1 and end > start:
        text = text[start : end + 1]
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        repaired = re.sub(r",\s*([}\]])", r"\1", text)
        return json.loads(repaired, strict=False)


# ── Gap Normalization, Dedup & Evidence Check ────────────────


def normalize_gap_text(gap: str) -> str:
    """Normalize gap text into canonical token space for deduplication."""
    return " ".join(sorted(set(tokenize(gap))))


def gap_jaccard_similarity(a: str, b: str) -> float:
    """Compute token-level Jaccard similarity between two gap descriptions."""
    ta = set(tokenize(a))
    tb = set(tokenize(b))
    if not ta or not tb:
        return 0.0
    return len(ta & tb) / len(ta | tb)


def _is_near_duplicate_gap(a: str, b: str, threshold: float) -> bool:
    """Return True if two gaps are identical or near-duplicates by Jaccard or high containment."""
    norm_a = normalize_gap_text(a)
    norm_b = normalize_gap_text(b)
    if norm_a and norm_a == norm_b:
        return True
    if gap_jaccard_similarity(a, b) >= threshold:
        return True
    ta = set(tokenize(a))
    tb = set(tokenize(b))
    if len(ta) >= 2 and len(tb) >= 2:
        containment = len(ta & tb) / min(len(ta), len(tb))
        if containment >= 0.8:
            return True
    return False


def deduplicate_gaps(
    candidates: list[str],
    existing: list[dict[str, Any]] | None = None,
    threshold: float | None = None,
) -> list[str]:
    """Merge near-duplicate gap strings against each other and ``existing`` gaps."""
    sim_threshold = (
        threshold if threshold is not None else settings.research.gap_similarity_threshold
    )
    kept: list[str] = []
    existing_texts = [str(g.get("gap", "")) for g in (existing or []) if g.get("gap")]

    for raw_gap in candidates:
        gap = re.sub(r"\s+", " ", str(raw_gap or "")).strip()
        if not gap:
            continue
        if any(_is_near_duplicate_gap(gap, prev, sim_threshold) for prev in existing_texts):
            continue
        if any(_is_near_duplicate_gap(gap, prev, sim_threshold) for prev in kept):
            continue
        kept.append(gap)
    return kept


def is_gap_covered_by_evidence(
    gap: str,
    evidence: dict[str, dict[str, Any]],
    min_token_coverage: float = 0.55,
    min_supporting_chunks: int = 1,
) -> bool:
    """Check whether existing ``evidence`` chunks already answer/cover ``gap``."""
    gap_tokens = set(tokenize(gap))
    # Remove meta-gap words ("specific", "quantitative", "missing", "detailed", "comparison")
    meta_words = {
        "specific",
        "quantitative",
        "missing",
        "detailed",
        "details",
        "provided",
        "mentioned",
        "sources",
        "text",
        "analysis",
        "information",
        "lack",
        "lacking",
        "benchmarks",
        "benchmark",
        "exact",
    }
    topic_tokens = gap_tokens - meta_words
    if len(topic_tokens) < 2:
        topic_tokens = gap_tokens
    if not topic_tokens:
        return False

    matching_chunks = 0
    for chunk in evidence.values():
        chunk_tokens = set(tokenize(f"{chunk.get('location') or ''} {chunk.get('text', '')}"))
        overlap = len(topic_tokens & chunk_tokens) / len(topic_tokens)
        if overlap >= min_token_coverage:
            matching_chunks += 1
            if matching_chunks >= min_supporting_chunks:
                return True
    return False


_QUERY_ANGLES = [
    "benchmarks p95 latency throughput",
    "TCO cost per 1k tokens compute",
    "security compliance access control",
]


def generate_follow_up_queries(
    open_gaps: list[str],
    attempted_queries: list[str],
    base_query: str = "",
    llm_suggested: list[str] | None = None,
    max_queries: int = 3,
    *,
    required_aspects: list[str] | None = None,
    sources: dict[str, dict[str, Any]] | None = None,
    max_aspect_share: float | None = None,
) -> list[str]:
    """Build 1-3 concrete, non-repeated search queries mapped to uncapped aspects."""
    attempted_norm = {q.strip().lower() for q in attempted_queries if q.strip()}
    share_cap = (
        max_aspect_share
        if max_aspect_share is not None
        else settings.research.max_aspect_source_share
    )
    sources = sources or {}
    aspects = required_aspects or get_default_aspects(base_query)
    out: list[str] = []
    out_norm: set[str] = set()

    def _aspect_allowed(q_text: str) -> bool:
        if not sources:
            return True
        aspect = classify_aspect(q_text, aspects)
        return not is_aspect_at_cap(
            aspect,
            sources,
            required_aspects=aspects,
            max_share=share_cap,
        )

    def _add(q: str) -> None:
        cleaned = re.sub(r"\s+", " ", q).strip()
        low = cleaned.lower()
        if cleaned and low not in attempted_norm and low not in out_norm and _aspect_allowed(cleaned):
            out.append(cleaned)
            out_norm.add(low)

    for q in llm_suggested or []:
        _add(q)
        if len(out) >= max_queries:
            return out

    # Derive concrete, angle-varied queries from each open gap
    subject_terms = " ".join(tokenize(base_query)[:4])
    for idx, gap in enumerate(open_gaps):
        gap_terms = " ".join(tokenize(gap)[:6])
        angle = _QUERY_ANGLES[idx % len(_QUERY_ANGLES)]
        candidate = f"{subject_terms} {gap_terms} {angle}".strip()
        _add(candidate)
        if len(out) >= max_queries:
            break

    return out[:max_queries]


def build_gap_query_aspect_map(
    queries: list[str],
    required_aspects: list[str] | None = None,
) -> dict[str, str]:
    """Map every follow-up query to an aspect from ``required_aspects``."""
    return {q: classify_aspect(q, required_aspects) for q in queries if q}


# ── Main Node Function ───────────────────────────────────────


async def gap_checker(state: ResearchState) -> dict[str, Any]:
    """Evaluate analysis coverage, deduplicate/check gaps, and decide loop exit."""
    query = state.get("query", "")
    iteration = state.get("iteration", 1)
    max_iterations = state.get("max_iterations", settings.research.max_research_iterations)
    analysis_dict = state.get("analysis")
    evidence = dict(state.get("evidence") or {})
    sources = dict(state.get("sources") or {})
    prev_stats = list(state.get("iteration_stats") or [])
    attempted_queries = list(state.get("attempted_queries") or [])
    attempted_gaps: list[dict[str, Any]] = [
        dict(g) for g in (state.get("attempted_gaps") or []) if isinstance(g, dict)
    ]

    # ── Compute iteration chunk novelty ──────────────────────
    prev_chunks = prev_stats[-1].get("total_chunks", 0) if prev_stats else 0
    total_chunks = len(evidence)
    new_chunks = total_chunks - prev_chunks if prev_stats else total_chunks

    # Mark previously searched 'open' gaps as 'unresolved_after_search' if still open
    # unless existing evidence now covers them (in which case mark 'resolved').
    for g in attempted_gaps:
        if g.get("status") == "open":
            if is_gap_covered_by_evidence(g["gap"], evidence):
                g["status"] = "resolved"
            elif g.get("searched"):
                g["status"] = "unresolved_after_search"

    # Novelty stop after iteration 1 if no new chunks were retrieved
    if iteration >= 2 and prev_stats and new_chunks <= 0:
        logger.info("gap_checker: novelty stop (0 new chunks in iteration %d)", iteration)
        stat_entry = {
            "iteration": iteration,
            "total_sources": len(sources),
            "total_chunks": total_chunks,
            "new_chunks": new_chunks,
            "exit_reason": "no_new_evidence",
        }
        return {
            "critique": "Stopped research loop: no new evidence added in latest pass.",
            "attempted_gaps": attempted_gaps,
            "iteration_stats": [stat_entry],
            "loop_exit_reason": "no_new_evidence",
            "status": "gap_check_complete",
            "next": "writer",
            "iteration": iteration + 1,
        }

    if not analysis_dict:
        logger.warning("gap_checker: no analysis to evaluate")
        return {
            "status": "gap_check_complete",
            "loop_exit_reason": "no_open_gaps",
            "next": "writer",
        }

    analysis = AnalysisResult.from_dict(analysis_dict)
    required_aspects = list(state.get("required_aspects") or get_default_aspects(query))
    capped_aspects = [
        a
        for a in required_aspects
        if is_aspect_at_cap(
            a,
            sources,
            required_aspects=required_aspects,
            max_share=settings.research.max_aspect_source_share,
        )
    ]

    findings_text = "\n".join(
        f"- {f.claim} (Confidence: {f.confidence})" for f in analysis.key_findings
    )
    conflicts_text = "\n".join(f"- {c}" for c in analysis.conflicts)
    gaps_text = "\n".join(f"- {g}" for g in analysis.knowledge_gaps)
    attempted_gaps_text = "\n".join(
        f"- [{g.get('status')}] {g.get('gap')}" for g in attempted_gaps
    )
    past_queries_text = "\n".join(f"- {q}" for q in attempted_queries)

    prompt = _GAP_CHECK_PROMPT.format(
        query=query,
        required_aspects_text="\n".join(f"- {a}" for a in required_aspects) or "None",
        capped_aspects_text=", ".join(capped_aspects) or "none",
        findings=findings_text or "None",
        conflicts=conflicts_text or "None",
        gaps=gaps_text or "None",
        attempted_gaps_text=attempted_gaps_text or "None",
        past_queries=past_queries_text or "None",
    )

    with track_llm_node("gap_checker") as tracker:
        try:
            raw_response = await invoke_llm(
                node="gap_checker",
                prompt=prompt,
                build_llm=_build_llm,
                extract_text=True,
            )
            parsed = _parse_json(raw_response)
        except LLMCallError as exc:
            logger.exception("gap_checker: LLM invocation failed: %s", exc)
            raise type(exc)(
                f"Gap checker failed: {exc.original_error or exc}",
                node="gap_checker",
                model=exc.model,
                status_code=exc.status_code,
                attempts=exc.attempts,
                original_error=exc.original_error,
                is_retryable=exc.is_retryable,
            ) from exc
        except (json.JSONDecodeError, ValueError) as exc:
            logger.exception("gap_checker: failed to parse JSON response: %s", exc)
            tracker.record_node_failure("gap_checker")
            raise LLMStructuredOutputError(
                f"Gap checker failed to parse structured response: {exc}",
                node="gap_checker",
                original_error=exc,
            ) from exc
        except Exception as exc:
            logger.exception("gap_checker: LLM invocation failed: %s", exc)
            tracker.record_node_failure("gap_checker")
            raise LLMCallError(
                f"Gap checker failed: {exc}",
                node="gap_checker",
                original_error=exc,
            ) from exc

    critique_text = parsed.get("critique", "")
    status = parsed.get("status", "SUFFICIENT")
    raw_open_gaps = list(parsed.get("open_gaps") or analysis.knowledge_gaps or [])
    llm_queries = list(parsed.get("follow_up_queries") or [])

    # 1. Deduplicate candidate gaps against each other & attempted_gaps
    unique_new_gaps = deduplicate_gaps(raw_open_gaps, existing=attempted_gaps)

    # 2. Check each gap against existing evidence BEFORE triggering a search
    truly_open_gaps: list[str] = []
    for gap_text in unique_new_gaps:
        if is_gap_covered_by_evidence(gap_text, evidence):
            attempted_gaps.append(
                {
                    "gap": gap_text,
                    "norm_key": normalize_gap_text(gap_text),
                    "status": "resolved",
                    "searched": False,
                }
            )
        else:
            truly_open_gaps.append(gap_text)
            attempted_gaps.append(
                {
                    "gap": gap_text,
                    "norm_key": normalize_gap_text(gap_text),
                    "status": "open",
                    "searched": False,
                }
            )

    # Also include any existing still-open unsearched gaps
    active_open = [
        g["gap"] for g in attempted_gaps if g.get("status") == "open" and not g.get("searched")
    ]

    # 3. Decide whether to continue or exit (mapping queries to uncapped aspects)
    follow_up_queries = (
        generate_follow_up_queries(
            active_open,
            attempted_queries=attempted_queries,
            base_query=query,
            llm_suggested=llm_queries,
            required_aspects=required_aspects,
            sources=sources,
        )
        if active_open and status != "SUFFICIENT"
        else []
    )

    # Empirical priority gate: comparison queries with retrieved sources need >=1 primary empirical accuracy source
    if (
        sources
        and iteration < max_iterations
        and is_comparison_query(query)
        and not has_primary_empirical_accuracy_source(sources, evidence, required_aspects)
    ):
        attempted_low = {q.strip().lower() for q in attempted_queries}
        emp_candidates = [
            eq for eq in build_comparison_empirical_queries(query) if eq.lower() not in attempted_low
        ]
        if emp_candidates:
            existing_norm = {q.lower() for q in follow_up_queries}
            for eq in emp_candidates:
                if eq.lower() not in existing_norm:
                    follow_up_queries.insert(0, eq)
                    existing_norm.add(eq.lower())
            follow_up_queries = follow_up_queries[:3]
            if not any("empirical" in g.lower() or "accuracy" in g.lower() for g in active_open):
                emp_gap = "Primary empirical benchmark comparison for accuracy"
                active_open.append(emp_gap)
                attempted_gaps.append(
                    {
                        "gap": emp_gap,
                        "norm_key": normalize_gap_text(emp_gap),
                        "status": "open",
                        "searched": False,
                    }
                )
            status = "GAPS_FOUND"

    if not active_open or status == "SUFFICIENT" or not follow_up_queries:
        exit_reason = "no_open_gaps"
        next_node = "writer"
    elif iteration >= max_iterations:
        exit_reason = "iteration_cap_reached"
        next_node = "writer"
    else:
        exit_reason = ""
        next_node = "web_searcher"
        # Mark the open gaps we are about to search
        for g in attempted_gaps:
            if g.get("status") == "open" and g["gap"] in active_open:
                g["searched"] = True

    # Build clean, non-duplicated, mutually exclusive limitations_log from attempted_gaps
    sim_threshold = settings.research.gap_similarity_threshold
    limitations_out: list[dict[str, str]] = []
    seen_lim_texts: list[str] = []
    for target_status, cat_label in (
        ("unresolved_after_search", "searched_but_not_found"),
        ("open", "not_attempted"),
    ):
        for g in attempted_gaps:
            if g.get("status") != target_status:
                continue
            if target_status == "open" and g.get("searched"):
                continue
            gap_str = str(g.get("gap", "")).strip()
            if not gap_str:
                continue
            if any(_is_near_duplicate_gap(gap_str, prev, sim_threshold) for prev in seen_lim_texts):
                continue
            seen_lim_texts.append(gap_str)
            limitations_out.append({"gap": gap_str, "category": cat_label})

    stat_entry = {
        "iteration": iteration,
        "total_sources": len(sources),
        "total_chunks": total_chunks,
        "new_chunks": new_chunks,
        "open_gaps": len(active_open),
        "exit_reason": exit_reason,
    }

    loop_logger.info(
        json.dumps(
            {
                "event": "gap_checker_complete",
                "iteration": iteration,
                "new_chunks": new_chunks,
                "total_chunks": total_chunks,
                "open_gaps": active_open,
                "follow_up_queries": follow_up_queries if next_node == "web_searcher" else [],
                "exit_reason": exit_reason or "continuing",
            }
        )
    )

    result: dict[str, Any] = {
        "critique": critique_text,
        "attempted_gaps": attempted_gaps,
        "iteration_stats": [stat_entry],
        "loop_exit_reason": exit_reason,
        "limitations_log": limitations_out,
        "llm_stats": tracker.delta,
        "status": "gap_check_complete",
        "next": next_node,
        "iteration": iteration + 1,
    }
    if next_node == "web_searcher":
        result["search_queries"] = follow_up_queries
        result["attempted_queries"] = follow_up_queries
        result["query_aspect_map"] = build_gap_query_aspect_map(follow_up_queries, required_aspects)
    return result
