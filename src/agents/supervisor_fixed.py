"""Supervisor (Planner) agent — orchestrates the initial research queries.

This agent replaces the old dynamic LLM router. It now acts as a pure
deterministic planner that runs once at the start of the graph to
decompose the user's research question into specific search queries.
"""

from __future__ import annotations

import json
import logging
import re
from typing import Any

from langchain_google_genai import ChatGoogleGenerativeAI

from src.config import settings
from src.state import ResearchState
from src.utils.aspects import (
    build_comparison_empirical_queries,
    classify_aspect,
    get_default_aspects,
    is_comparison_query,
)
from src.utils.cache import get_cache
from src.utils.llm import (
    LLMCallError,
    LLMStructuredOutputError,
    build_chat_model,
    invoke_llm,
    track_llm_node,
)

logger = logging.getLogger(__name__)
loop_logger = logging.getLogger("research.loop")


def _build_llm(model: str | None = None) -> ChatGoogleGenerativeAI:
    """Create a Gemini Flash LLM instance."""
    return build_chat_model(model=model, temperature=0.1, max_output_tokens=1024)


async def plan_research(query: str) -> dict[str, Any]:
    """Decompose a research question, define required aspects, and detect ambiguity."""
    cache = get_cache(
        db_path=settings.cache.db_path,
        search_ttl_hours=settings.cache.search_ttl_hours,
        page_ttl_hours=settings.cache.page_ttl_hours,
        llm_ttl_hours=settings.cache.llm_ttl_hours,
    )

    cache_key = f"plan:v2:{query}"
    cached = await cache.get("llm", cache_key)
    if cached is not None:
        logger.info("plan_research: returning cached queries")
        return cached  # type: ignore[return-value]

    default_aspects = get_default_aspects(query)
    prompt = (
        f"You are a research planner. Evaluate the following user research query.\n"
        f"If the query is highly ambiguous (e.g., 'jaguar' could mean the animal, the car, or the OS) "
        f"and you cannot confidently guess the user's intent, you must ask for clarification.\n"
        f"Otherwise:\n"
        f"1. Define 4-6 distinct 'required_aspects' that a comprehensive report MUST cover.\n"
        f"   For technology comparison queries, cover: {default_aspects}.\n"
        f"2. Generate 3-5 diverse, specific search queries covering distinct aspects.\n"
        f"3. Map each query to its primary aspect in 'query_aspects'.\n\n"
        f"Return ONLY a JSON object with EXACTLY this structure, with no markdown fences:\n"
        f"{{\n"
        f"  \"needs_clarification\": true or false,\n"
        f"  \"clarification_question\": \"Ask the user what they meant, if needs_clarification is true. Otherwise empty.\",\n"
        f"  \"required_aspects\": [\"aspect 1\", \"aspect 2\"],\n"
        f"  \"queries\": [\"query 1\", \"query 2\"],\n"
        f"  \"query_aspects\": {{\"query 1\": \"aspect 1\"}}\n"
        f"}}\n\n"
        f"Research question: {query}\n\n"
        f"JSON output:"
    )

    raw = await invoke_llm(
        node="supervisor",
        prompt=prompt,
        build_llm=_build_llm,
        extract_text=True,
    )

    text = raw.strip()
    if "```" in text:
        parts = text.split("```")
        if len(parts) >= 3:
            text = parts[1]
            if text.startswith("json"):
                text = text[4:]
    text = text.strip()
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end != -1 and end > start:
        text = text[start : end + 1]

    try:
        try:
            parsed = json.loads(text)
        except json.JSONDecodeError:
            repaired = re.sub(r",\s*([}\]])", r"\1", text)
            parsed = json.loads(repaired, strict=False)
    except Exception as exc:
        logger.exception("plan_research: failed to parse query plan JSON: %s", exc)
        raise LLMStructuredOutputError(
            f"Supervisor failed to parse structured response: {exc}",
            node="supervisor",
            original_error=exc,
        ) from exc

    if not isinstance(parsed, dict):
        raise LLMStructuredOutputError(
            f"Supervisor expected JSON object, got {type(parsed).__name__}",
            node="supervisor",
        )

    needs_clarification = parsed.get("needs_clarification", False)
    clarification_question = parsed.get("clarification_question", "")
    raw_aspects = [str(a).strip() for a in (parsed.get("required_aspects") or []) if str(a).strip()]
    if is_comparison_query(query):
        # Ensure all core comparison aspects are included
        required_aspects = list(default_aspects)
        for a in raw_aspects:
            if a.lower() not in {x.lower() for x in required_aspects}:
                required_aspects.append(a)
        required_aspects = required_aspects[:7]
    else:
        required_aspects = raw_aspects or default_aspects

    queries = parsed.get("queries", [])
    raw_q_aspects = parsed.get("query_aspects") if isinstance(parsed.get("query_aspects"), dict) else {}
    query_aspect_map: dict[str, str] = {}

    if not needs_clarification:
        queries = [str(q).strip() for q in queries if str(q).strip()][:4]
        if not queries:
            queries = [query]

        # Prioritize head-to-head empirical papers on comparison queries
        if is_comparison_query(query):
            for emp_q in build_comparison_empirical_queries(query):
                if emp_q.lower() not in {q.lower() for q in queries}:
                    queries.append(emp_q)
                    query_aspect_map[emp_q] = "accuracy/empirical evidence"
            queries = queries[:6]

        for q in queries:
            if q not in query_aspect_map:
                mapped = str(raw_q_aspects.get(q) or "").strip()
                query_aspect_map[q] = (
                    mapped if mapped in required_aspects else classify_aspect(q, required_aspects)
                )

    result = {
        "needs_clarification": needs_clarification,
        "clarification_question": clarification_question,
        "required_aspects": required_aspects,
        "queries": queries,
        "query_aspect_map": query_aspect_map,
    }

    await cache.set("llm", cache_key, result)
    logger.info(f"plan_research: result: {result}")
    return result


async def supervisor(state: ResearchState) -> dict[str, Any]:
    """Act as the initial planner for the research graph."""
    query = state.get("query", "")
    iteration = state.get("iteration", 0)

    if iteration == 0:
        logger.info("supervisor: planning initial research queries")
        with track_llm_node("supervisor") as tracker:
            try:
                plan_result = await plan_research(query)
            except LLMCallError:
                raise

        if plan_result.get("needs_clarification"):
            return {
                "needs_clarification": True,
                "clarification_question": plan_result["clarification_question"],
                "required_aspects": plan_result.get("required_aspects") or [],
                "llm_stats": tracker.delta,
                "status": "awaiting_human_review",
                "next": "human_review",
            }

        loop_logger.info(
            json.dumps(
                {
                    "event": "iteration_queries_planned",
                    "iteration": 1,
                    "derived_from": "supervisor_plan_prompt",
                    "required_aspects": plan_result.get("required_aspects", []),
                    "queries": plan_result["queries"],
                }
            )
        )
        return {
            "search_queries": plan_result["queries"],
            "attempted_queries": plan_result["queries"],
            "required_aspects": plan_result.get("required_aspects") or get_default_aspects(query),
            "query_aspect_map": plan_result.get("query_aspect_map") or {},
            "needs_clarification": False,
            "clarification_question": "",
            "llm_stats": tracker.delta,
            "status": "searching",
            "iteration": 1,
            "next": "web_searcher",
        }

    logger.warning("supervisor: called after initialization, routing to writer")
    return {"next": "writer"}
