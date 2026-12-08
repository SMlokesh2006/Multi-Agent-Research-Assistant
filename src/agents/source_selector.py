"""Lightweight source selector — routes sub-questions to web, arXiv, and/or EDGAR.

Uses a single structured-output Gemini call with a deterministic keyword-heuristic
fallback if the LLM call fails, and supports explicit ``forced_sources`` overrides.
"""

from __future__ import annotations

import logging
import re
from typing import Any, Literal

from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.types import Send
from pydantic import BaseModel, Field

from src.config import settings
from src.state import ResearchState, SourceType
from src.utils.llm import (
    LLMBadRequestError,
    LLMModelNotFoundError,
    build_chat_model,
    invoke_llm,
    track_llm_node,
)

logger = logging.getLogger(__name__)

_VALID_SOURCES: tuple[SourceType, ...] = ("web", "arxiv", "edgar")

_ARXIV_KEYWORDS_RE = re.compile(
    r"\b(?:research|paper|papers|preprint|arxiv|method|methods|methodology|"
    r"benchmark|benchmarks|ablation|algorithm|algorithms|architecture|architectures|"
    r"neural|transformer|attention|fine-?tuning|rag|retrieval-augmented|state-of-the-art|sota|"
    r"empirical|scientific|study|studies|raft|lora|qlora|dpo|graphrag|flashattention|"
    r"knowledge\s+injection|speculative\s+decoding)\b",
    re.I,
)
_EDGAR_KEYWORDS_RE = re.compile(
    r"\b(?:company|companies|filing|filings|risk\s+factors?|revenue|revenues|"
    r"10-k|10-q|8-k|sec\b|edgar|ticker|cik|annual\s+report|quarterly\s+report|"
    r"balance\s+sheet|income\s+statement|cash\s+flow|md&a|earnings|fiscal\s+year|"
    r"inc\.|corp\.|corporation)\b",
    re.I,
)

_SOURCE_SELECT_PROMPT = """\
You are a lightweight source router for a multi-agent research assistant.
For each sub-question below, select one or more retrieval sources from:
- "web": general articles, industry blogs, documentation, news, product comparisons
- "arxiv": academic papers, algorithms, benchmarks, technical methods, scientific studies
- "edgar": public company SEC filings (10-K, 10-Q, 8-K), risk factors, revenue, corporate financials

User query: {query}

Sub-questions:
{subquestions_text}

Return the selected sources for every sub-question."""


class SubQuerySourceChoice(BaseModel):
    """Selected retrieval sources for a single sub-question."""

    query: str
    sources: list[Literal["web", "arxiv", "edgar"]] = Field(min_length=1)


class SourceSelectionPlan(BaseModel):
    """Structured source selection across all sub-questions."""

    selections: list[SubQuerySourceChoice]


def _build_llm(model: str | None = None) -> ChatGoogleGenerativeAI:
    return build_chat_model(model=model, temperature=0.0, max_output_tokens=512)


def heuristic_select_sources(subquestion: str) -> list[SourceType]:
    """Deterministic keyword-heuristic fallback for source selection."""
    text = (subquestion or "").strip()
    selected: list[SourceType] = []

    if _ARXIV_KEYWORDS_RE.search(text):
        selected.append("arxiv")
    if _EDGAR_KEYWORDS_RE.search(text):
        selected.append("edgar")
    if not selected:
        selected.append("web")

    return selected


def _normalize_forced_sources(forced: list[str] | None) -> list[SourceType]:
    if not forced:
        return []
    cleaned: list[SourceType] = []
    for item in forced:
        low = str(item).strip().lower()
        if low in _VALID_SOURCES and low not in cleaned:
            cleaned.append(low)  # type: ignore[arg-type]
    return cleaned


async def source_selector(state: ResearchState) -> dict[str, Any]:
    """Select retrieval sources (``web``, ``arxiv``, ``edgar``) per sub-question."""
    query = state.get("query", "")
    subquestions = [str(q).strip() for q in (state.get("search_queries") or []) if str(q).strip()]
    if not subquestions and query:
        subquestions = [query]

    forced = _normalize_forced_sources(state.get("forced_sources"))
    if forced:
        plan = [{"query": q, "sources": list(forced)} for q in subquestions]
        logger.info("source_selector: using forced sources %s for %d queries", forced, len(plan))
        return {"source_plan": plan, "status": "selecting_sources"}

    plan: list[dict[str, Any]] = []
    with track_llm_node("source_selector") as tracker:
        try:
            subq_text = "\n".join(f"{i}. {q}" for i, q in enumerate(subquestions, 1))
            prompt = _SOURCE_SELECT_PROMPT.format(query=query, subquestions_text=subq_text)

            raw = await invoke_llm(
                node="source_selector",
                prompt=prompt,
                build_llm=_build_llm,
                structured_schema=SourceSelectionPlan,
            )
            parsed = (
                raw
                if isinstance(raw, SourceSelectionPlan)
                else SourceSelectionPlan.model_validate(
                    raw if isinstance(raw, dict) else raw.model_dump()
                )
            )

            by_query = {item.query.strip().lower(): list(dict.fromkeys(item.sources)) for item in parsed.selections}
            for idx, q in enumerate(subquestions):
                chosen = by_query.get(q.lower())
                if not chosen and idx < len(parsed.selections):
                    chosen = list(dict.fromkeys(parsed.selections[idx].sources))
                if not chosen:
                    chosen = heuristic_select_sources(q)
                plan.append({"query": q, "sources": chosen})
            logger.info("source_selector: LLM selected sources: %s", plan)
        except (LLMModelNotFoundError, LLMBadRequestError):
            raise
        except Exception as exc:
            logger.warning("source_selector: LLM selection failed (%s), using heuristic fallback", exc)
            plan = [{"query": q, "sources": heuristic_select_sources(q)} for q in subquestions]

    return {"source_plan": plan, "status": "selecting_sources", "llm_stats": tracker.delta}


def route_after_source_selector(state: ResearchState) -> list[Send]:
    """Fan out parallel Send tasks to selected retrievers."""
    plan = state.get("source_plan") or []
    if not plan:
        queries = state.get("search_queries") or ([state["query"]] if state.get("query") else [])
        forced = _normalize_forced_sources(state.get("forced_sources"))
        plan = [
            {"query": q, "sources": forced or heuristic_select_sources(q)}
            for q in queries
        ]

    sends: list[Send] = []
    branch_counter = 0
    node_map = {
        "web": "web_searcher",
        "arxiv": "arxiv_retriever",
        "edgar": "edgar_retriever",
    }

    for entry in plan:
        q = str(entry.get("query", "")).strip()
        if not q:
            continue
        sources_for_q = list(entry.get("sources") or ["web"])
        if any(kw in q.lower() for kw in ("knowledge injection", "empirical", "benchmark")) and "arxiv" not in sources_for_q and not _normalize_forced_sources(state.get("forced_sources")):
            sources_for_q.append("arxiv")
        for src_type in sources_for_q:
            node_name = node_map.get(src_type)
            if not node_name:
                continue
            branch_counter += 1
            sends.append(
                Send(
                    node_name,
                    {
                        "query": q,
                        "branch_id": f"b{branch_counter}",
                        "required_aspects": state.get("required_aspects") or [],
                        "query_aspect_map": state.get("query_aspect_map") or {},
                    },
                )
            )

    if not sends and state.get("query"):
        sends.append(Send("web_searcher", {"query": state["query"], "branch_id": "b1"}))

    logger.info("source_selector: dispatching %d parallel retrieval branches", len(sends))
    return sends
