"""LangGraph StateGraph construction for the Multi-Agent Research Assistant.

Builds the research pipeline graph:
supervisor -> source_selector -> [web_searcher | arxiv_retriever | edgar_retriever] (parallel)
  -> content_reader -> evidence_guard -> (failed -> END | analyst)
  -> [gap_checker -> source_selector | writer]
  -> writer -> critic -> (approve / max_revisions -> END | revise -> writer)
"""

from __future__ import annotations

import json
import logging
from typing import Any

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.types import Send

from src.agents.analyst import analyst
from src.agents.arxiv_retriever import arxiv_retriever
from src.agents.content_reader import content_reader
from src.agents.critic import critic
from src.agents.edgar_retriever import edgar_retriever
from src.agents.gap_checker import gap_checker
from src.agents.human_review import human_review
from src.agents.source_selector import route_after_source_selector, source_selector
from src.agents.supervisor_fixed import supervisor
from src.agents.web_searcher import web_searcher
from src.agents.writer import renumber_citations, writer
from src.config import settings
from src.state import (
    ResearchState,
    SourceType,
    create_initial_state,
    reconcile_citation_ids,
)
from src.utils.llm import llm_run_context

logger = logging.getLogger(__name__)
loop_logger = logging.getLogger("research.loop")

# ── Node names ───────────────────────────────────────────────

SUPERVISOR = "supervisor"
SOURCE_SELECTOR = "source_selector"
WEB_SEARCHER = "web_searcher"
ARXIV_RETRIEVER = "arxiv_retriever"
EDGAR_RETRIEVER = "edgar_retriever"
CONTENT_READER = "content_reader"
EVIDENCE_GUARD = "evidence_guard"
ANALYST = "analyst"
GAP_CHECKER = "gap_checker"
WRITER = "writer"
CRITIC = "critic"
HUMAN_REVIEW = "human_review"


# ── Evidence Guard & Reconciliation ──────────────────────────


async def evidence_guard(state: ResearchState) -> dict[str, Any]:
    """Reconcile parallel citation IDs and abort if zero evidence chunks exist."""
    canonical_sources, canonical_evidence = reconcile_citation_ids(
        state.get("sources"), state.get("evidence")
    )

    if not canonical_evidence:
        logger.error("evidence_guard: No evidence retrieved across all selected sources")
        return {
            "sources": canonical_sources,
            "evidence": {},
            "status": "failed",
            "errors": ["No evidence retrieved"],
            "next": END,
        }

    return {
        "sources": canonical_sources,
        "evidence": canonical_evidence,
        "next": ANALYST,
    }


# ── Routing logic ────────────────────────────────────────────


def route_after_supervisor(state: ResearchState) -> str:
    """Route from the initial planner to human review or source selection."""
    if state.get("needs_clarification"):
        return HUMAN_REVIEW
    return SOURCE_SELECTOR


def route_after_evidence_guard(state: ResearchState) -> str:
    """Abort to END if empty evidence triggered failure, else proceed to Analyst."""
    if state.get("status") == "failed" or not state.get("evidence"):
        return END
    return ANALYST


def route_after_analyst(state: ResearchState) -> str:
    """Route after analyst. If max_iterations is 1, go directly to writer."""
    max_iterations = state.get("max_iterations", 1)
    if max_iterations <= 1:
        return WRITER
    return GAP_CHECKER


def route_after_gap_checker(state: ResearchState) -> str:
    """Route after gap_checker. Loop to source_selector if gaps found and within cap."""
    next_node = state.get("next", WRITER)
    iteration = state.get("iteration", 1)
    max_iterations = state.get("max_iterations", settings.research.max_research_iterations)
    total_sources = len(state.get("sources") or {})
    total_chunks = len(state.get("evidence") or {})
    explicit_exit = state.get("loop_exit_reason", "")

    if not explicit_exit and next_node == WEB_SEARCHER and iteration <= max_iterations:
        queries = state.get("search_queries", [])
        loop_logger.info(
            json.dumps(
                {
                    "event": "loop_continue",
                    "iteration": iteration,
                    "max_iterations": max_iterations,
                    "next_queries": queries,
                    "total_sources": total_sources,
                    "total_chunks": total_chunks,
                }
            )
        )
        return SOURCE_SELECTOR

    exit_reason = explicit_exit or (
        "no_open_gaps" if next_node != WEB_SEARCHER else "iteration_cap_reached"
    )
    loop_logger.info(
        json.dumps(
            {
                "event": "loop_exit",
                "iteration": iteration,
                "max_iterations": max_iterations,
                "exit_reason": exit_reason,
                "total_sources": total_sources,
                "total_chunks": total_chunks,
            }
        )
    )
    return WRITER


def route_after_critic(state: ResearchState) -> str:
    """Route after draft Critic: loop back to Writer if revision needed and within cap."""
    critique_history = state.get("critique_history") or []
    verdict = ""
    if critique_history and isinstance(critique_history[-1], dict):
        verdict = str(critique_history[-1].get("verdict", ""))
    elif state.get("next") == WRITER:
        verdict = "revise"

    revision_count = int(state.get("revision_count", 0))
    max_revisions = int(state.get("max_revisions", settings.research.max_revisions))

    if verdict == "revise" and revision_count < max_revisions:
        return WRITER
    return END


# ── Graph construction ───────────────────────────────────────


def create_graph(
    checkpointer: BaseCheckpointSaver | None = None,
) -> CompiledStateGraph:
    """Build and compile the research pipeline StateGraph."""
    builder = StateGraph(ResearchState)

    # ── Add nodes ────────────────────────────────────────────
    builder.add_node(SUPERVISOR, supervisor)
    builder.add_node(SOURCE_SELECTOR, source_selector)
    builder.add_node(WEB_SEARCHER, web_searcher)
    builder.add_node(ARXIV_RETRIEVER, arxiv_retriever)
    builder.add_node(EDGAR_RETRIEVER, edgar_retriever)
    builder.add_node(CONTENT_READER, content_reader)
    builder.add_node(EVIDENCE_GUARD, evidence_guard)
    builder.add_node(ANALYST, analyst)
    builder.add_node(GAP_CHECKER, gap_checker)
    builder.add_node(WRITER, writer)
    builder.add_node(CRITIC, critic)
    builder.add_node(HUMAN_REVIEW, human_review)

    # ── Entry point ──────────────────────────────────────────
    builder.add_edge(START, SUPERVISOR)

    # ── Routing & parallel retrieval fan-out ─────────────────
    builder.add_conditional_edges(
        SUPERVISOR,
        route_after_supervisor,
        {SOURCE_SELECTOR: SOURCE_SELECTOR, HUMAN_REVIEW: HUMAN_REVIEW},
    )
    builder.add_edge(HUMAN_REVIEW, SUPERVISOR)

    builder.add_conditional_edges(
        SOURCE_SELECTOR,
        route_after_source_selector,
        {
            WEB_SEARCHER: WEB_SEARCHER,
            ARXIV_RETRIEVER: ARXIV_RETRIEVER,
            EDGAR_RETRIEVER: EDGAR_RETRIEVER,
        },
    )

    # All parallel retrievers converge cleanly at CONTENT_READER -> EVIDENCE_GUARD
    builder.add_edge(WEB_SEARCHER, CONTENT_READER)
    builder.add_edge(ARXIV_RETRIEVER, CONTENT_READER)
    builder.add_edge(EDGAR_RETRIEVER, CONTENT_READER)
    builder.add_edge(CONTENT_READER, EVIDENCE_GUARD)

    builder.add_conditional_edges(
        EVIDENCE_GUARD,
        route_after_evidence_guard,
        {ANALYST: ANALYST, END: END},
    )

    builder.add_conditional_edges(
        ANALYST,
        route_after_analyst,
        {GAP_CHECKER: GAP_CHECKER, WRITER: WRITER},
    )

    builder.add_conditional_edges(
        GAP_CHECKER,
        route_after_gap_checker,
        {SOURCE_SELECTOR: SOURCE_SELECTOR, WRITER: WRITER},
    )

    # Bounded Writer <-> Critic revision loop
    builder.add_edge(WRITER, CRITIC)
    builder.add_conditional_edges(
        CRITIC,
        route_after_critic,
        {WRITER: WRITER, END: END},
    )

    # ── Compile ──────────────────────────────────────────────
    graph = builder.compile(checkpointer=checkpointer, interrupt_before=[HUMAN_REVIEW])

    logger.info("Research graph compiled (checkpointer=%s)", type(checkpointer).__name__)
    return graph


# ── Quick-run helper ─────────────────────────────────────────


async def run_research(
    query: str,
    max_iterations: int = 3,
    checkpointer: BaseCheckpointSaver | None = None,
    thread_id: str = "default",
    max_revisions: int | None = None,
    forced_sources: list[SourceType] | None = None,
) -> dict[str, Any]:
    """Run a full research pipeline for a query."""
    graph = create_graph(checkpointer=checkpointer)
    initial_state = create_initial_state(
        query,
        max_iterations=max_iterations,
        max_revisions=max_revisions,
        forced_sources=forced_sources,
    )

    config = {"configurable": {"thread_id": thread_id}}

    logger.info("Starting research for: %s", query[:100])

    with llm_run_context() as run_tracker:
        final_state = await graph.ainvoke(initial_state, config=config)

    llm_stats = final_state.get("llm_stats") or run_tracker.to_dict()
    per_node_failures = (llm_stats or {}).get("per_node_failures") or {}
    if per_node_failures.get("analyst") or per_node_failures.get("critic"):
        final_state["degraded"] = True

    report = final_state.get("report", "")
    sources = final_state.get("sources") or {}
    if report:
        report, citation_map = renumber_citations(report, sources)
        final_state["report"] = report
        final_state["citation_map"] = citation_map
    retrieval_stats = final_state.get("retrieval_stats") or {
        "retrieved_sources": len(sources),
        "cited_sources": len(final_state.get("citation_map") or {}),
    }

    logger.info(
        "Research complete — report length: %d chars, iterations: %d, revisions: %d, "
        "retrieved_vs_cited: %d/%d, degraded: %s, llm_stats: %s",
        len(report),
        final_state.get("iteration", 0),
        final_state.get("revision_count", 0),
        retrieval_stats.get("cited_sources", 0),
        retrieval_stats.get("retrieved_sources", len(sources)),
        final_state.get("degraded", False),
        llm_stats,
    )

    return final_state
