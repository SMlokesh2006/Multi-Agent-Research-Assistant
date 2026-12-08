"""FastAPI server for the Multi-Agent Research Assistant.

Endpoints:
- POST   /research               — start a new research session
- GET    /research/{id}/stream    — SSE stream of graph updates
- POST   /research/{id}/feedback  — submit HITL feedback
- GET    /research/{id}/status    — check session status
- GET    /sessions                — list past research sessions
- GET    /health                  — health check
- /                               — serve frontend static files
"""

from __future__ import annotations

import asyncio
import json
import logging
import uuid
from collections import defaultdict
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from sse_starlette.sse import EventSourceResponse

from src.config import settings
from src.agents.writer import renumber_citations
from src.graph import create_graph
from src.persistence import get_checkpointer, get_session_manager
from src.state import SourceType, create_initial_state, empty_llm_stats
from src.utils.llm import LLMCallError, llm_run_context, validate_startup_models

logger = logging.getLogger(__name__)


# ── Request / Response models ────────────────────────────────


class ResearchRequest(BaseModel):
    """Request body for starting a new research session."""

    query: str = Field(..., min_length=3, max_length=2000, description="The research question")
    max_iterations: int = Field(default=3, ge=1, le=10, description="Maximum research iterations")
    sources: list[SourceType] | None = Field(
        default=None,
        description="Optional forced sources (e.g. ['arxiv', 'edgar', 'web']); defaults to auto-select",
    )


class FeedbackRequest(BaseModel):
    """Request body for submitting HITL feedback."""

    feedback: str = Field(..., min_length=1, max_length=5000, description="Human feedback text")


class ResearchResponse(BaseModel):
    """Response for a newly created research session."""

    thread_id: str
    query: str
    status: str = "started"


class SessionStatusResponse(BaseModel):
    """Response for session status queries."""

    thread_id: str
    query: str
    status: str
    report: str = ""
    created_at: float
    updated_at: float
    citation_support_rate: float = 0.0
    citation_coverage: float = 0.0
    degraded: bool = False
    degraded_reasons: list[str] = Field(default_factory=list)
    llm_stats: dict[str, Any] = Field(default_factory=empty_llm_stats)
    sources: dict[str, dict] = Field(default_factory=dict)
    evidence: dict[str, dict] = Field(default_factory=dict)


class HealthResponse(BaseModel):
    """Health check response."""

    status: str = "healthy"
    version: str = "0.1.0"


# ── In-memory tracking of active research tasks ──────────────

_active_tasks: dict[str, asyncio.Task] = {}
_event_queues: dict[str, set[asyncio.Queue]] = defaultdict(set)


# ── Lifespan ─────────────────────────────────────────────────


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialize persistence on startup, validate Gemini models, cleanup on shutdown."""
    logger.info("Starting Multi-Agent Research Assistant server")
    await validate_startup_models()
    # Initialize checkpointer and session manager eagerly
    await get_checkpointer()
    get_session_manager()
    yield
    # Cancel any running research tasks
    for task in _active_tasks.values():
        task.cancel()
    from src.persistence import close_checkpointer

    await close_checkpointer()
    logger.info("Server shutdown complete")


# ── App setup ────────────────────────────────────────────────

app = FastAPI(
    title="Multi-Agent Research Assistant",
    description="AI-powered research pipeline with LangGraph, Gemini Flash, and Tavily",
    version="0.1.0",
    lifespan=lifespan,
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.server.cors_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── Background research runner ───────────────────────────────


async def _broadcast_sse(thread_id: str, event_type: str, data: dict[str, Any]) -> None:
    """Broadcast an SSE event payload to all queues subscribed to ``thread_id``."""
    if thread_id in _event_queues:
        payload = {"type": event_type, "data": data}
        for queue in _event_queues[thread_id]:
            await queue.put(payload)


async def _run_research_background(
    thread_id: str,
    query: str,
    max_iterations: int,
    initial_input: Any = None,
    forced_sources: list[SourceType] | None = None,
) -> None:
    """Execute the research graph in the background.

    Updates the session record and broadcasts updates to connected SSE clients.
    """
    session_mgr = get_session_manager()
    with llm_run_context() as run_tracker:
        try:
            checkpointer = await get_checkpointer()
            graph = create_graph(checkpointer=checkpointer)

            config = {"configurable": {"thread_id": thread_id}}

            # If no initial_input, this is a fresh start
            if initial_input is None:
                initial_input = create_initial_state(
                    query,
                    max_iterations=max_iterations,
                    forced_sources=forced_sources,
                )

            last_state = initial_input
            max_revisions = (
                initial_input.get("max_revisions", settings.research.max_revisions)
                if isinstance(initial_input, dict)
                else settings.research.max_revisions
            )
            current_revision_count = 0

            # Stream graph updates and broadcast to queues
            async for event in graph.astream(initial_input, config=config, stream_mode="updates"):
                for node_name, node_output in event.items():
                    # Skip internal LangGraph events like __interrupt__
                    if node_name.startswith("__"):
                        continue
                    last_state = node_output
                    if isinstance(node_output, dict) and "revision_count" in node_output:
                        current_revision_count = int(node_output["revision_count"])

                    sse_event = _map_node_to_sse_event(node_name, node_output)
                    await _broadcast_sse(thread_id, sse_event["type"], sse_event["data"])

                    # Emit Critic lifecycle events for the bounded revision loop
                    if node_name == "writer":
                        draft_ver = (
                            node_output.get("draft_version", 1)
                            if isinstance(node_output, dict)
                            else 1
                        )
                        await _broadcast_sse(
                            thread_id,
                            "critic_started",
                            {
                                "node": "critic",
                                "agent": "Critic",
                                "draft_version": draft_ver,
                                "message": f"Reviewing draft v{draft_ver}...",
                            },
                        )
                    elif node_name == "gap_checker" and isinstance(node_output, dict):
                        exit_reason = node_output.get("loop_exit_reason")
                        if exit_reason:
                            await _broadcast_sse(
                                thread_id,
                                "loop_exit",
                                {
                                    "node": "gap_checker",
                                    "agent": "Gap Checker",
                                    "exit_reason": exit_reason,
                                    "message": f"Research loop exited: {exit_reason}",
                                },
                            )
                    elif node_name == "critic" and isinstance(node_output, dict):
                        history = node_output.get("critique_history") or []
                        latest = history[-1] if history and isinstance(history[-1], dict) else {}
                        score = latest.get("overall_score", 0)
                        verdict = latest.get(
                            "verdict",
                            "error" if node_output.get("degraded") else "revise",
                        )
                        issues = latest.get("issues") or []
                        issue_count = len(issues)
                        support_rate = node_output.get("citation_support_rate", 0.0)
                        coverage = node_output.get("citation_coverage", 0.0)
                        is_degraded_step = bool(node_output.get("degraded")) or verdict == "error"
                        reasons = list(node_output.get("degraded_reasons") or [])

                        await _broadcast_sse(
                            thread_id,
                            "critic_verdict",
                            {
                                "node": "critic",
                                "agent": "Critic",
                                "score": score,
                                "verdict": verdict,
                                "degraded": is_degraded_step,
                                "degraded_reasons": reasons,
                                "issue_count": issue_count,
                                "citation_support_rate": support_rate,
                                "citation_coverage": coverage,
                                "message": (
                                    f"Critic failed — verdict=error ({'; '.join(reasons) or latest.get('error', 'unknown error')})"
                                    if verdict == "error"
                                    else f"Score {score}/10 — {verdict} "
                                    f"({issue_count} issue{'s' if issue_count != 1 else ''}, "
                                    f"support {support_rate:.0%}, coverage {coverage:.0%})"
                                ),
                            },
                        )

                        if is_degraded_step:
                            await _broadcast_sse(
                                thread_id,
                                "degraded",
                                {
                                    "node": "critic",
                                    "agent": "Critic",
                                    "reasons": reasons,
                                    "message": "; ".join(reasons) or "Run marked degraded after Critic error",
                                },
                            )

                        if verdict == "revise" and current_revision_count < max_revisions:
                            await _broadcast_sse(
                                thread_id,
                                "revision_started",
                                {
                                    "node": "writer",
                                    "agent": "Writer",
                                    "revision": current_revision_count + 1,
                                    "issue_count": issue_count,
                                    "message": (
                                        f"Revision {current_revision_count + 1} started "
                                        f"({issue_count} issues to address)"
                                    ),
                                },
                            )

            # ── Check if graph paused for HITL interrupt ─────────
            graph_state = await graph.aget_state(config)
            is_interrupted = bool(graph_state.next)
            state_values = dict(graph_state.values or {})

            if is_interrupted:
                # Graph is paused at interrupt_before (human_review node).
                # Send a human_review event so the frontend shows the HITL modal,
                # then exit WITHOUT sending "complete".
                logger.info("Research paused for human review: %s", thread_id)

                analysis = state_values.get("analysis") or {}
                messages = state_values.get("messages", [])

                reason = state_values.get("clarification_question")
                if not reason:
                    reason = "The research agents need your input to proceed."
                    if messages and hasattr(messages[-1], "content"):
                        msg_content = messages[-1].content
                        if isinstance(msg_content, str) and "Human review requested:" in msg_content:
                            reason = msg_content.split("Human review requested:")[-1].strip()

                await _broadcast_sse(
                    thread_id,
                    "human_review",
                    {
                        "node": "human_review",
                        "agent": "Reviewer",
                        "status": "awaiting_human_review",
                        "message": "Awaiting Human Review",
                        "reason": reason,
                        "conflicts": analysis.get("conflicts", []),
                        "findings": analysis.get("key_findings", []),
                        "gaps": analysis.get("knowledge_gaps", []),
                    },
                )

                await session_mgr.save_session(
                    thread_id=thread_id,
                    query=query,
                    status="awaiting_human_review",
                    metadata={
                        "iteration": state_values.get("iteration", 0),
                        "llm_stats": state_values.get("llm_stats") or run_tracker.to_dict(),
                    },
                    sources=state_values.get("sources") or {},
                    evidence=state_values.get("evidence") or {},
                    citation_support_rate=float(state_values.get("citation_support_rate", 0.0)),
                )
                # Do NOT send "complete" — the graph is paused, not done
                return

            # ── Graph completed normally (or failed empty-evidence guard) ─
            final_state = state_values or (last_state if isinstance(last_state, dict) else {})
            llm_stats = final_state.get("llm_stats") or run_tracker.to_dict()
            if final_state.get("status") == "failed":
                err_msg = "; ".join(final_state.get("errors") or ["No evidence retrieved"])
                await session_mgr.save_session(
                    thread_id=thread_id,
                    query=query,
                    status="failed",
                    metadata={"error": err_msg, "llm_stats": llm_stats},
                    sources=final_state.get("sources") or {},
                    evidence={},
                    citation_support_rate=0.0,
                )
                await _broadcast_sse(
                    thread_id,
                    "error",
                    {"message": err_msg, "status": "failed", "llm_stats": llm_stats},
                )
                return

            report = final_state.get("report", "")
            sources = final_state.get("sources") or {}
            evidence = final_state.get("evidence") or {}
            citation_map: dict[str, int] = {}
            if report and sources:
                report, citation_map = renumber_citations(report, sources)
                await _broadcast_sse(
                    thread_id,
                    "report",
                    {"node": "writer", "agent": "Writer", "content": report, "citation_map": citation_map},
                )
            retrieval_stats = final_state.get("retrieval_stats") or {
                "retrieved_sources": len(sources),
                "cited_sources": len(citation_map),
            }
            logger.info(
                "Run retrieval summary (%s): retrieved=%d, cited=%d",
                thread_id,
                retrieval_stats.get("retrieved_sources", len(sources)),
                retrieval_stats.get("cited_sources", len(citation_map)),
            )

            per_node_failures = (llm_stats or {}).get("per_node_failures") or {}
            degraded_reasons = list(final_state.get("degraded_reasons") or [])
            degraded = bool(final_state.get("degraded")) or bool(
                per_node_failures.get("analyst") or per_node_failures.get("critic")
            )
            if per_node_failures.get("analyst") and not any(
                "analyst" in r.lower() for r in degraded_reasons
            ):
                degraded_reasons.append("Analyst step failed")
            if per_node_failures.get("critic") and not any(
                "critic" in r.lower() for r in degraded_reasons
            ):
                degraded_reasons.append("Critic step failed")

            status = "degraded" if degraded else "complete"
            citation_support_rate = float(final_state.get("citation_support_rate", 0.0))
            citation_coverage = float(final_state.get("citation_coverage", 0.0))

            await session_mgr.save_session(
                thread_id=thread_id,
                query=query,
                status=status,
                report=report,
                metadata={
                    "iteration": final_state.get("iteration", 0),
                    "draft_version": final_state.get("draft_version", 1),
                    "revision_count": final_state.get("revision_count", 0),
                    "citation_support_rate": citation_support_rate,
                    "citation_coverage": citation_coverage,
                    "loop_exit_reason": final_state.get("loop_exit_reason", ""),
                    "degraded": degraded,
                    "degraded_reasons": degraded_reasons,
                    "llm_stats": llm_stats,
                    "retrieval_stats": retrieval_stats,
                    "citation_map": citation_map,
                },
                sources=sources,
                evidence=evidence,
                citation_support_rate=citation_support_rate,
                citation_coverage=citation_coverage,
            )

            # Signal completion to queues with citation accuracy & LLM telemetry
            await _broadcast_sse(
                thread_id,
                "complete",
                {
                    "message": (
                        "Research complete (degraded)"
                        if degraded
                        else "Research complete"
                    ),
                    "status": status,
                    "degraded": degraded,
                    "degraded_reasons": degraded_reasons,
                    "llm_stats": llm_stats,
                    "retrieval_stats": retrieval_stats,
                    "citation_map": citation_map,
                    "citation_support_rate": citation_support_rate,
                    "citation_coverage": citation_coverage,
                    "loop_exit_reason": final_state.get("loop_exit_reason", ""),
                    "draft_version": final_state.get("draft_version", 1),
                    "revision_count": final_state.get("revision_count", 0),
                    "sources": sources,
                },
            )

        except asyncio.CancelledError:
            logger.info("Research task cancelled: %s", thread_id)
            await session_mgr.save_session(
                thread_id=thread_id,
                query=query,
                status="cancelled",
                metadata={"llm_stats": run_tracker.to_dict()},
            )
        except Exception as e:
            logger.exception("Research task failed: %s", thread_id)
            llm_stats = run_tracker.to_dict()
            failed_node = e.node if isinstance(e, LLMCallError) else ""
            err_msg = str(e)
            await session_mgr.save_session(
                thread_id=thread_id,
                query=query,
                status="failed",
                metadata={
                    "error": err_msg,
                    "degraded": True,
                    "degraded_reasons": [err_msg],
                    "failed_node": failed_node,
                    "llm_stats": llm_stats,
                },
            )
            # Signal error to queues
            await _broadcast_sse(
                thread_id,
                "error",
                {
                    "message": err_msg,
                    "status": "failed",
                    "degraded": True,
                    "failed_node": failed_node,
                    "llm_stats": llm_stats,
                },
            )
        finally:
            _active_tasks.pop(thread_id, None)


# ── Endpoints ────────────────────────────────────────────────


@app.post("/research", response_model=ResearchResponse)
async def start_research(request: ResearchRequest) -> ResearchResponse:
    """Start a new research session.

    Creates a background task running the research graph and returns
    the thread ID for streaming and status queries.
    """
    thread_id = str(uuid.uuid4())

    # Save initial session record
    session_mgr = get_session_manager()
    await session_mgr.save_session(
        thread_id=thread_id,
        query=request.query,
        status="started",
    )

    # Launch background research task
    task = asyncio.create_task(
        _run_research_background(
            thread_id,
            request.query,
            request.max_iterations,
            forced_sources=request.sources,
        )
    )
    _active_tasks[thread_id] = task

    logger.info("Research started: %s — %s", thread_id, request.query[:80])
    return ResearchResponse(thread_id=thread_id, query=request.query)


@app.get("/research/{thread_id}/stream")
async def stream_research(thread_id: str):
    """SSE endpoint streaming real-time graph updates via broadcast queues."""

    async def event_generator():
        queue = asyncio.Queue()
        _event_queues[thread_id].add(queue)
        
        try:
            # If the task is already finished, tell the client
            session_mgr = get_session_manager()
            session = await session_mgr.get_session(thread_id)
            if not session:
                yield {"event": "message", "data": json.dumps({"type": "error", "data": {"message": "Session not found"}})}
                return

            if session.status in ["error", "failed"] and thread_id not in _active_tasks:
                meta = session.metadata or {}
                err_msg = meta.get("error", "Research failed")
                yield {
                    "event": "message",
                    "data": json.dumps(
                        {
                            "type": "error",
                            "data": {
                                "message": err_msg,
                                "status": session.status,
                                "degraded": True,
                                "llm_stats": meta.get("llm_stats", empty_llm_stats()),
                            },
                        }
                    ),
                }
                return

            if session.status in ["complete", "degraded", "cancelled"] and thread_id not in _active_tasks:
                meta = session.metadata or {}
                degraded = session.status == "degraded" or bool(meta.get("degraded"))
                yield {
                    "event": "message",
                    "data": json.dumps(
                        {
                            "type": "complete",
                            "data": {
                                "message": (
                                    "Research finished in degraded mode"
                                    if degraded
                                    else "Research already finished"
                                ),
                                "status": session.status,
                                "degraded": degraded,
                                "degraded_reasons": meta.get("degraded_reasons", []),
                                "llm_stats": meta.get("llm_stats", empty_llm_stats()),
                                "citation_support_rate": session.citation_support_rate,
                                "citation_coverage": session.citation_coverage,
                            },
                        }
                    ),
                }
                return

            # Stream from the queue
            while True:
                try:
                    # Wait for an event with a timeout to keep the connection alive
                    event = await asyncio.wait_for(queue.get(), timeout=30.0)
                    yield {"event": "message", "data": json.dumps(event)}
                    
                    if event["type"] in ["complete", "error"]:
                        break
                except asyncio.TimeoutError:
                    # Heartbeat
                    yield {"event": "ping", "data": ""}
                
        finally:
            _event_queues[thread_id].remove(queue)
            if not _event_queues[thread_id]:
                del _event_queues[thread_id]

    return EventSourceResponse(event_generator())


def _map_node_to_sse_event(node_name: str, output: dict) -> dict[str, Any]:
    """Map a graph node update to an SSE event type and payload.

    Restructures the raw graph output into the format the frontend expects:
    - ``search_results`` → ``results`` (with url/title/snippet per item)
    - ``scraped_content`` → ``pages`` (with url/title per item)
    - ``analysis`` dict → flat ``findings``, ``conflicts``, ``gaps``
    - ``report`` → ``content``
    - node name → ``agent``, status → ``message``

    Args:
        node_name: The name of the graph node that produced the update.
        output: The state update dict from the node.

    Returns:
        A dict with ``type`` and ``data`` keys for SSE serialization.
    """
    _AGENT_DISPLAY_NAMES: dict[str, str] = {
        "supervisor": "Planner",
        "source_selector": "Source Router",
        "web_searcher": "Searcher",
        "arxiv_retriever": "arXiv Retriever",
        "edgar_retriever": "SEC EDGAR Retriever",
        "content_reader": "Extractor",
        "evidence_guard": "Evidence Guard",
        "analyst": "Analyzer",
        "gap_checker": "Gap Checker",
        "critic": "Critic",
        "writer": "Writer",
        "human_review": "Reviewer",
    }

    event_map: dict[str, str] = {
        "supervisor": "status",
        "source_selector": "status",
        "web_searcher": "search_result",
        "arxiv_retriever": "content",
        "edgar_retriever": "content",
        "content_reader": "content",
        "evidence_guard": "status",
        "analyst": "analysis",
        "gap_checker": "status",
        "critic": "status",
        "writer": "report",
    }

    event_type = event_map.get(node_name, "status")

    # Build a serializable payload matching the frontend's expected schema
    data: dict[str, Any] = {
        "node": node_name,
        "agent": _AGENT_DISPLAY_NAMES.get(node_name, node_name),
    }

    if "status" in output:
        data["status"] = output["status"]
        data["message"] = output["status"].replace("_", " ").title()

    # Search results: frontend reads `data.results[]`
    if "search_results" in output:
        data["results"] = [
            {
                "url": r.get("url", ""),
                "title": r.get("title", ""),
                "snippet": r.get("snippet", r.get("content", "")),
            }
            for r in output["search_results"]
        ]

    # Scraped content: frontend reads `data.pages[]`
    if "scraped_content" in output:
        data["pages"] = [
            {
                "url": p.get("url", ""),
                "title": p.get("title", ""),
            }
            for p in output["scraped_content"]
        ]

    # Analysis: frontend reads `data.findings`, `data.conflicts`, `data.gaps`
    if "analysis" in output and isinstance(output["analysis"], dict):
        analysis = output["analysis"]
        data["findings"] = analysis.get("key_findings", [])
        data["conflicts"] = analysis.get("conflicts", [])
        data["gaps"] = analysis.get("knowledge_gaps", [])

    # Report: frontend reads `data.content`
    if "report" in output:
        data["content"] = output["report"]

    if "errors" in output:
        data["errors"] = output["errors"]

    # Human review: frontend reads `data.reason` and `data.conflicts`
    if "human_feedback" in output:
        data["human_feedback"] = output["human_feedback"]
    if node_name == "human_review" and "analysis" in output and isinstance(output["analysis"], dict):
        data["reason"] = output["analysis"].get("review_reason", "Human review requested")

    return {"type": event_type, "data": data}


@app.post("/research/{thread_id}/feedback")
async def submit_feedback(thread_id: str, request: FeedbackRequest) -> dict:
    """Submit HITL feedback to resume a paused research session.

    Resumes by launching a new background task with the feedback command.
    """
    session_mgr = get_session_manager()
    session = await session_mgr.get_session(thread_id)
    if not session:
        raise HTTPException(status_code=404, detail="Session not found")

    if thread_id in _active_tasks:
        raise HTTPException(status_code=400, detail="Research task is already running")

    from langgraph.types import Command

    # Launch background task with resume command
    task = asyncio.create_task(
        _run_research_background(
            thread_id, 
            session.query, 
            3, # default iterations
            initial_input=Command(resume=request.feedback)
        )
    )
    _active_tasks[thread_id] = task

    return {"status": "feedback_submitted", "thread_id": thread_id}


@app.get("/research/{thread_id}/status", response_model=SessionStatusResponse)
async def get_status(thread_id: str) -> SessionStatusResponse:
    """Check the current status of a research session."""
    session_mgr = get_session_manager()
    session = await session_mgr.get_session(thread_id)

    if not session:
        raise HTTPException(status_code=404, detail="Session not found")

    meta = session.metadata or {}
    return SessionStatusResponse(
        thread_id=session.thread_id,
        query=session.query,
        status=session.status,
        report=session.report,
        created_at=session.created_at,
        updated_at=session.updated_at,
        citation_support_rate=session.citation_support_rate,
        citation_coverage=session.citation_coverage,
        degraded=bool(meta.get("degraded")) or session.status == "degraded",
        degraded_reasons=list(meta.get("degraded_reasons") or []),
        llm_stats=meta.get("llm_stats") or empty_llm_stats(),
        sources=session.sources,
        evidence=session.evidence,
    )


@app.get("/sessions")
async def list_sessions(limit: int = 50, offset: int = 0) -> list[dict]:
    """List past research sessions, ordered by most recent first."""
    session_mgr = get_session_manager()
    sessions = await session_mgr.get_sessions(limit=limit, offset=offset)
    return [s.to_dict() for s in sessions]


@app.get("/health", response_model=HealthResponse)
async def health_check() -> HealthResponse:
    """Health check endpoint."""
    return HealthResponse()


# ── Static file serving (frontend) ───────────────────────────

_frontend_dir = Path(__file__).resolve().parent.parent / "frontend"
if _frontend_dir.exists():
    app.mount("/", StaticFiles(directory=str(_frontend_dir), html=True), name="frontend")


# ── Entrypoint ───────────────────────────────────────────────


def main() -> None:
    """Run the server with uvicorn."""
    import uvicorn

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(name)s | %(levelname)s | %(message)s",
    )
    uvicorn.run(
        "src.server:app",
        host=settings.server.host,
        port=settings.server.port,
        reload=True,
    )


if __name__ == "__main__":
    main()
