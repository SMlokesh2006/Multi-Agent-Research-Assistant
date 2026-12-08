"""Unit and integration tests for structured citations and the Critic revision loop."""

from __future__ import annotations

import re
import sys
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from langgraph.graph import END

import src.graph as graph_mod
from src.agents.content_reader import chunk_text
from src.agents.critic import (
    ClaimSupportCheck,
    CritiqueIssue,
    CritiqueOutput,
    compute_citation_support_rate,
    critic,
    extract_cited_chunks_for_draft,
)
from src.agents.writer import (
    build_references_section,
    finalize_report,
    validate_and_format_citations,
    writer,
)
from src.graph import WRITER, create_graph, route_after_critic
from src.persistence import SessionManager
from src.state import (
    EvidenceChunk,
    SourceDocument,
    create_initial_state,
    merge_evidence,
    merge_sources,
)
from src.utils.cache import ResponseCache


class TestSourceDeduplicationAndReducers:
    """Tests for source-agnostic deduplication and parallel Send-branch merging."""

    def test_merge_sources_deduplicates_normalized_urls_and_resolves_collisions(self):
        branch_a = {
            "S1": SourceDocument(
                source_id="S1",
                source_type="web",
                title="Page A",
                url="https://Example.COM/article/",
            ).to_dict(),
            "S2": SourceDocument(
                source_id="S2",
                source_type="web",
                title="",
                url="https://shared.org/post?utm_source=twitter&id=42",
            ).to_dict(),
        }
        branch_b = {
            "S1": SourceDocument(
                source_id="S1",
                source_type="web",
                title="Shared Post Title",
                url="https://shared.org/post?id=42",
            ).to_dict(),
            "S2": SourceDocument(
                source_id="S2",
                source_type="web",
                title="Page C",
                url="https://other.org/page-c",
            ).to_dict(),
        }

        merged = merge_sources(branch_a, branch_b)

        assert len(merged) == 3
        assert merged["S1"]["url"] == "https://Example.COM/article/"
        # S2 deduplicated and enriched with missing title from branch_b
        assert merged["S2"]["title"] == "Shared Post Title"
        # Colliding S2 from branch_b was reassigned without overwriting
        assert merged["S3"]["source_id"] == "S3"
        assert merged["S3"]["url"] == "https://other.org/page-c"

    def test_merge_sources_deduplicates_arxiv_and_edgar_by_id(self):
        left = {
            "S1": SourceDocument(
                source_id="S1",
                source_type="arxiv",
                title="Paper",
                url="https://arxiv.org/abs/2401.00001",
                metadata={"arxiv_id": "2401.00001"},
            ).to_dict(),
            "S2": SourceDocument(
                source_id="S2",
                source_type="edgar",
                title="10-K",
                url="https://www.sec.gov/Archives/edgar/123",
                metadata={"accession_number": "0000320193-24-000123"},
            ).to_dict(),
        }
        right = {
            "S1": SourceDocument(
                source_id="S1",
                source_type="arxiv",
                title="Paper Mirror",
                url="https://arxiv.org/pdf/2401.00001",
                metadata={"arxiv_id": "2401.00001"},
            ).to_dict(),
            "S2": SourceDocument(
                source_id="S2",
                source_type="edgar",
                title="10-K Alt URL",
                url="https://sec.gov/other",
                metadata={"accession_number": "0000320193-24-000123"},
            ).to_dict(),
        }

        merged = merge_sources(left, right)
        assert len(merged) == 2

    def test_merge_evidence_handles_parallel_branches_without_overwrite(self):
        left = {
            "S1-C1": EvidenceChunk("S1-C1", "S1", "Alpha text").to_dict(),
        }
        right = {
            # Duplicate chunk text for same source should be skipped
            "S1-C9": EvidenceChunk("S1-C9", "S1", "Alpha text").to_dict(),
            # Colliding chunk_id with distinct text should be renumbered
            "S1-C1": EvidenceChunk("S1-C1", "S1", "Beta text").to_dict(),
            "S2-C1": EvidenceChunk("S2-C1", "S2", "Gamma text").to_dict(),
        }

        merged = merge_evidence(left, right)
        assert len(merged) == 3
        assert merged["S1-C1"]["text"] == "Alpha text"
        assert merged["S1-C2"]["text"] == "Beta text"
        assert merged["S2-C1"]["text"] == "Gamma text"

    def test_chunk_text_splits_into_quotable_chunks(self):
        long_text = "\n\n".join([f"Paragraph {i}. " + ("word " * 80) for i in range(5)])
        chunks = chunk_text(long_text, source_id="S1", chunk_size=500, overlap=50)
        assert len(chunks) > 1
        assert all(c.source_id == "S1" for c in chunks)
        assert chunks[0].chunk_id == "S1-C1"
        assert all(len(c.text) <= 550 for c in chunks)


class TestCitationValidationAndReferences:
    """Tests for Writer citation validation and code-built References."""

    def test_unknown_citations_are_stripped_and_flagged(self):
        sources = {
            "S1": SourceDocument("S1", "web", "Valid Source", "https://valid.example.com").to_dict(),
            "S2": SourceDocument("S2", "arxiv", "ArXiv Paper", "https://arxiv.org/abs/2501.0001", metadata={"arxiv_id": "2501.0001"}).to_dict(),
        }
        evidence = {
            "S1-C1": EvidenceChunk("S1-C1", "S1", "Fact one.").to_dict(),
            "S2-C1": EvidenceChunk("S2-C1", "S2", "Fact two.").to_dict(),
        }
        draft = (
            "# Research Report: Demo\n\n"
            "Claim one is true [S1-C1]. Hallucinated claim [S99]. "
            "Bad chunk [S1-C42]. Multi [S2, S77].\n\n"
            "## References\n\n- [S99] Fake LLM Ref"
        )

        final_report, meta = finalize_report(draft, sources=sources, evidence=evidence)

        assert "[S99]" not in final_report
        assert "[S1-C42]" not in final_report
        assert "[S77]" not in final_report
        assert "[S1-C1]" in final_report
        assert "[S2]" in final_report
        assert "Fake LLM Ref" not in final_report
        assert meta["cited_source_ids"] == ["S1", "S2"]
        assert set(meta["invalid_citations"]) == {"S99", "S1-C42", "S77"}
        assert "- [S1] Valid Source. https://valid.example.com" in final_report
        assert "arXiv:2501.0001." in final_report

    def test_validate_preserves_markdown_links_and_non_citation_brackets(self):
        sources = {"S1": SourceDocument("S1", "web", "Doc", "https://example.com").to_dict()}
        draft = "See [this link](https://example.com) and [Unsupported] claim [S1]."
        cleaned, cited, invalid = validate_and_format_citations(draft, sources=sources)
        assert "[this link](https://example.com)" in cleaned
        assert "[Unsupported]" in cleaned
        assert cited == ["S1"]
        assert invalid == []

    def test_build_references_section_only_includes_cited_sources(self):
        sources = {
            "S1": SourceDocument("S1", "web", "Used", "https://used.com").to_dict(),
            "S2": SourceDocument("S2", "web", "Unused", "https://unused.com").to_dict(),
        }
        refs = build_references_section(["S1"], sources)
        assert "[S1] Used. https://used.com" in refs
        assert "Unused" not in refs


class TestCriticRoutingAndNode:
    """Tests for Critic conditional routing and structured evaluation."""

    def test_route_after_critic_approve_ends(self):
        state = {
            "critique_history": [{"verdict": "approve", "overall_score": 9}],
            "revision_count": 0,
            "max_revisions": 2,
        }
        assert route_after_critic(state) == END

    def test_route_after_critic_revise_loops_under_cap(self):
        state = {
            "critique_history": [{"verdict": "revise", "overall_score": 5}],
            "revision_count": 1,
            "max_revisions": 2,
        }
        assert route_after_critic(state) == WRITER

    def test_route_after_critic_stops_at_max_revisions(self):
        state = {
            "critique_history": [{"verdict": "revise", "overall_score": 5}],
            "revision_count": 2,
            "max_revisions": 2,
        }
        assert route_after_critic(state) == END

    async def test_critic_sends_only_cited_chunks_and_computes_support_rate(self, monkeypatch, tmp_path):
        draft = "Claim A is proven [S1-C1]. Claim B is stretched [S1-C2].\n\n## References\n- [S1] Doc"
        evidence = {
            "S1-C1": EvidenceChunk("S1-C1", "S1", "Proven fact A").to_dict(),
            "S1-C2": EvidenceChunk("S1-C2", "S1", "Partial context B").to_dict(),
            "S2-C1": EvidenceChunk("S2-C1", "S2", "UNRELATED_UNCITED_CHUNK").to_dict(),
        }

        cited_ids, cited_sources = extract_cited_chunks_for_draft(draft, evidence)
        assert cited_ids == ["S1-C1", "S1-C2"]
        assert cited_sources == ["S1"]

        captured_prompts: list[str] = []

        class FakeStructuredLLM:
            async def ainvoke(self, prompt: str):
                captured_prompts.append(prompt)
                return CritiqueOutput(
                    overall_score=6,
                    verdict="revise",
                    issues=[
                        CritiqueIssue(
                            type="unsupported_claim",
                            location="Claim B",
                            explanation="Chunk does not support full claim",
                            suggested_fix="Qualify Claim B",
                        )
                    ],
                    claim_checks=[
                        ClaimSupportCheck(claim="Claim A", cited_ids=["S1-C1"], support="supported"),
                        ClaimSupportCheck(claim="Claim B", cited_ids=["S1-C2"], support="partial"),
                    ],
                )

        fake_llm = MagicMock()
        fake_llm.with_structured_output.return_value = FakeStructuredLLM()

        critic_mod = sys.modules["src.agents.critic"]
        temp_cache = ResponseCache(db_path=str(tmp_path / "cache.db"))
        monkeypatch.setattr(critic_mod, "_build_llm", lambda: fake_llm)
        monkeypatch.setattr(critic_mod, "get_cache", lambda **kw: temp_cache)

        state = create_initial_state("Test query", max_revisions=2)
        state["report"] = draft
        state["evidence"] = evidence
        state["draft_version"] = 1

        out = await critic(state)

        assert len(captured_prompts) == 1
        assert "Proven fact A" in captured_prompts[0]
        assert "UNRELATED_UNCITED_CHUNK" not in captured_prompts[0]
        assert out["citation_support_rate"] == pytest.approx(0.5)
        assert out["next"] == "writer"
        assert out["critique_history"][0]["verdict"] == "revise"

    def test_compute_citation_support_rate(self):
        checks = [
            ClaimSupportCheck(claim="C1", cited_ids=["S1-C1"], support="supported"),
            ClaimSupportCheck(claim="C2", cited_ids=["S1-C2"], support="supported"),
            ClaimSupportCheck(claim="C3", cited_ids=["S2-C1"], support="unsupported"),
        ]
        assert compute_citation_support_rate(checks, ["S1", "S2"], "revise") == pytest.approx(
            2 / 3, rel=1e-3
        )

    async def test_writer_revision_mode_targets_issues_and_increments_revision(self, monkeypatch, tmp_path):
        captured_prompts: list[str] = []

        class FakeLLM:
            async def ainvoke(self, prompt: str):
                captured_prompts.append(prompt)
                return SimpleNamespace(
                    content="# Research Report: Q\n\n## Executive Summary\nRevised 42% fact [S1-C1]."
                )

        writer_mod = sys.modules["src.agents.writer"]
        temp_cache = ResponseCache(db_path=str(tmp_path / "cache.db"))
        monkeypatch.setattr(writer_mod, "_build_llm", lambda: FakeLLM())
        monkeypatch.setattr(writer_mod, "get_cache", lambda **kw: temp_cache)

        state = create_initial_state("Q", max_revisions=2)
        state["sources"] = {
            "S1": SourceDocument("S1", "web", "Source 1", "https://s1.example.com").to_dict()
        }
        state["evidence"] = {
            "S1-C1": EvidenceChunk("S1-C1", "S1", "42% improvement observed.").to_dict()
        }
        state["analysis"] = {"key_findings": [], "conflicts": [], "knowledge_gaps": []}
        state["report"] = "# Research Report: Q\n\nOld draft [S1-C1].\n\n## References\n- [S1] Source 1"
        state["draft_version"] = 1
        state["revision_count"] = 0
        state["critique_history"] = [
            {
                "overall_score": 5,
                "verdict": "revise",
                "issues": [
                    {
                        "type": "missing_coverage",
                        "location": "Executive Summary",
                        "explanation": "Missing exact percentage",
                        "suggested_fix": "Add 42% metric",
                    }
                ],
            }
        ]

        out = await writer(state)

        assert "PREVIOUS DRAFT" in captured_prompts[0]
        assert "Add 42% metric" in captured_prompts[0]
        assert out["draft_version"] == 2
        assert out["revision_count"] == 1
        assert "[S1-C1]" in out["report"]
        assert "- [S1] Source 1. https://s1.example.com" in out["report"]


class TestPersistenceAndGraphIntegration:
    """Tests for SQLite source/evidence persistence and mocked end-to-end graph execution."""

    async def test_session_manager_persists_sources_evidence_and_support_rate(self, tmp_path):
        db_path = str(tmp_path / "memory.db")
        mgr = SessionManager(db_path=db_path)

        sources = {"S1": SourceDocument("S1", "web", "Test", "https://test.com").to_dict()}
        evidence = {"S1-C1": EvidenceChunk("S1-C1", "S1", "Evidence body").to_dict()}

        await mgr.save_session(
            thread_id="t-1",
            query="Test query",
            status="complete",
            report="# Report [S1]",
            sources=sources,
            evidence=evidence,
            citation_support_rate=0.875,
        )

        loaded = await mgr.get_session("t-1")
        assert loaded is not None
        assert loaded.sources == sources
        assert loaded.evidence == evidence
        assert loaded.citation_support_rate == pytest.approx(0.875)

    async def test_end_to_end_graph_with_mocked_agents_cites_only_valid_sources(self, monkeypatch):
        async def mock_supervisor(state):
            return {
                "search_queries": ["query alpha", "query beta"],
                "needs_clarification": False,
                "status": "searching",
                "iteration": 1,
                "next": "web_searcher",
            }

        async def mock_web_searcher(state):
            q = state.get("query", "")
            if "alpha" in q:
                return {
                    "search_results": [
                        {"url": "https://a.example.com", "title": "Alpha Doc", "snippet": "A", "score": 0.9}
                    ],
                    "sources": {
                        "S1": SourceDocument("S1", "web", "Alpha Doc", "https://a.example.com").to_dict(),
                    },
                    "status": "search_complete",
                    "errors": [],
                }
            return {
                "search_results": [
                    {"url": "https://b.example.com", "title": "Beta Doc", "snippet": "B", "score": 0.8}
                ],
                "sources": {
                    # Intentionally collide on S1 across parallel Send branch
                    "S1": SourceDocument("S1", "web", "Beta Doc", "https://b.example.com").to_dict(),
                },
                "status": "search_complete",
                "errors": [],
            }

        async def mock_content_reader(state):
            evidence = {}
            for sid in sorted(state["sources"].keys()):
                cid = f"{sid}-C1"
                evidence[cid] = EvidenceChunk(cid, sid, f"Evidence from {sid}").to_dict()
            return {
                "scraped_content": [
                    {"url": s["url"], "title": s["title"], "raw_content": "text", "summary": "sum", "source_id": sid}
                    for sid, s in state["sources"].items()
                ],
                "evidence": evidence,
                "status": "content_read_complete",
                "errors": [],
            }

        async def mock_analyst(state):
            cids = sorted(state["evidence"].keys())
            return {
                "analysis": {
                    "key_findings": [
                        {"claim": "Finding", "evidence": "Ev", "cited_chunk_ids": cids, "confidence": 0.9}
                    ],
                    "conflicts": [],
                    "knowledge_gaps": [],
                    "follow_up_queries": [],
                },
                "status": "analysis_complete",
                "errors": [],
            }

        writer_calls = {"count": 0}

        async def mock_writer(state):
            writer_calls["count"] += 1
            sources = state["sources"]
            evidence = state["evidence"]
            if writer_calls["count"] == 1:
                # First draft includes an unknown citation [S99] to verify stripping
                raw = "# Research Report\n\nAlpha [S1-C1] and fake [S99]."
                final, _ = finalize_report(raw, sources=sources, evidence=evidence)
                return {
                    "report": final,
                    "draft_version": 1,
                    "revision_count": 0,
                    "status": "report_complete",
                }
            raw = "# Research Report\n\nAlpha [S1-C1] and Beta [S2-C1]."
            final, _ = finalize_report(raw, sources=sources, evidence=evidence)
            return {
                "report": final,
                "draft_version": 2,
                "revision_count": 1,
                "status": "revision_complete",
            }

        critic_calls = {"count": 0}

        async def mock_critic(state):
            critic_calls["count"] += 1
            if critic_calls["count"] == 1:
                return {
                    "critique": "Needs S2 coverage",
                    "critique_history": [
                        {
                            "draft_version": 1,
                            "overall_score": 5,
                            "verdict": "revise",
                            "issues": [{"type": "missing_coverage", "location": "Body", "explanation": "Add S2", "suggested_fix": "Cite S2"}],
                            "claim_checks": [{"claim": "Alpha", "cited_ids": ["S1-C1"], "support": "supported"}],
                            "citation_support_rate": 1.0,
                        }
                    ],
                    "citation_support_rate": 1.0,
                    "status": "revision_requested",
                    "next": "writer",
                }
            return {
                "critique": "Approved",
                "critique_history": [
                    {
                        "draft_version": 2,
                        "overall_score": 9,
                        "verdict": "approve",
                        "issues": [],
                        "claim_checks": [
                            {"claim": "Alpha", "cited_ids": ["S1-C1"], "support": "supported"},
                            {"claim": "Beta", "cited_ids": ["S2-C1"], "support": "supported"},
                        ],
                        "citation_support_rate": 1.0,
                    }
                ],
                "citation_support_rate": 1.0,
                "status": "critic_complete",
                "next": "__end__",
            }

        async def mock_source_selector(state):
            return {
                "source_plan": [
                    {"query": q, "sources": ["web"]} for q in state.get("search_queries", [])
                ]
            }

        monkeypatch.setattr(graph_mod, "supervisor", mock_supervisor)
        monkeypatch.setattr(graph_mod, "source_selector", mock_source_selector)
        monkeypatch.setattr(graph_mod, "web_searcher", mock_web_searcher)
        monkeypatch.setattr(graph_mod, "content_reader", mock_content_reader)
        monkeypatch.setattr(graph_mod, "analyst", mock_analyst)
        monkeypatch.setattr(graph_mod, "writer", mock_writer)
        monkeypatch.setattr(graph_mod, "critic", mock_critic)

        compiled = create_graph(checkpointer=None)
        initial = create_initial_state("Test integration", max_iterations=1, max_revisions=2)
        final_state = await compiled.ainvoke(initial)

        assert writer_calls["count"] == 2
        assert critic_calls["count"] == 2
        assert len(final_state["sources"]) == 2
        assert set(final_state["sources"].keys()) == {"S1", "S2"}
        assert final_state["revision_count"] == 1
        assert final_state["citation_support_rate"] == pytest.approx(1.0)

        report = final_state["report"]
        assert "[S99]" not in report
        cited_in_report = re.findall(r"\[(S\d+)(?:-C\d+)?\]", report)
        assert cited_in_report
        assert all(sid in final_state["sources"] for sid in cited_in_report)
        assert "Alpha Doc. https://a.example.com" in report
        assert "Beta Doc. https://b.example.com" in report
