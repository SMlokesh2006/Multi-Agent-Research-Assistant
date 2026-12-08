"""Tests for arXiv, SEC EDGAR, source selection, cross-source dedup, and carry-over fixes."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from unittest.mock import MagicMock

import httpx
import pytest
from langgraph.graph import END

import src.graph as graph_mod
from src.agents.analyst import analyst
from src.agents.arxiv_retriever import arxiv_retriever, build_arxiv_queries, parse_arxiv_atom
from src.agents.critic import (
    ClaimSupportCheck,
    CritiqueOutput,
    critic,
)
from src.agents.edgar_retriever import (
    edgar_retriever,
    extract_edgar_sections,
    get_sec_user_agent,
    match_company_in_tickers,
)
from src.agents.source_selector import (
    heuristic_select_sources,
    route_after_source_selector,
    source_selector,
)
from src.agents.writer import build_references_section
from src.graph import (
    ANALYST,
    create_graph,
    evidence_guard,
    route_after_evidence_guard,
)
from src.state import (
    EvidenceChunk,
    SourceDocument,
    create_initial_state,
    merge_sources,
)
from src.utils.cache import ResponseCache
from src.utils.rate_limiter import get_rate_limiter, reset_rate_limiters

FIXTURES_DIR = Path(__file__).resolve().parent / "fixtures"


def _load_fixture(name: str) -> str:
    return (FIXTURES_DIR / name).read_text(encoding="utf-8")


# ── arXiv tests ──────────────────────────────────────────────


class TestArxivRetriever:
    def test_query_builder_supports_prefixes_and_categories(self):
        queries = build_arxiv_queries(
            "Compare retrieval augmented generation methods for enterprise benchmarks",
            categories=["cs.CL", "cs.IR"],
        )
        assert 1 <= len(queries) <= 2
        assert "all:" in queries[0]
        assert "cat:cs.CL OR cat:cs.IR" in queries[0]

        explicit = build_arxiv_queries("ti:transformer AND abs:attention", categories=["cs.AI"])
        assert len(explicit) == 1
        assert "cat:cs.AI" in explicit[0]

    def test_parse_arxiv_atom_and_zero_results(self):
        entries = parse_arxiv_atom(_load_fixture("arxiv_sample.xml"))
        assert len(entries) == 1
        e = entries[0]
        assert e["arxiv_id"] == "2401.12345"
        assert e["authors"] == ["Alice Smith", "Bob Jones"]
        assert e["published"].startswith("2024-01-22")
        assert "cs.CL" in e["categories"]
        assert e["pdf_url"].endswith("2401.12345v2")

        assert parse_arxiv_atom(_load_fixture("arxiv_empty.xml")) == []

    async def test_arxiv_retriever_creates_sources_chunks_and_uses_arxiv_bucket(
        self, monkeypatch, tmp_path
    ):
        reset_rate_limiters()
        arxiv_mod = sys.modules["src.agents.arxiv_retriever"]
        temp_cache = ResponseCache(db_path=str(tmp_path / "cache.db"))
        monkeypatch.setattr(arxiv_mod, "get_cache", lambda **kw: temp_cache)
        monkeypatch.setenv("ARXIV_FETCH_FULLTEXT", "false")

        sample_xml = _load_fixture("arxiv_sample.xml")
        seen_headers: list[dict] = []

        def handler(request: httpx.Request) -> httpx.Response:
            seen_headers.append(dict(request.headers))
            return httpx.Response(200, text=sample_xml)

        transport = httpx.MockTransport(handler)
        async with httpx.AsyncClient(transport=transport) as client:
            out = await arxiv_retriever(
                {"query": "retrieval augmented generation", "branch_id": "b1"},
                http_client=client,
            )

        assert len(out["sources"]) == 1
        sid, src = next(iter(out["sources"].items()))
        assert src["source_type"] == "arxiv"
        assert src["metadata"]["arxiv_id"] == "2401.12345"
        assert len(out["evidence"]) >= 1
        first_chunk = next(iter(out["evidence"].values()))
        assert first_chunk["source_id"] == sid
        assert first_chunk["location"] == "Abstract"
        assert "84% factual accuracy" in first_chunk["text"]
        assert seen_headers and "user-agent" in seen_headers[0]

        arxiv_bucket = get_rate_limiter(name="arxiv")
        assert arxiv_bucket.min_interval >= 3.0
        assert arxiv_bucket.total_requests >= 1


# ── SEC EDGAR tests ──────────────────────────────────────────


class TestEdgarRetriever:
    def test_missing_sec_user_agent_raises_clear_error(self, monkeypatch):
        monkeypatch.delenv("SEC_USER_AGENT", raising=False)
        with pytest.raises(ValueError, match="SEC_USER_AGENT"):
            get_sec_user_agent()

        monkeypatch.setenv("SEC_USER_AGENT", "NoEmailAgent")
        with pytest.raises(ValueError, match="contact email"):
            get_sec_user_agent()

    def test_ticker_and_company_to_cik_resolution(self):
        raw = json.loads(_load_fixture("edgar_company_tickers.json"))
        indexed = {
            "by_ticker": {
                v["ticker"]: {"cik": str(v["cik_str"]).zfill(10), "ticker": v["ticker"], "company": v["title"]}
                for v in raw.values()
            },
            "by_name": {
                v["title"].lower(): {"cik": str(v["cik_str"]).zfill(10), "ticker": v["ticker"], "company": v["title"]}
                for v in raw.values()
            },
        }
        assert match_company_in_tickers("Analyze AAPL 10-K risk factors", indexed)["cik"] == "0000320193"
        assert match_company_in_tickers("Microsoft revenue growth", indexed)["cik"] == "0000789019"

    def test_section_extraction_from_10k_fixture(self):
        html = _load_fixture("edgar_10k_sample.html")
        sections = extract_edgar_sections(html, form_type="10-K")
        names = [name for name, _ in sections]
        assert any(n.startswith("Item 1A. Risk Factors") for n in names)
        assert "Item 7. MD&A" in names
        risk_text = "\n".join(txt for n, txt in sections if n.startswith("Item 1A. Risk Factors"))
        assert "Global supply chain disruptions" in risk_text
        # Should skip TOC line and extract substantive body
        assert ".... 5" not in risk_text

    async def test_edgar_retriever_extracts_sections_and_skips_unparseable_filing(
        self, monkeypatch, tmp_path
    ):
        reset_rate_limiters()
        edgar_mod = sys.modules["src.agents.edgar_retriever"]
        temp_cache = ResponseCache(db_path=str(tmp_path / "cache.db"))
        monkeypatch.setattr(edgar_mod, "get_cache", lambda **kw: temp_cache)
        monkeypatch.setenv("SEC_USER_AGENT", "ResearchAssistantTest/1.0 (test@example.com)")

        tickers_json = _load_fixture("edgar_company_tickers.json")
        efts_json = _load_fixture("edgar_efts_search.json")
        sample_10k_html = _load_fixture("edgar_10k_sample.html")

        def handler(request: httpx.Request) -> httpx.Response:
            url = str(request.url)
            if "company_tickers.json" in url:
                return httpx.Response(200, text=tickers_json)
            if "efts.sec.gov" in url:
                return httpx.Response(200, text=efts_json)
            if "aapl-20240928.htm" in url:
                return httpx.Response(200, text=sample_10k_html)
            # Second hit simulates an unparseable binary/PDF response
            return httpx.Response(200, text="%PDF-1.4\x00\x01corrupt")

        transport = httpx.MockTransport(handler)
        async with httpx.AsyncClient(transport=transport) as client:
            out = await edgar_retriever(
                {"query": "Apple AAPL 10-K risk factors", "branch_id": "b2"},
                http_client=client,
            )

        # Good filing parsed; unparseable second filing skipped without crashing
        assert len(out["sources"]) == 1
        src = next(iter(out["sources"].values()))
        assert src["source_type"] == "edgar"
        assert src["metadata"]["cik"] == "0000320193"
        assert src["metadata"]["accession_number"] == "0000320193-24-000123"
        locations = {c["location"] for c in out["evidence"].values()}
        assert any(str(loc).startswith("Item 1A. Risk Factors") for loc in locations)


# ── Source Selection, Cross-Source Dedup, Parallel Merge, Formatting ──


class TestSourceSelectionAndMerging:
    def test_heuristic_fallback_routes_queries_correctly(self):
        assert heuristic_select_sources("Compare latest papers and benchmarks on RAG") == ["arxiv"]
        assert heuristic_select_sources("Apple 10-K risk factors and revenue") == ["edgar"]
        assert heuristic_select_sources("Best cloud vector databases in 2026") == ["web"]

    async def test_source_selector_falls_back_on_llm_failure_and_respects_forced(self, monkeypatch):
        selector_mod = sys.modules["src.agents.source_selector"]
        failing_llm = MagicMock()
        failing_llm.with_structured_output.side_effect = RuntimeError("LLM unavailable")
        monkeypatch.setattr(selector_mod, "_build_llm", lambda: failing_llm)

        state = create_initial_state("Analyze AAPL 10-K risk factors")
        state["search_queries"] = [
            "Latest benchmark papers on LoRA",
            "Apple 10-K risk factors",
            "Enterprise cloud pricing overview",
        ]
        res = await source_selector(state)
        plan = res["source_plan"]
        assert plan[0]["sources"] == ["arxiv"]
        assert plan[1]["sources"] == ["edgar"]
        assert plan[2]["sources"] == ["web"]

        # Forced sources override auto selection
        forced_state = create_initial_state("General query", forced_sources=["arxiv", "edgar"])
        forced_state["search_queries"] = ["General query"]
        forced_res = await source_selector(forced_state)
        assert forced_res["source_plan"] == [{"query": "General query", "sources": ["arxiv", "edgar"]}]

        sends = route_after_source_selector({**forced_state, **forced_res})
        assert {s.node for s in sends} == {"arxiv_retriever", "edgar_retriever"}

    def test_cross_source_dedup_across_web_arxiv_and_edgar(self):
        web_src = {
            "S1": SourceDocument(
                "S1", "web", "Paper Web Mirror", "https://arxiv.org/abs/2401.12345v2"
            ).to_dict(),
            "S2": SourceDocument(
                "S2",
                "web",
                "SEC Filing Link",
                "https://www.sec.gov/Archives/edgar/data/320193/000032019324000123/aapl.htm",
            ).to_dict(),
        }
        specialized = {
            "b1_S1": SourceDocument(
                "b1_S1",
                "arxiv",
                "Paper Canonical",
                "https://arxiv.org/abs/2401.12345",
                metadata={"arxiv_id": "2401.12345"},
            ).to_dict(),
            "b2_S1": SourceDocument(
                "b2_S1",
                "edgar",
                "Apple 10-K",
                "https://www.sec.gov/Archives/edgar/data/320193/000032019324000123/aapl.htm",
                metadata={"accession_number": "0000320193-24-000123"},
            ).to_dict(),
        }

        merged = merge_sources(web_src, specialized)
        assert len(merged) == 2
        assert merged["S1"]["source_type"] == "arxiv"
        assert merged["S2"]["source_type"] == "edgar"

    async def test_parallel_arxiv_edgar_web_branches_merge_without_losing_sources(self, monkeypatch):
        async def mock_supervisor(state):
            return {
                "search_queries": ["AI benchmarks", "AAPL 10-K", "AI market overview"],
                "needs_clarification": False,
                "status": "searching",
                "iteration": 1,
            }

        async def mock_source_selector(state):
            return {
                "source_plan": [
                    {"query": "AI benchmarks", "sources": ["arxiv"]},
                    {"query": "AAPL 10-K", "sources": ["edgar"]},
                    {"query": "AI market overview", "sources": ["web"]},
                ]
            }

        async def mock_arxiv(state):
            bid = state["branch_id"]
            sid = f"{bid}_S1"
            return {
                "sources": {sid: SourceDocument(sid, "arxiv", "ArXiv Paper", "https://arxiv.org/abs/2401.11111", metadata={"arxiv_id": "2401.11111", "authors": ["A. Researcher"], "published": "2024-02-01"}).to_dict()},
                "evidence": {f"{sid}-C1": EvidenceChunk(f"{sid}-C1", sid, "ArXiv chunk 42%.", "Abstract").to_dict()},
            }

        async def mock_edgar(state):
            bid = state["branch_id"]
            sid = f"{bid}_S1"
            return {
                "sources": {sid: SourceDocument(sid, "edgar", "Apple 10-K", "https://www.sec.gov/Archives/edgar/data/320193/000032019324000123/aapl.htm", metadata={"company": "Apple Inc.", "form_type": "10-K", "filing_date": "2024-11-01", "accession_number": "0000320193-24-000123"}).to_dict()},
                "evidence": {f"{sid}-C1": EvidenceChunk(f"{sid}-C1", sid, "EDGAR risk factor.", "Item 1A. Risk Factors").to_dict()},
            }

        async def mock_web(state):
            bid = state["branch_id"]
            sid = f"{bid}_S1"
            return {
                "search_results": [{"url": "https://web.example.com", "title": "Web Post", "snippet": "Web", "score": 0.9}],
                "sources": {sid: SourceDocument(sid, "web", "Web Post", "https://web.example.com").to_dict()},
            }

        async def mock_content_reader(state):
            # Only chunk the web source (leaves arxiv/edgar untouched)
            web_sid = next(sid for sid, s in state["sources"].items() if s["source_type"] == "web")
            return {
                "scraped_content": [{"url": "https://web.example.com", "title": "Web Post", "raw_content": "Web body", "summary": "Web", "source_id": web_sid}],
                "evidence": {f"{web_sid}-C1": EvidenceChunk(f"{web_sid}-C1", web_sid, "Web chunk.").to_dict()},
            }

        async def mock_analyst(state):
            return {"analysis": {"key_findings": [], "conflicts": [], "knowledge_gaps": []}, "status": "analysis_complete"}

        async def mock_writer(state):
            return {"report": "# Report\n\nA [S1-C1] B [S2-C1] C [S3-C1].", "draft_version": 1, "revision_count": 0}

        async def mock_critic(state):
            return {
                "critique_history": [{"verdict": "approve", "overall_score": 9, "issues": [], "claim_checks": []}],
                "citation_support_rate": 1.0,
                "next": "__end__",
            }

        monkeypatch.setattr(graph_mod, "supervisor", mock_supervisor)
        monkeypatch.setattr(graph_mod, "source_selector", mock_source_selector)
        monkeypatch.setattr(graph_mod, "arxiv_retriever", mock_arxiv)
        monkeypatch.setattr(graph_mod, "edgar_retriever", mock_edgar)
        monkeypatch.setattr(graph_mod, "web_searcher", mock_web)
        monkeypatch.setattr(graph_mod, "content_reader", mock_content_reader)
        monkeypatch.setattr(graph_mod, "analyst", mock_analyst)
        monkeypatch.setattr(graph_mod, "writer", mock_writer)
        monkeypatch.setattr(graph_mod, "critic", mock_critic)

        compiled = create_graph(checkpointer=None)
        final_state = await compiled.ainvoke(create_initial_state("Multi source test", max_iterations=1))

        assert set(final_state["sources"].keys()) == {"S1", "S2", "S3"}
        assert {s["source_type"] for s in final_state["sources"].values()} == {"arxiv", "edgar", "web"}
        assert len(final_state["evidence"]) == 3
        assert all(reconcile_id in final_state["sources"] for reconcile_id in (c["source_id"] for c in final_state["evidence"].values()))

    def test_reference_formatting_by_source_type(self):
        sources = {
            "S1": SourceDocument(
                "S1",
                "arxiv",
                "Attention Is All You Need",
                "https://arxiv.org/abs/1706.03762",
                metadata={"arxiv_id": "1706.03762", "authors": ["Ashish Vaswani", "Noam Shazeer"], "published": "2017-06-12"},
            ).to_dict(),
            "S2": SourceDocument(
                "S2",
                "edgar",
                "Apple Inc. 10-K",
                "https://www.sec.gov/Archives/edgar/data/320193/000032019324000123/aapl.htm",
                metadata={"company": "Apple Inc.", "form_type": "10-K", "filing_date": "2024-11-01", "accession_number": "0000320193-24-000123"},
            ).to_dict(),
            "S3": SourceDocument("S3", "web", "Engineering Guide", "https://example.com/guide").to_dict(),
        }
        refs = build_references_section(["S1", "S2", "S3"], sources)
        assert "- [S1] Ashish Vaswani, Noam Shazeer (2017). Attention Is All You Need. arXiv:1706.03762. https://arxiv.org/abs/1706.03762" in refs
        assert "- [S2] Apple Inc., Form 10-K, filed 2024-11-01, Accession 0000320193-24-000123. https://www.sec.gov/Archives/edgar/data/320193/000032019324000123/aapl.htm" in refs
        assert "- [S3] Engineering Guide. https://example.com/guide" in refs


# ── Carry-Over Fixes Tests ───────────────────────────────────


class TestCarryOverFixes:
    async def test_empty_evidence_aborts_before_writer(self):
        state = create_initial_state("Empty test", max_iterations=1)
        guard_out = await evidence_guard(state)
        assert guard_out["status"] == "failed"
        assert "No evidence retrieved" in guard_out["errors"]
        assert route_after_evidence_guard({**state, **guard_out}) == END

        non_empty = {**state, "evidence": {"S1-C1": EvidenceChunk("S1-C1", "S1", "ok").to_dict()}}
        assert route_after_evidence_guard(non_empty) == ANALYST

    async def test_critic_rejects_unsupported_90_percent_consensus_claim(self, monkeypatch, tmp_path):
        critic_mod = sys.modules["src.agents.critic"]
        temp_cache = ResponseCache(db_path=str(tmp_path / "cache.db"))

        class OverlenientLLM:
            async def ainvoke(self, prompt: str):
                # Even if LLM mistakenly tries to approve, deterministic check must reject
                return CritiqueOutput(
                    overall_score=9,
                    verdict="approve",
                    issues=[],
                    claim_checks=[
                        ClaimSupportCheck(claim="90% consensus", cited_ids=["S1-C1"], support="supported")
                    ],
                )

        fake_llm = MagicMock()
        fake_llm.with_structured_output.return_value = OverlenientLLM()
        monkeypatch.setattr(critic_mod, "_build_llm", lambda: fake_llm)
        monkeypatch.setattr(critic_mod, "get_cache", lambda **kw: temp_cache)

        state = create_initial_state("RAG vs fine-tuning", max_revisions=2)
        state["report"] = "There is a 90% consensus across engineering implementations [S1-C1]."
        state["evidence"] = {
            "S1-C1": EvidenceChunk("S1-C1", "S1", "Teams choose RAG or fine-tuning based on data freshness.").to_dict()
        }
        state["draft_version"] = 1

        out = await critic(state)
        assert out["critique_history"][0]["verdict"] == "revise"
        assert out["next"] == "writer"
        assert out["citation_support_rate"] == 0.0

    async def test_critic_never_approves_zero_citations(self, monkeypatch, tmp_path):
        critic_mod = sys.modules["src.agents.critic"]
        temp_cache = ResponseCache(db_path=str(tmp_path / "cache.db"))

        class ApproveLLM:
            async def ainvoke(self, prompt: str):
                return CritiqueOutput(overall_score=8, verdict="approve", issues=[], claim_checks=[])

        fake_llm = MagicMock()
        fake_llm.with_structured_output.return_value = ApproveLLM()
        monkeypatch.setattr(critic_mod, "_build_llm", lambda: fake_llm)
        monkeypatch.setattr(critic_mod, "get_cache", lambda **kw: temp_cache)

        state = create_initial_state("Topic", max_revisions=2)
        state["report"] = "A report with zero citations."
        state["evidence"] = {"S1-C1": EvidenceChunk("S1-C1", "S1", "Unused").to_dict()}

        out = await critic(state)
        assert out["critique_history"][0]["verdict"] == "revise"
        assert out["next"] == "writer"

    async def test_critic_approves_fully_supported_draft_above_threshold(self, monkeypatch, tmp_path):
        critic_mod = sys.modules["src.agents.critic"]
        temp_cache = ResponseCache(db_path=str(tmp_path / "cache.db"))

        class ApproveLLM:
            async def ainvoke(self, prompt: str):
                return CritiqueOutput(
                    overall_score=9,
                    verdict="approve",
                    issues=[],
                    claim_checks=[
                        ClaimSupportCheck(claim="42% latency drop", cited_ids=["S1-C1"], support="supported")
                    ],
                )

        fake_llm = MagicMock()
        fake_llm.with_structured_output.return_value = ApproveLLM()
        monkeypatch.setattr(critic_mod, "_build_llm", lambda: fake_llm)
        monkeypatch.setattr(critic_mod, "get_cache", lambda **kw: temp_cache)

        state = create_initial_state("Topic", max_revisions=2)
        state["report"] = "Fine-tuning achieved a 42% latency drop [S1-C1]."
        state["evidence"] = {
            "S1-C1": EvidenceChunk("S1-C1", "S1", "Benchmarks showed a 42% latency drop.").to_dict()
        }

        out = await critic(state)
        assert out["critique_history"][0]["verdict"] == "approve"
        assert out["citation_support_rate"] == 1.0
        assert out["next"] == "__end__"

    async def test_agent_exceptions_propagate(self, monkeypatch, tmp_path):
        analyst_mod = sys.modules["src.agents.analyst"]
        temp_cache = ResponseCache(db_path=str(tmp_path / "cache.db"))
        failing_llm = MagicMock()
        failing_llm.ainvoke.side_effect = RuntimeError("Gemini outage")

        monkeypatch.setattr(analyst_mod, "_build_llm", lambda: failing_llm)
        monkeypatch.setattr(analyst_mod, "get_cache", lambda **kw: temp_cache)

        state = create_initial_state("Q")
        state["evidence"] = {"S1-C1": EvidenceChunk("S1-C1", "S1", "Some text").to_dict()}
        state["sources"] = {"S1": SourceDocument("S1", "web", "Title", "https://example.com").to_dict()}

        with pytest.raises(RuntimeError, match="Analyst failed: Gemini outage"):
            await analyst(state)
