"""Mocked-LLM unit tests covering evidence depth, EDGAR recency/coverage,
source quality tiers, Critic metrics/relevance, and gap/loop fixes.
"""

from __future__ import annotations

import json
import logging
import sys
from unittest.mock import MagicMock

import httpx
import pytest

from src.agents.critic import (
    ClaimSupportCheck,
    CritiqueOutput,
    compute_citation_coverage,
    critic,
)
from src.agents.edgar_retriever import extract_edgar_sections, search_edgar_filings
from src.agents.gap_checker import (
    deduplicate_gaps,
    gap_checker,
    generate_follow_up_queries,
    is_gap_covered_by_evidence,
)
from src.agents.source_selector import heuristic_select_sources
from src.agents.web_searcher import _filter_search_results
from src.agents.writer import (
    enforce_conflicting_views_rule,
    reconcile_limitations_section,
)
from src.state import (
    EvidenceChunk,
    SourceDocument,
    classify_source_tier,
    create_initial_state,
    describe_source_kind,
)
from src.utils.cache import ResponseCache
from src.utils.chunk_ranker import log_evidence_depth, select_relevant_chunk_ids
from src.utils.rate_limiter import reset_rate_limiters


# ── 1. Evidence Depth ────────────────────────────────────────


class TestEvidenceDepth:
    def test_select_relevant_chunk_ids_picks_deep_chunks_by_relevance(self):
        sources = {
            f"S{i}": SourceDocument(f"S{i}", "edgar", f"Filing {i}", f"https://sec.gov/{i}").to_dict()
            for i in range(1, 16)
        }
        evidence = {}
        for i in range(1, 16):
            for c in range(1, 17):
                cid = f"S{i}-C{c}"
                text = (
                    "Export controls and BIS license restrictions on China GPU shipments."
                    if (i == 1 and c == 15) or (i == 2 and c == 12)
                    else "Generic boilerplate forward-looking statements disclaimer."
                )
                evidence[cid] = EvidenceChunk(cid, f"S{i}", text).to_dict()

        selected = select_relevant_chunk_ids(
            query="What export controls affect GPU shipments to China?",
            evidence=evidence,
            sources=sources,
            max_chunks=10,
            max_per_source=3,
        )

        assert "S1-C15" in selected
        assert "S2-C12" in selected
        depth = log_evidence_depth("analyst", sources, evidence, selected, logging.getLogger("test"))
        assert depth["S1"]["created"] == 16
        assert depth["S1"]["sent_to_analyst"] >= 1


# ── 2. EDGAR Recency ─────────────────────────────────────────


class TestEdgarRecency:
    async def test_latest_10k_filters_to_most_recent_filing_and_prior_year_option(
        self, monkeypatch, tmp_path
    ):
        reset_rate_limiters()
        edgar_mod = sys.modules["src.agents.edgar_retriever"]
        temp_cache = ResponseCache(db_path=str(tmp_path / "cache.db"))
        monkeypatch.setattr(edgar_mod, "get_cache", lambda **kw: temp_cache)

        efts_payload = {
            "hits": {
                "hits": [
                    {
                        "_id": "0001045810-13-000008:nvda-2013.htm",
                        "_source": {"adsh": "0001045810-13-000008", "ciks": ["0001045810"], "display_names": ["NVIDIA"], "form": "10-K", "file_date": "2013-03-12"},
                    },
                    {
                        "_id": "0001045810-17-000010:nvda-2017.htm",
                        "_source": {"adsh": "0001045810-17-000010", "ciks": ["0001045810"], "display_names": ["NVIDIA"], "form": "10-K", "file_date": "2017-03-01"},
                    },
                    {
                        "_id": "0001045810-25-000023:nvda-2025.htm",
                        "_source": {"adsh": "0001045810-25-000023", "ciks": ["0001045810"], "display_names": ["NVIDIA"], "form": "10-K", "file_date": "2025-02-26"},
                    },
                    {
                        "_id": "0001045810-26-000021:nvda-2026.htm",
                        "_source": {"adsh": "0001045810-26-000021", "ciks": ["0001045810"], "display_names": ["NVIDIA"], "form": "10-K", "file_date": "2026-02-25"},
                    },
                ]
            }
        }

        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(200, text=json.dumps(efts_payload))

        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            latest_only = await search_edgar_filings(
                query="Key risk factors in NVIDIA latest 10-K",
                user_agent="Test/1.0 (test@example.com)",
                client=client,
                cik="0001045810",
                forms=["10-K"],
                max_results=3,
            )
            assert [h["filing_date"] for h in latest_only] == ["2026-02-25"]

            yoy_compare = await search_edgar_filings(
                query="Compare latest 10-K vs prior year",
                user_agent="Test/1.0 (test@example.com)",
                client=client,
                cik="0001045810",
                forms=["10-K"],
                max_results=3,
            )
            assert [h["filing_date"] for h in yoy_compare] == ["2026-02-25", "2025-02-26"]


# ── 3. EDGAR Coverage ────────────────────────────────────────


class TestEdgarCoverage:
    def test_extracts_summary_and_risk_categories_from_long_item1a(self):
        html = """
        <html><body>
        <h2>Item 1A. Risk Factors</h2>
        <p>Summary of Risk Factors</p>
        <p>Our business faces risks across export regulations, supply concentration, geopolitics, customer reliance, and intense competition in accelerated computing.</p>

        <p>Export Controls and Trade Restrictions</p>
        <p>New U.S. export control license requirements and BIS restrictions on advanced GPU shipments to China could materially reduce our data center revenue and restrict product distribution.</p>

        <p>Customer Concentration Risks</p>
        <p>A limited number of customers, including major hyperscaler cloud service providers, account for a significant portion of revenue in recent fiscal quarters.</p>

        <p>Geopolitical and Supply Chain Concentration</p>
        <p>We rely heavily on third-party manufacturer TSMC in Taiwan for semiconductor wafer foundry capacity, creating geopolitical and supply chain disruption exposure.</p>

        <p>Intense Competition</p>
        <p>Competitors including AMD, Intel, and hyperscaler custom ASIC in-house silicon initiatives compete aggressively across AI training and inference.</p>

        <p>Regulatory Compliance and Privacy</p>
        <p>Evolving global regulation including the EU AI Act, GDPR privacy rules, and antitrust scrutiny increase compliance costs and litigation risk.</p>

        <h2>Item 7. Management's Discussion and Analysis</h2>
        <p>Fiscal year revenue rose 114% driven by Hopper and Blackwell data center demand across enterprise and cloud customers, with gross margins expanding due to higher-volume compute platform shipments and software licensing growth.</p>
        </body></html>
        """
        sections = dict(extract_edgar_sections(html, form_type="10-K"))
        assert "Item 1A. Summary of Risk Factors" in sections
        assert "Item 1A. Risk Factors (export_controls)" in sections
        assert "Item 1A. Risk Factors (customer_concentration)" in sections
        assert "Item 1A. Risk Factors (supply_chain)" in sections
        assert "Item 1A. Risk Factors (competition)" in sections
        assert "Item 1A. Risk Factors (regulation)" in sections
        assert "Item 7. MD&A" in sections


# ── 4. Source Quality & Tiers ────────────────────────────────


class TestSourceQuality:
    def test_source_tier_classification_and_descriptions(self):
        assert classify_source_tier("https://arxiv.org/abs/2403.10131", "arxiv") == "primary"
        assert classify_source_tier("https://www.sec.gov/Archives/edgar/data/1/2/3.htm", "edgar") == "primary"
        assert classify_source_tier("https://docs.python.org/3/", "web") == "primary"
        assert classify_source_tier("https://www.databricks.com/blog/rag-vs-fine-tuning", "web") in ("secondary", "low")
        assert classify_source_tier("https://github.com/user/repo", "web") == "low"
        assert classify_source_tier("https://www.linkedin.com/pulse/raft", "web") == "low"
        assert classify_source_tier("https://medium.com/@author/rag", "web") == "low"
        assert "GitHub repository" in describe_source_kind("https://github.com/user/repo", "web")

    def test_domain_denylist_per_domain_cap_and_low_tier_cap(self):
        raw_results = [
            {"url": "https://www.youtube.com/watch?v=123", "title": "Video", "score": 0.99},
            {"url": "https://youtu.be/abc", "title": "Short Video", "score": 0.98},
            {"url": "https://medium.com/p1", "title": "M1", "score": 0.95},
            {"url": "https://medium.com/p2", "title": "M2", "score": 0.94},
            {"url": "https://medium.com/p3", "title": "M3", "score": 0.93},
            {"url": "https://docs.pytorch.org/guide", "title": "Docs", "score": 0.80},
        ]
        filtered = _filter_search_results(raw_results)
        urls = [r["url"] for r in filtered]
        assert not any("youtube" in u or "youtu.be" in u for u in urls)
        assert sum(1 for u in urls if "medium.com" in u) == 2
        assert urls[0] == "https://docs.pytorch.org/guide"

        # Verify RAFT arXiv paper is preferred over multiple low-tier blog summaries
        sources = {
            "S1": SourceDocument("S1", "web", "RAFT LinkedIn Summary", "https://www.linkedin.com/pulse/raft-guide", source_tier="low").to_dict(),
            "S2": SourceDocument("S2", "web", "RAFT Medium Blog", "https://medium.com/@dev/raft-guide", source_tier="low").to_dict(),
            "S3": SourceDocument("S3", "web", "RAFT Substack", "https://dev.substack.com/p/raft", source_tier="low").to_dict(),
            "S4": SourceDocument("S4", "arxiv", "RAFT: Adapting Language Model to Domain Specific RAG", "https://arxiv.org/abs/2403.10131", metadata={"arxiv_id": "2403.10131"}).to_dict(),
        }
        evidence = {
            "S1-C1": EvidenceChunk("S1-C1", "S1", "RAFT combines RAG and fine-tuning.").to_dict(),
            "S2-C1": EvidenceChunk("S2-C1", "S2", "RAFT combines RAG and fine-tuning.").to_dict(),
            "S3-C1": EvidenceChunk("S3-C1", "S3", "RAFT combines RAG and fine-tuning.").to_dict(),
            "S4-C1": EvidenceChunk("S4-C1", "S4", "RAFT trains domain RAG models with distractor documents.").to_dict(),
        }
        selected = select_relevant_chunk_ids("Explain RAFT method", evidence, sources=sources, max_chunks=4, max_low_tier_sources=2)
        assert selected[0] == "S4-C1"
        low_sids = {sources[evidence[c]["source_id"]]["source_id"] for c in selected if sources[evidence[c]["source_id"]]["source_tier"] == "low"}
        assert len(low_sids) <= 2
        assert "arxiv" in heuristic_select_sources("Explain the RAFT method for RAG")


# ── 5 & 6. Critic Metrics, Thresholds & Off-Topic Relevance ──


class TestCriticMetricsAndRelevance:
    def test_compute_citation_coverage_and_uncited_paragraph(self):
        draft = (
            "# Research Report: RAG\n\n"
            "## Executive Summary\n\n"
            "RAG improves accuracy by 25% on dynamic tasks [S1-C1]. "
            "Fine-tuning reduces output token latency by 30% [S2-C1].\n\n"
            "## Detailed Analysis\n\n"
            "This paragraph makes factual claims without any citation at all. "
            "Vector databases require periodic index refreshes across enterprise clusters."
        )
        cov = compute_citation_coverage(draft)
        assert cov == pytest.approx(0.5)

    async def test_critic_rejects_low_coverage_and_off_topic_section(self, monkeypatch, tmp_path):
        critic_mod = sys.modules["src.agents.critic"]
        temp_cache = ResponseCache(db_path=str(tmp_path / "cache.db"))

        class LenientLLM:
            async def ainvoke(self, prompt: str):
                return CritiqueOutput(
                    overall_score=9,
                    verdict="approve",
                    issues=[],
                    claim_checks=[
                        ClaimSupportCheck(claim="RAG improves accuracy", cited_ids=["S1-C1"], support="supported")
                    ],
                )

        fake_llm = MagicMock()
        fake_llm.with_structured_output.return_value = LenientLLM()
        monkeypatch.setattr(critic_mod, "_build_llm", lambda: fake_llm)
        monkeypatch.setattr(critic_mod, "get_cache", lambda **kw: temp_cache)

        state = create_initial_state("Compare RAG vs fine-tuning architectures", max_revisions=2)
        state["evidence"] = {
            "S1-C1": EvidenceChunk("S1-C1", "S1", "RAG improves dynamic knowledge retrieval.").to_dict()
        }
        state["sources"] = {
            "S1": SourceDocument("S1", "arxiv", "RAG Paper", "https://arxiv.org/abs/2401.00001").to_dict()
        }
        # Low coverage + off-topic EU AI Act timeline section
        state["report"] = (
            "# Research Report: RAG vs Fine-Tuning\n\n"
            "## Key Findings\n\n"
            "RAG improves dynamic knowledge retrieval [S1-C1].\n\n"
            "Uncited sentence one about enterprise costs and deployments. "
            "Uncited sentence two about hardware clusters and throughput.\n\n"
            "## EU AI Act Enforcement Timeline\n\n"
            "European Union regulators finalized statutory fines and compliance milestones across member states starting in February 2025 for prohibited applications across public sectors."
        )

        out = await critic(state)
        latest = out["critique_history"][0]
        assert latest["verdict"] == "revise"
        assert latest["citation_coverage"] < 0.8
        issue_types = {i["type"] for i in latest["issues"]}
        assert "off_topic" in issue_types
        assert "bad_citation" in issue_types


# ── 7. Gaps, Novelty Stop, Reconcile & Conflicting Views ─────


class TestGapsNoveltyAndReconcile:
    def test_gap_dedup_and_evidence_resolution(self):
        gaps = [
            "Quantitative benchmarks comparing p95 latency and cost per 1,000 queries",
            "Quantitative benchmarks on cost per 1,000 queries and p95 latency tradeoffs",
            "Security compliance and GDPR access control differences",
        ]
        deduped = deduplicate_gaps(gaps, threshold=0.55)
        assert len(deduped) == 2

        evidence = {
            "S1-C1": EvidenceChunk(
                "S1-C1",
                "S1",
                "RAG introduces GDPR and HIPAA access control compliance considerations for vector databases.",
            ).to_dict()
        }
        assert is_gap_covered_by_evidence("Security compliance and GDPR access control differences", evidence)
        assert not is_gap_covered_by_evidence("Exact GPU watts per token on H200 clusters", evidence)

    def test_query_generation_never_repeats_attempted_queries(self):
        attempted = [
            "rag fine tuning benchmarks p95 latency throughput",
            "rag fine tuning tco cost per 1k tokens compute",
        ]
        generated = generate_follow_up_queries(
            open_gaps=["Benchmarks p95 latency throughput"],
            attempted_queries=attempted,
            base_query="RAG vs fine-tuning",
            llm_suggested=["rag fine tuning benchmarks p95 latency throughput"],
        )
        attempted_low = {q.lower() for q in attempted}
        assert all(q.lower() not in attempted_low for q in generated)

    async def test_gap_checker_resolved_and_novelty_stop(self, monkeypatch):
        gap_mod = sys.modules["src.agents.gap_checker"]

        class MockResp:
            def __init__(self, text: str):
                self.content = text

        mock_llm = MagicMock()
        async def _ainvoke(prompt: str):
            return MockResp(json.dumps({
                "critique": "Checked",
                "status": "GAPS_FOUND",
                "open_gaps": ["GDPR access control compliance"],
                "follow_up_queries": ["gdpr access control rag"],
            }))
        mock_llm.ainvoke = _ainvoke
        monkeypatch.setattr(gap_mod, "_build_llm", lambda: mock_llm)

        # Case A: gap already covered by existing evidence -> resolved, no search
        state_resolved = create_initial_state("Compare RAG vs fine-tuning", max_iterations=3)
        state_resolved["iteration"] = 1
        state_resolved["analysis"] = {"key_findings": [], "conflicts": [], "knowledge_gaps": ["GDPR access control compliance"]}
        state_resolved["evidence"] = {
            "S1-C1": EvidenceChunk("S1-C1", "S1", "GDPR access control compliance in RAG vector stores.").to_dict()
        }
        out_a = await gap_checker(state_resolved)
        assert out_a["loop_exit_reason"] == "no_open_gaps"
        assert out_a["next"] == "writer"
        assert out_a["attempted_gaps"][0]["status"] == "resolved"

        # Case B: novelty stop when iteration 2 adds 0 new chunks
        state_novelty = create_initial_state("Compare RAG vs fine-tuning", max_iterations=3)
        state_novelty["iteration"] = 2
        state_novelty["iteration_stats"] = [{"iteration": 1, "total_chunks": 10}]
        state_novelty["evidence"] = {
            f"S1-C{i}": EvidenceChunk(f"S1-C{i}", "S1", f"Chunk {i}").to_dict()
            for i in range(1, 11)
        }
        out_b = await gap_checker(state_novelty)
        assert out_b["loop_exit_reason"] == "no_new_evidence"
        assert out_b["next"] == "writer"

    def test_reconcile_limitations_and_conflicting_views_diversity(self):
        body = (
            "# Research Report: RAG vs Fine-Tuning\n\n"
            "## Key Findings\n\n"
            "RAG requires strict GDPR privacy access control and encryption [S1-C1].\n\n"
            "## Conflicting Views\n\n"
            "Sources reviewed were largely consistent and no major contradictions were detected.\n\n"
            "## Limitations & Gaps\n\n"
            "### Searched but Not Found\n\n"
            "- Specific cost per 1,000 query benchmarks\n"
            "- GDPR privacy access control considerations\n\n"
            "### Not Attempted\n\n"
            "- Specific cost per 1,000 query benchmarks\n"
            "- Proprietary enterprise dataset ablation\n"
        )
        attempted_gaps = [
            {"gap": "Specific cost per 1,000 query benchmarks", "status": "unresolved_after_search", "searched": True},
            {"gap": "GDPR privacy access control considerations", "status": "open", "searched": False},
            {"gap": "Proprietary enterprise dataset ablation", "status": "open", "searched": False},
        ]

        reconciled = reconcile_limitations_section(body, evidence={}, attempted_gaps=attempted_gaps)
        assert "GDPR privacy access control" not in reconciled.split("## Limitations & Gaps")[1]
        searched_part = reconciled.split("### Searched but Not Found")[1].split("### Not Attempted")[0]
        not_attempted_part = reconciled.split("### Not Attempted")[1]
        assert "Specific cost per 1,000 query benchmarks" in searched_part
        assert "Specific cost per 1,000 query benchmarks" not in not_attempted_part
        assert "Proprietary enterprise dataset ablation" in not_attempted_part

        # < 2 independent domains -> cannot claim no major contradictions
        single_domain_sources = {
            "S1": SourceDocument("S1", "web", "Blog 1", "https://vendor.com/a").to_dict(),
            "S2": SourceDocument("S2", "web", "Blog 2", "https://vendor.com/b").to_dict(),
        }
        enforced = enforce_conflicting_views_rule(reconciled, ["S1", "S2"], single_domain_sources)
        assert "fewer than two independent source domains" in enforced.lower()
        assert "largely consistent" not in enforced.lower()

    def test_analyst_json_parser_repairs_trailing_commas(self):
        from src.agents.analyst import _parse_analysis_json

        malformed = '```json\n{"key_findings": [{"claim": "x", "evidence": "y", "cited_chunk_ids": ["S1-C1"], "confidence": 0.9,},], "conflicts": [], "knowledge_gaps": [], "follow_up_queries": [],}\n```'
        parsed = _parse_analysis_json(malformed)
        assert parsed["key_findings"][0]["claim"] == "x"
