"""Mocked-LLM unit tests covering all 9 deep-mode quality and efficiency fixes."""

from __future__ import annotations

import json
import sys
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from src.agents.analyst import analyst, validate_conflicts
from src.agents.critic import ClaimSupportCheck, CritiqueOutput, critic
from src.agents.gap_checker import gap_checker, generate_follow_up_queries
from src.agents.source_selector import heuristic_select_sources
from src.agents.supervisor_fixed import plan_research
from src.agents.writer import finalize_report, reconcile_limitations_section, renumber_citations
from src.state import EvidenceChunk, SearchResult, SourceDocument, create_initial_state
from src.utils.aspects import (
    DEFAULT_COMPARISON_ASPECTS,
    has_primary_empirical_accuracy_source,
    is_aspect_at_cap,
)
from src.utils.cache import ResponseCache
from src.utils.chunk_ranker import rank_and_cap_search_candidates, rank_and_cap_sources


class TestAspectCoverageAndEmpiricalPriority:
    """Items 1 & 3: Planner aspects, 30% cap, missing-aspect Critic check, and empirical priority."""

    async def test_planner_defines_comparison_aspects_and_empirical_queries(self, monkeypatch, tmp_path):
        sup_mod = sys.modules["src.agents.supervisor_fixed"]
        temp_cache = ResponseCache(db_path=str(tmp_path / "cache.db"))

        class FakePlanLLM:
            async def ainvoke(self, prompt: str):
                return SimpleNamespace(
                    content=json.dumps(
                        {
                            "needs_clarification": False,
                            "clarification_question": "",
                            "required_aspects": ["definitions/mechanics", "cost and latency"],
                            "queries": [
                                "RAG vs fine-tuning architecture comparison",
                                "RAG vs fine-tuning inference cost and p95 latency",
                            ],
                            "query_aspects": {
                                "RAG vs fine-tuning architecture comparison": "definitions/mechanics",
                                "RAG vs fine-tuning inference cost and p95 latency": "cost and latency",
                            },
                        }
                    )
                )

        monkeypatch.setattr(sup_mod, "_build_llm", lambda model=None: FakePlanLLM())
        monkeypatch.setattr(sup_mod, "get_cache", lambda **kw: temp_cache)

        plan = await plan_research("Compare RAG vs fine-tuning for domain-specific LLM applications")
        for aspect in DEFAULT_COMPARISON_ASPECTS:
            assert aspect in plan["required_aspects"]
        assert "RAG vs fine-tuning knowledge injection" in plan["queries"]
        assert "retrieval-augmented fine-tuning benchmark" in plan["queries"]
        assert plan["query_aspect_map"]["RAG vs fine-tuning knowledge injection"] == "accuracy/empirical evidence"
        assert "arxiv" in heuristic_select_sources("RAG vs fine-tuning knowledge injection")

    def test_gap_queries_respect_30_percent_aspect_source_cap(self):
        # 10 retrieved sources where 3 (30%) are already security/privacy
        sources = {
            "S1": SourceDocument("S1", "web", "Sec 1", "https://a.com/1", metadata={"aspect": "security/privacy"}).to_dict(),
            "S2": SourceDocument("S2", "web", "Sec 2", "https://a.com/2", metadata={"aspect": "security/privacy"}).to_dict(),
            "S3": SourceDocument("S3", "web", "Sec 3", "https://a.com/3", metadata={"aspect": "security/privacy"}).to_dict(),
            "S4": SourceDocument("S4", "web", "Cost 1", "https://b.com/1", metadata={"aspect": "cost and latency"}).to_dict(),
            "S5": SourceDocument("S5", "web", "Maint 1", "https://c.com/1", metadata={"aspect": "maintenance"}).to_dict(),
            "S6": SourceDocument("S6", "web", "Def 1", "https://d.com/1", metadata={"aspect": "definitions/mechanics"}).to_dict(),
            "S7": SourceDocument("S7", "web", "Hyb 1", "https://e.com/1", metadata={"aspect": "hybrid approaches"}).to_dict(),
            "S8": SourceDocument("S8", "web", "Cost 2", "https://f.com/1", metadata={"aspect": "cost and latency"}).to_dict(),
            "S9": SourceDocument("S9", "web", "Maint 2", "https://g.com/1", metadata={"aspect": "maintenance"}).to_dict(),
            "S10": SourceDocument("S10", "web", "Def 2", "https://h.com/1", metadata={"aspect": "definitions/mechanics"}).to_dict(),
        }
        assert is_aspect_at_cap("security/privacy", sources, required_aspects=DEFAULT_COMPARISON_ASPECTS, max_share=0.30)
        assert not is_aspect_at_cap("accuracy/empirical evidence", sources, required_aspects=DEFAULT_COMPARISON_ASPECTS, max_share=0.30)

        queries = generate_follow_up_queries(
            open_gaps=["GDPR security compliance risk", "Accuracy benchmark comparison"],
            attempted_queries=[],
            base_query="Compare RAG vs fine-tuning",
            llm_suggested=[
                "RAG vs fine-tuning security privacy GDPR poisoning",
                "RAG vs fine-tuning empirical benchmark accuracy",
            ],
            required_aspects=DEFAULT_COMPARISON_ASPECTS,
            sources=sources,
            max_aspect_share=0.30,
        )
        assert "RAG vs fine-tuning security privacy GDPR poisoning" not in queries
        assert "RAG vs fine-tuning empirical benchmark accuracy" in queries

    async def test_gap_checker_requires_empirical_source_for_comparison_accuracy(self, monkeypatch):
        gap_mod = sys.modules["src.agents.gap_checker"]

        class SufficientLLM:
            async def ainvoke(self, prompt: str):
                return SimpleNamespace(
                    content=json.dumps(
                        {
                            "critique": "Looks okay",
                            "status": "SUFFICIENT",
                            "open_gaps": [],
                            "follow_up_queries": [],
                        }
                    )
                )

        monkeypatch.setattr(gap_mod, "_build_llm", lambda model=None: SufficientLLM())

        state = create_initial_state("Compare RAG vs fine-tuning", max_iterations=3)
        state["iteration"] = 1
        state["required_aspects"] = list(DEFAULT_COMPARISON_ASPECTS)
        state["sources"] = {
            "S1": SourceDocument(
                "S1",
                "web",
                "Vendor Blog on Cost",
                "https://vendor.example.com/cost",
                metadata={"aspect": "cost and latency"},
            ).to_dict()
        }
        state["evidence"] = {
            "S1-C1": EvidenceChunk("S1-C1", "S1", "Cost depends on token count.").to_dict()
        }
        state["analysis"] = {"key_findings": [], "conflicts": [], "knowledge_gaps": []}

        assert not has_primary_empirical_accuracy_source(state["sources"], state["evidence"], state["required_aspects"])
        out = await gap_checker(state)
        assert out["next"] == "web_searcher"
        assert "RAG vs fine-tuning knowledge injection" in out["search_queries"]


class TestExecutiveSummaryAndCriticQualityGates:
    """Items 2, 3, 5, 6: Executive summary lead, missing aspects, one-sided claims, source fit."""

    async def test_critic_flags_drift_missing_aspect_one_sided_and_case_study_mismatch(
        self, monkeypatch, tmp_path
    ):
        critic_mod = sys.modules["src.agents.critic"]
        temp_cache = ResponseCache(db_path=str(tmp_path / "cache.db"))

        class LenientLLM:
            async def ainvoke(self, prompt: str):
                return CritiqueOutput(
                    overall_score=9,
                    verdict="approve",
                    issues=[],
                    claim_checks=[
                        ClaimSupportCheck(claim="Claim", cited_ids=["S1-C1"], support="supported")
                    ],
                )

        fake_llm = MagicMock()
        fake_llm.with_structured_output.return_value = LenientLLM()
        monkeypatch.setattr(critic_mod, "_build_llm", lambda model=None: fake_llm)
        monkeypatch.setattr(critic_mod, "get_cache", lambda **kw: temp_cache)

        state = create_initial_state(
            "Compare RAG vs fine-tuning for domain-specific LLM applications",
            max_revisions=2,
        )
        state["required_aspects"] = [
            "definitions/mechanics",
            "accuracy/empirical evidence",
            "security/privacy",
            "maintenance",
        ]
        state["sources"] = {
            "S1": SourceDocument(
                "S1",
                "web",
                "Case Study: Medical Clinic Chatbot Security Pilot",
                "https://clinic.example.com/case-study",
                metadata={"aspect": "security/privacy"},
            ).to_dict(),
            "S2": SourceDocument(
                "S2",
                "web",
                "Database Indexing Blog",
                "https://db.example.com/index",
                metadata={"aspect": "definitions/mechanics"},
            ).to_dict(),
        }
        state["evidence"] = {
            "S1-C1": EvidenceChunk(
                "S1-C1",
                "S1",
                "Case study in a single hospital clinic found fine-tuning eliminates document manipulation, though training-data poisoning remains a serious vulnerability.",
            ).to_dict(),
            "S2-C1": EvidenceChunk(
                "S2-C1",
                "S2",
                "SQL indexes speed up relational table lookups for structured queries.",
            ).to_dict(),
        }
        # Bad report:
        # - Exec summary leads with narrow poisoning attack stat without RAG vs fine-tuning synthesis
        # - Missing 'maintenance' and primary empirical accuracy source
        # - One-sided claim ('fine-tuning eliminates document manipulation' without training-data poisoning)
        # - General universal claim backed only by narrow case study S1
        # - Off-topic / unrelated citation S2 backing RAG claim
        state["report"] = (
            "# Research Report: Compare RAG vs fine-tuning for domain-specific LLM applications\n\n"
            "## Executive Summary\n\n"
            "Poisoning attacks succeed 28% of the time across hospital clinic pilots [S1-C1].\n\n"
            "## Key Findings\n\n"
            "In general across all enterprise LLM applications, fine-tuning eliminates document manipulation [S1-C1]. "
            "Transformers synthesize semantic embeddings rapidly across multilingual corpora [S2-C1].\n"
        )

        out = await critic(state)
        latest = out["critique_history"][0]
        assert latest["verdict"] == "revise"
        issue_types = {i["type"] for i in latest["issues"]}
        assert "weak_structure" in issue_types
        assert "missing_coverage" in issue_types
        assert "one_sided_claim" in issue_types
        assert "source_mismatch" in issue_types


class TestConflictDetectionEfficiencyGapsAndRenumbering:
    """Items 4, 7, 8, 9: Conflicts, retrieval capping/logging, gap exclusivity, [1]/[2] renumbering."""

    def test_conflict_validation_rejects_different_topics_and_same_source(self):
        raw = [
            # Valid: two distinct sources contradicting on latency question
            {
                "shared_question": "Does RAG increase p95 latency compared to fine-tuning?",
                "claim_a": "RAG increases p95 latency by 350ms due to retrieval hops.",
                "source_a": "S1",
                "claim_b": "Indexed RAG achieves lower p95 latency than large fine-tuned adapters.",
                "source_b": "S2",
            },
            # Invalid: different topics paired together
            {
                "shared_question": "RAG p95 latency",
                "claim_a": "RAG p95 latency is 350ms.",
                "source_a": "S1",
                "claim_b": "Fine-tuning simplifies GDPR privacy compliance.",
                "source_b": "S3",
            },
            # Invalid: same source
            {
                "shared_question": "RAG accuracy",
                "claim_a": "RAG improves accuracy.",
                "source_a": "S1-C1",
                "claim_b": "RAG hurts accuracy.",
                "source_b": "S1-C2",
            },
        ]
        texts, structs = validate_conflicts(raw)
        assert len(structs) == 1
        assert len(texts) == 1
        assert structs[0]["source_a"] == "S1"
        assert structs[0]["source_b"] == "S2"

        # When none are valid, returns empty
        empty_texts, empty_structs = validate_conflicts([raw[1], raw[2]])
        assert empty_texts == []
        assert empty_structs == []

    def test_rank_and_cap_candidates_and_sources_saves_calls(self):
        candidates = [
            SearchResult(f"https://blog{i}.medium.com/post", f"Blog {i}", "generic post", score=0.5)
            for i in range(6)
        ] + [
            SearchResult(
                "https://research.google/pubs/rag-study",
                "Google Research RAG Study",
                "RAG retrieval trade-offs",
                score=0.75,
            ),
            SearchResult(
                "https://arxiv.org/abs/2401.00001",
                "RAG vs Fine-Tuning Empirical Benchmark",
                "accuracy and knowledge injection evaluation",
                score=0.9,
            ),
            SearchResult(
                "https://docs.pytorch.org/rag-guide",
                "Official PyTorch RAG Architecture",
                "mechanics cost latency hybrid",
                score=0.85,
            ),
        ]
        capped = rank_and_cap_search_candidates(
            candidates,
            query="Compare RAG vs fine-tuning",
            max_candidates=4,
            max_low_tier_sources=1,
        )
        assert len(capped) == 4
        urls = [c.url for c in capped]
        assert "https://arxiv.org/abs/2401.00001" in urls
        assert "https://docs.pytorch.org/rag-guide" in urls
        assert "https://research.google/pubs/rag-study" in urls
        assert sum(1 for u in urls if "medium.com" in u) <= 1

        sources = {
            f"S{i}": SourceDocument(
                f"S{i}",
                "web" if i < 6 else "arxiv",
                f"Source {i} latency cost benchmark" if i >= 5 else f"Post {i}",
                f"https://example.com/{i}" if i < 6 else f"https://arxiv.org/abs/2401.0000{i}",
                source_tier="low" if i < 4 else ("primary" if i >= 6 else "secondary"),
                metadata={"aspect": "cost and latency" if i < 6 else "accuracy/empirical evidence"},
            ).to_dict()
            for i in range(1, 9)
        }
        evidence = {
            f"S{i}-C1": EvidenceChunk(f"S{i}-C1", f"S{i}", "RAG vs fine-tuning latency benchmark cost").to_dict()
            for i in range(1, 9)
        }
        kept_sources, kept_ev = rank_and_cap_sources(
            "Compare RAG vs fine-tuning latency benchmark cost",
            sources,
            evidence,
            max_sources=4,
            max_low_tier_sources=1,
        )
        assert len(kept_sources) == 4
        assert all(c["source_id"] in kept_sources for c in kept_ev.values())

    def test_limitations_gap_never_duplicated_across_or_within_categories(self):
        body = (
            "# Report\n\n## Limitations & Gaps\n\n"
            "### Searched but Not Found\n\n"
            "- Quantitative p95 latency benchmarks across vector stores\n\n"
            "### Not Attempted\n\n"
            "- Quantitative benchmarks on p95 latency across vector stores\n"
            "- Custom private enterprise dataset fine-tuning ablation\n"
        )
        reconciled = reconcile_limitations_section(body, evidence={}, attempted_gaps=None)
        searched = reconciled.split("### Searched but Not Found")[1].split("### Not Attempted")[0]
        not_attempted = reconciled.split("### Not Attempted")[1]
        assert "Quantitative p95 latency benchmarks" in searched
        assert "latency" not in not_attempted.lower()
        assert "Custom private enterprise dataset" in not_attempted

    def test_references_renumbered_sequentially_and_retrieval_stats_logged(self):
        sources = {
            "S1": SourceDocument("S1", "web", "Unused Source", "https://unused.example.com").to_dict(),
            "S2": SourceDocument("S2", "web", "Latency Study", "https://latency.example.com").to_dict(),
            "S5": SourceDocument(
                "S5",
                "arxiv",
                "RAG vs Fine-Tuning Knowledge Injection",
                "https://arxiv.org/abs/2312.05934",
                metadata={"arxiv_id": "2312.05934", "authors": ["Ovadia et al."], "published": "2023-12-10"},
            ).to_dict(),
        }
        evidence = {
            "S2-C3": EvidenceChunk("S2-C3", "S2", "Latency is 120ms.").to_dict(),
            "S5-C1": EvidenceChunk("S5-C1", "S5", "RAG outperforms on unseen facts.").to_dict(),
        }
        draft = (
            "# Research Report\n\n"
            "RAG outperforms fine-tuning on unseen facts [S5-C1]. "
            "Meanwhile latency reaches 120ms [S2-C3], confirming earlier findings [S5-C1, S2-C3].\n"
        )
        final_report, meta = finalize_report(draft, sources=sources, evidence=evidence, renumber=True)
        assert meta["retrieval_stats"] == {"retrieved_sources": 3, "cited_sources": 2, "uncited_sources": 1}
        assert meta["citation_map"] == {"S5": 1, "S2": 2}
        assert "[1]" in final_report
        assert "[2]" in final_report
        assert "[1, 2]" in final_report
        assert "[S5" not in final_report
        assert "[S2" not in final_report
        refs = final_report.split("## References")[1]
        pos_1 = refs.index("- [1] Ovadia et al.")
        pos_2 = refs.index("- [2] Latency Study")
        assert pos_1 < pos_2

        # Standalone renumber_citations preserves internal map
        renumbered, cmap = renumber_citations(
            "# Demo\n\nFirst [S2-C3] then [S5-C1].\n\n## References\n- [S2] X",
            sources,
        )
        assert cmap == {"S2": 1, "S5": 2}
        assert "First [1] then [2]." in renumbered
