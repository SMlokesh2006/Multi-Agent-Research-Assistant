"""Unit tests for the shared Gemini LLM call wrapper, retry/fallback, and degraded handling."""

from __future__ import annotations

import asyncio
import sys
from types import SimpleNamespace
from unittest.mock import MagicMock

import httpx
import pytest
from langgraph.graph import END

import src.utils.llm as llm_mod
from src.agents.analyst import analyst
from src.agents.content_reader import _summarise_content
from src.agents.critic import critic
from src.agents.supervisor_fixed import plan_research
from src.agents.writer import writer
from src.config import GeminiConfig, Settings
from src.graph import route_after_critic
from src.state import EvidenceChunk, SourceDocument, create_initial_state, merge_llm_stats
from src.utils.cache import ResponseCache
from src.utils.llm import (
    LLMBadRequestError,
    LLMModelNotFoundError,
    LLMStatsTracker,
    LLMTransientError,
    invoke_llm,
    llm_run_context,
    track_llm_node,
    validate_gemini_model,
)
from src.utils.rate_limiter import RateLimiter


def _http_error(status_code: int, body: str = "error", headers: dict | None = None) -> httpx.HTTPStatusError:
    req = httpx.Request("POST", "https://generativelanguage.googleapis.com/v1beta/models/x")
    resp = httpx.Response(status_code, text=body, headers=headers or {}, request=req)
    return httpx.HTTPStatusError(f"HTTP {status_code}: {body}", request=req, response=resp)


class TestRetryFallbackAndRateLimiter:
    """Tests for retry backoff, Retry-After, 4xx fail-fast, fallback chain, and rate limiting."""

    async def test_503_then_success_retries_with_backoff_and_records_stats(self, monkeypatch):
        sleep_calls: list[float] = []

        async def fake_sleep(delay: float) -> None:
            sleep_calls.append(delay)

        monkeypatch.setattr(llm_mod.asyncio, "sleep", fake_sleep)
        monkeypatch.setattr(llm_mod.random, "uniform", lambda a, b: 0.1)

        attempts = {"count": 0}

        class FlakyLLM:
            async def ainvoke(self, prompt):
                attempts["count"] += 1
                if attempts["count"] <= 2:
                    raise _http_error(503, "ServiceUnavailable")
                return SimpleNamespace(content="Recovered answer")

        limiter = RateLimiter(rpm=600, max_retries=0, base_delay=0.01)

        with llm_run_context() as run_tracker:
            with track_llm_node("writer") as node_tracker:
                out = await invoke_llm(
                    node="writer",
                    prompt="Write report",
                    build_llm=lambda model=None: FlakyLLM(),
                    extract_text=True,
                    max_attempts=4,
                    base_delay=1.0,
                    limiter=limiter,
                )

        assert out == "Recovered answer"
        assert attempts["count"] == 3
        # Exponential backoff + jitter: 1.0 + 0.1, 2.0 + 0.1
        assert sleep_calls == [pytest.approx(1.1), pytest.approx(2.1)]
        # Rate limiter counted every attempt (initial + 2 retries)
        assert limiter.total_requests == 3
        stats = node_tracker.delta
        assert stats["calls"] == 1
        assert stats["attempts"] == 3
        assert stats["retries"] == 2
        assert stats["failures_by_status_code"] == {"503": 2}
        assert stats["per_node_failures"] == {}
        assert run_tracker.to_dict() == stats

    async def test_persistent_503_raises_after_max_attempts_and_respects_limiter(self, monkeypatch):
        sleep_calls: list[float] = []

        async def fake_sleep(delay: float) -> None:
            sleep_calls.append(delay)

        monkeypatch.setattr(llm_mod.asyncio, "sleep", fake_sleep)
        monkeypatch.setattr(llm_mod.random, "uniform", lambda a, b: 0.0)

        class AlwaysDownLLM:
            async def ainvoke(self, prompt):
                raise _http_error(503, "ServiceUnavailable")

        limiter = RateLimiter(rpm=600, max_retries=0, base_delay=0.01)
        acquire_calls = {"n": 0}
        orig_acquire = limiter.acquire

        async def tracked_acquire():
            acquire_calls["n"] += 1
            await orig_acquire()

        monkeypatch.setattr(limiter, "acquire", tracked_acquire)

        with llm_run_context() as run_tracker:
            with pytest.raises(LLMTransientError) as exc_info:
                await invoke_llm(
                    node="analyst",
                    prompt="Analyse",
                    build_llm=lambda model=None: AlwaysDownLLM(),
                    primary_model="gemini-3.5-flash-lite",
                    fallback_model="",
                    max_attempts=4,
                    base_delay=1.0,
                    limiter=limiter,
                )

        assert exc_info.value.status_code == 503
        assert exc_info.value.attempts == 4
        assert sleep_calls == [1.0, 2.0, 4.0]
        assert acquire_calls["n"] == 4
        assert limiter.total_requests == 4
        stats = run_tracker.to_dict()
        assert stats["calls"] == 1
        assert stats["attempts"] == 4
        assert stats["retries"] == 3
        assert stats["failures_by_status_code"] == {"503": 4}
        assert stats["per_node_failures"] == {"analyst": 1}

    async def test_429_honors_retry_after_header(self, monkeypatch):
        sleep_calls: list[float] = []

        async def fake_sleep(delay: float) -> None:
            sleep_calls.append(delay)

        monkeypatch.setattr(llm_mod.asyncio, "sleep", fake_sleep)
        attempts = {"n": 0}

        class RateLimitedLLM:
            async def ainvoke(self, prompt):
                attempts["n"] += 1
                if attempts["n"] == 1:
                    raise _http_error(429, "Too Many Requests", headers={"Retry-After": "7.5"})
                return SimpleNamespace(content="ok")

        limiter = RateLimiter(rpm=600)
        res = await invoke_llm(
            node="writer",
            prompt="Hi",
            build_llm=lambda model=None: RateLimitedLLM(),
            extract_text=True,
            max_attempts=4,
            base_delay=1.0,
            limiter=limiter,
        )
        assert res == "ok"
        assert sleep_calls == [pytest.approx(7.5)]
        assert limiter.total_requests == 2

    async def test_404_and_400_fail_fast_without_retries(self, monkeypatch):
        sleep_calls: list[float] = []

        async def fake_sleep(delay: float) -> None:
            sleep_calls.append(delay)

        monkeypatch.setattr(llm_mod.asyncio, "sleep", fake_sleep)

        calls_404 = {"n": 0}

        class NotFoundLLM:
            async def ainvoke(self, prompt):
                calls_404["n"] += 1
                raise _http_error(404, "models/gemini-bad-name is not found")

        limiter = RateLimiter(rpm=600)
        with llm_run_context() as tracker_404:
            with pytest.raises(LLMModelNotFoundError) as exc_404:
                await invoke_llm(
                    node="supervisor",
                    prompt="Plan",
                    build_llm=lambda model=None: NotFoundLLM(),
                    primary_model="gemini-bad-name",
                    fallback_model="gemini-2.5-flash-lite",
                    max_attempts=4,
                    limiter=limiter,
                )

        assert exc_404.value.status_code == 404
        assert "GEMINI_MODEL" in str(exc_404.value)
        assert calls_404["n"] == 1
        assert sleep_calls == []
        assert tracker_404.to_dict()["retries"] == 0
        assert tracker_404.to_dict()["failures_by_status_code"] == {"404": 1}
        assert tracker_404.to_dict()["per_node_failures"] == {"supervisor": 1}

        calls_400 = {"n": 0}

        class BadReqLLM:
            async def ainvoke(self, prompt):
                calls_400["n"] += 1
                raise _http_error(400, "INVALID_ARGUMENT")

        with pytest.raises(LLMBadRequestError):
            await invoke_llm(
                node="writer",
                prompt="Write",
                build_llm=lambda model=None: BadReqLLM(),
                max_attempts=4,
                limiter=limiter,
            )
        assert calls_400["n"] == 1
        assert sleep_calls == []

    async def test_fallback_model_chain_used_after_primary_exhausted(self, monkeypatch):
        async def noop_sleep(d: float) -> None:
            return None

        monkeypatch.setattr(llm_mod.asyncio, "sleep", noop_sleep)
        called_models: list[str] = []

        def fake_build(model: str | None = None):
            called_models.append(model or "")

            class FakeModelLLM:
                async def ainvoke(self, prompt):
                    if model == "gemini-primary":
                        raise _http_error(503, "Primary overloaded")
                    return SimpleNamespace(content="Fallback succeeded")

            return FakeModelLLM()

        limiter = RateLimiter(rpm=600)
        with track_llm_node("analyst") as node_tracker:
            out = await invoke_llm(
                node="analyst",
                prompt="Analyze",
                build_llm=fake_build,
                extract_text=True,
                primary_model="gemini-primary",
                fallback_model="gemini-2.5-flash-lite",
                max_attempts=2,
                base_delay=0.01,
                limiter=limiter,
            )

        assert out == "Fallback succeeded"
        assert called_models == ["gemini-primary", "gemini-primary", "gemini-2.5-flash-lite"]
        stats = node_tracker.delta
        assert stats["calls"] == 1
        assert stats["attempts"] == 3
        assert stats["retries"] == 1
        assert stats["fallbacks_used"] == 1
        assert stats["failures_by_status_code"] == {"503": 2}
        assert stats["per_node_failures"] == {}

    async def test_startup_model_validation_fails_fast_on_404(self):
        class FakeAsyncModels:
            async def get(self, *, model: str):
                if model == "gemini-nonexistent":
                    raise _http_error(404, f"Model {model} not found")
                return SimpleNamespace(display_name="Gemini Valid")

        fake_client = SimpleNamespace(aio=SimpleNamespace(models=FakeAsyncModels()))

        ok = await validate_gemini_model("gemini-2.5-flash-lite", client=fake_client)
        assert ok["validated"] is True

        with pytest.raises(LLMModelNotFoundError) as exc:
            await validate_gemini_model("gemini-nonexistent", client=fake_client)
        assert exc.value.status_code == 404


class TestNoSilentDefaultsAndDegradedFlow:
    """Tests ensuring failures raise typed errors, Critic returns 'error', and degraded is flagged."""

    async def test_critic_failure_never_yields_approve_and_sets_degraded(self, monkeypatch, tmp_path):
        async def noop_sleep(d: float) -> None:
            return None

        monkeypatch.setattr(llm_mod.asyncio, "sleep", noop_sleep)
        critic_mod = sys.modules["src.agents.critic"]
        temp_cache = ResponseCache(db_path=str(tmp_path / "cache.db"))

        class FailingCriticStructured:
            async def ainvoke(self, prompt: str):
                raise _http_error(503, "ServiceUnavailable")

        fake_llm = MagicMock()
        fake_llm.with_structured_output.return_value = FailingCriticStructured()
        monkeypatch.setattr(critic_mod, "_build_llm", lambda model=None: fake_llm)
        monkeypatch.setattr(critic_mod, "get_cache", lambda **kw: temp_cache)
        monkeypatch.setattr(
            llm_mod,
            "settings",
            Settings(
                gemini=GeminiConfig(
                    model="gemini-3.5-flash-lite",
                    fallback_model="",
                    max_attempts=2,
                    retry_base_delay=0.0,
                )
            ),
        )

        state = create_initial_state("Test query", max_revisions=2)
        state["report"] = "# Report\n\nSome factual claim [S1-C1]."
        state["evidence"] = {
            "S1-C1": EvidenceChunk("S1-C1", "S1", "Evidence text.").to_dict()
        }

        out = await critic(state)
        verdict = out["critique_history"][0]["verdict"]
        assert verdict == "error"
        assert verdict != "approve"
        assert out["degraded"] is True
        assert out["status"] == "degraded"
        assert out["citation_support_rate"] == 0.0
        assert out["degraded_reasons"]
        assert out["llm_stats"]["per_node_failures"]["critic"] == 1
        assert out["llm_stats"]["failures_by_status_code"]["503"] == 2
        assert route_after_critic({**state, **out}) == END

    async def test_writer_marks_degraded_when_analyst_failed(self, monkeypatch, tmp_path):
        writer_mod = sys.modules["src.agents.writer"]
        temp_cache = ResponseCache(db_path=str(tmp_path / "cache.db"))

        class FakeWriterLLM:
            async def ainvoke(self, prompt: str):
                return SimpleNamespace(
                    content="# Research Report: Q\n\n## Executive Summary\nFact 10% [S1-C1]."
                )

        monkeypatch.setattr(writer_mod, "_build_llm", lambda model=None: FakeWriterLLM())
        monkeypatch.setattr(writer_mod, "get_cache", lambda **kw: temp_cache)

        state = create_initial_state("Q")
        state["sources"] = {"S1": SourceDocument("S1", "web", "Doc", "https://example.com").to_dict()}
        state["evidence"] = {"S1-C1": EvidenceChunk("S1-C1", "S1", "Fact 10%.").to_dict()}
        state["analysis"] = {"key_findings": [], "conflicts": [], "knowledge_gaps": []}
        state["llm_stats"] = merge_llm_stats(None, {"per_node_failures": {"analyst": 1}})

        out = await writer(state)
        assert out["degraded"] is True
        assert any("analyst" in r.lower() for r in out["degraded_reasons"])

    async def test_supervisor_and_content_reader_do_not_silently_substitute_defaults(self, monkeypatch, tmp_path):
        sup_mod = sys.modules["src.agents.supervisor_fixed"]
        temp_cache = ResponseCache(db_path=str(tmp_path / "cache.db"))

        class FailingPlanLLM:
            async def ainvoke(self, prompt: str):
                raise _http_error(404, "Bad model")

        monkeypatch.setattr(sup_mod, "_build_llm", lambda model=None: FailingPlanLLM())
        monkeypatch.setattr(sup_mod, "get_cache", lambda **kw: temp_cache)

        with pytest.raises(LLMModelNotFoundError):
            await plan_research("What is RAG?")

        class FailingSummaryLLM:
            async def ainvoke(self, prompt: str):
                raise _http_error(400, "Bad request")

        with pytest.raises(LLMBadRequestError):
            await _summarise_content(FailingSummaryLLM(), "https://example.com", "Title", "Body content")

    async def test_analyst_happy_path_returns_llm_stats_and_no_errors(self, monkeypatch, tmp_path):
        analyst_mod = sys.modules["src.agents.analyst"]
        temp_cache = ResponseCache(db_path=str(tmp_path / "cache.db"))

        class FakeAnalystLLM:
            async def ainvoke(self, prompt: str):
                return SimpleNamespace(
                    content=(
                        '{"key_findings": [{"claim": "Fact 1", "evidence": "Ev", '
                        '"cited_chunk_ids": ["S1-C1"], "confidence": 0.9}], '
                        '"conflicts": [], "knowledge_gaps": [], "follow_up_queries": []}'
                    )
                )

        monkeypatch.setattr(analyst_mod, "_build_llm", lambda model=None: FakeAnalystLLM())
        monkeypatch.setattr(analyst_mod, "get_cache", lambda **kw: temp_cache)

        state = create_initial_state("Q")
        state["evidence"] = {"S1-C1": EvidenceChunk("S1-C1", "S1", "Evidence text.").to_dict()}
        state["sources"] = {"S1": SourceDocument("S1", "web", "Title", "https://example.com").to_dict()}

        out = await analyst(state)
        assert out["status"] == "analysis_complete"
        assert out["errors"] == []
        assert out["llm_stats"]["calls"] == 1
        assert len(out["analysis"]["key_findings"]) == 1
