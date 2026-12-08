"""Shared Gemini LLM call wrapper, retry/fallback engine, model validator, and stats tracker.

Every agent and evaluator calls Gemini through :func:`invoke_llm`, ensuring:
- Token-bucket rate limiting via :func:`~src.utils.rate_limiter.get_rate_limiter` on every attempt
  (including retries and fallback invocations).
- Exponential backoff with jitter on transient errors (503, 429, 500, 502, 504, timeouts),
  honoring HTTP ``Retry-After`` headers on 429 responses.
- Immediate fail-fast typed errors on non-retryable 4xx errors (e.g. 404 model not found, 400).
- Optional fallback model chain (``GEMINI_MODEL`` -> ``GEMINI_FALLBACK_MODEL``) after retries
  on the primary model are exhausted.
- Per-run & per-node LLM statistics accumulation (calls, retries, failures by status code,
  fallbacks used, per-node failures).
- Cheap startup validation of configured Gemini model names via the GenAI Models metadata API.
"""

from __future__ import annotations

import asyncio
import contextvars
import inspect
import logging
import os
import random
import re
from contextlib import contextmanager
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from typing import Any, Callable, Iterator
from unittest.mock import Mock

import httpx
from langchain_google_genai import ChatGoogleGenerativeAI
from pydantic import BaseModel

from src.config import settings
from src.state import empty_llm_stats
from src.utils import extract_text_content
from src.utils.rate_limiter import RateLimiter, get_rate_limiter

logger = logging.getLogger(__name__)


# ── Typed Exceptions ─────────────────────────────────────────


class LLMCallError(RuntimeError):
    """Base typed exception raised when a shared LLM invocation fails."""

    def __init__(
        self,
        message: str,
        *,
        node: str = "",
        model: str = "",
        status_code: int | str | None = None,
        attempts: int = 0,
        original_error: Exception | None = None,
        is_retryable: bool = False,
    ) -> None:
        super().__init__(message)
        self.node = node
        self.model = model
        self.status_code = status_code
        self.attempts = attempts
        self.original_error = original_error
        self.is_retryable = is_retryable


class LLMModelNotFoundError(LLMCallError):
    """Raised immediately (no retry) when a configured Gemini model returns HTTP 404."""


class LLMBadRequestError(LLMCallError):
    """Raised immediately (no retry) on non-retryable 4xx client errors (400/401/403/422)."""


class LLMTransientError(LLMCallError):
    """Raised when retries (and any fallback models) are exhausted on 503/429/5xx/timeouts."""


class LLMStructuredOutputError(LLMCallError):
    """Raised when structured output or JSON parsing fails without fallback."""


# ── Stats Tracking ───────────────────────────────────────────


class LLMStatsTracker:
    """Mutable accumulator for LLM call, retry, failure, and fallback metrics."""

    def __init__(self) -> None:
        self._data: dict[str, Any] = empty_llm_stats()

    def record_call(self) -> None:
        self._data["calls"] += 1

    def record_attempt(self) -> None:
        self._data["attempts"] += 1

    def record_retry(self) -> None:
        self._data["retries"] += 1

    def record_fallback(self) -> None:
        self._data["fallbacks_used"] += 1

    def record_failure(self, status_code: int | str | None) -> None:
        key = str(status_code) if status_code is not None else "unknown"
        counts = self._data["failures_by_status_code"]
        counts[key] = counts.get(key, 0) + 1

    def record_node_failure(self, node: str) -> None:
        key = node or "unknown"
        counts = self._data["per_node_failures"]
        counts[key] = counts.get(key, 0) + 1

    @property
    def delta(self) -> dict[str, Any]:
        """Return a JSON-safe snapshot of tracked counters."""
        return {
            "calls": self._data["calls"],
            "attempts": self._data["attempts"],
            "retries": self._data["retries"],
            "failures_by_status_code": dict(self._data["failures_by_status_code"]),
            "fallbacks_used": self._data["fallbacks_used"],
            "per_node_failures": dict(self._data["per_node_failures"]),
        }

    def to_dict(self) -> dict[str, Any]:
        return self.delta


_run_tracker_var: contextvars.ContextVar[LLMStatsTracker | None] = contextvars.ContextVar(
    "llm_run_tracker", default=None
)
_node_tracker_var: contextvars.ContextVar[LLMStatsTracker | None] = contextvars.ContextVar(
    "llm_node_tracker", default=None
)


@contextmanager
def llm_run_context(tracker: LLMStatsTracker | None = None) -> Iterator[LLMStatsTracker]:
    """Bind a run-scoped :class:`LLMStatsTracker` for recording stats even on mid-run errors."""
    active = tracker or LLMStatsTracker()
    token = _run_tracker_var.set(active)
    try:
        yield active
    finally:
        _run_tracker_var.reset(token)


@contextmanager
def track_llm_node(node: str) -> Iterator[LLMStatsTracker]:
    """Bind a node-scoped :class:`LLMStatsTracker` whose ``delta`` can be returned to state."""
    del node  # Node name is passed per invoke_llm call
    active = LLMStatsTracker()
    token = _node_tracker_var.set(active)
    try:
        yield active
    finally:
        _node_tracker_var.reset(token)


def get_active_run_tracker() -> LLMStatsTracker | None:
    """Return the active run-scoped tracker if running inside :func:`llm_run_context`."""
    return _run_tracker_var.get()


def _active_trackers(explicit: LLMStatsTracker | None) -> list[LLMStatsTracker]:
    trackers: list[LLMStatsTracker] = []
    seen_ids: set[int] = set()
    for candidate in (explicit, _node_tracker_var.get(), _run_tracker_var.get()):
        if candidate is not None and id(candidate) not in seen_ids:
            seen_ids.add(id(candidate))
            trackers.append(candidate)
    return trackers


# ── Error Classification & Retry-After Parsing ───────────────

_RETRY_AFTER_TEXT_RE = re.compile(r"retry[- ]?after[:=\s]+(\d+(?:\.\d+)?)\s*s?", re.I)


def _extract_retry_after(exc: Exception) -> float | None:
    """Extract Retry-After delay in seconds from exception attributes or HTTP headers."""
    direct = getattr(exc, "retry_after", None)
    if isinstance(direct, (int, float)):
        return max(0.0, min(float(direct), 120.0))

    headers = getattr(exc, "headers", None)
    if headers is None:
        response = getattr(exc, "response", None)
        if response is not None:
            headers = getattr(response, "headers", None)

    if headers:
        raw_val = None
        if hasattr(headers, "items"):
            for k, v in headers.items():
                if str(k).lower() == "retry-after":
                    raw_val = v
                    break
        elif hasattr(headers, "get"):
            raw_val = headers.get("Retry-After") or headers.get("retry-after")

        if raw_val is not None:
            text = str(raw_val).strip()
            try:
                return max(0.0, min(float(text), 120.0))
            except ValueError:
                try:
                    dt = parsedate_to_datetime(text)
                    if dt.tzinfo is None:
                        dt = dt.replace(tzinfo=timezone.utc)
                    delta = (dt - datetime.now(timezone.utc)).total_seconds()
                    return max(0.0, min(delta, 120.0))
                except Exception:
                    pass

    match = _RETRY_AFTER_TEXT_RE.search(str(exc))
    if match:
        try:
            return max(0.0, min(float(match.group(1)), 120.0))
        except ValueError:
            pass
    return None


def _extract_status_code(exc: Exception) -> int | None:
    """Extract numeric HTTP status code from an exception if available."""
    for attr in ("status_code", "code"):
        val = getattr(exc, attr, None)
        if isinstance(val, int) and 100 <= val <= 599:
            return val
    response = getattr(exc, "response", None)
    if response is not None:
        val = getattr(response, "status_code", None)
        if isinstance(val, int) and 100 <= val <= 599:
            return val
    return None


def classify_llm_error(exc: Exception) -> tuple[int | str | None, bool, float | None]:
    """Classify an LLM exception as ``(status_code, is_retryable, retry_after_seconds)``."""
    chain: list[Exception] = []
    cur: BaseException | None = exc
    for _ in range(6):
        if not isinstance(cur, Exception) or cur in chain:
            break
        chain.append(cur)
        cur = cur.__cause__ or cur.__context__

    retry_after: float | None = None
    for item in chain:
        if retry_after is None:
            retry_after = _extract_retry_after(item)

    for item in chain:
        if isinstance(item, (asyncio.TimeoutError, TimeoutError, httpx.TimeoutException)):
            return ("timeout", True, retry_after)
        if isinstance(item, httpx.TransportError):
            return ("transport_error", True, retry_after)

        status = _extract_status_code(item)
        if status is not None:
            if status == 429 or status == 408 or 500 <= status < 600:
                return (status, True, retry_after)
            if 400 <= status < 500:
                return (status, False, None)

    msg = " ".join(str(item).lower() for item in chain)
    if "404" in msg or ("not found" in msg and "model" in msg) or "not_found" in msg:
        return (404, False, None)
    for client_code, markers in (
        (401, ("401", "unauthorized", "invalid api key", "api key not valid")),
        (403, ("403", "permission_denied", "permission denied", "forbidden")),
        (400, ("400", "invalid_argument", "invalid argument", "bad request")),
        (422, ("422", "unprocessable")),
    ):
        if any(m in msg for m in markers):
            return (client_code, False, None)

    if any(m in msg for m in ("429", "rate limit", "resource exhausted", "too many requests", "quota")):
        return (429, True, retry_after)
    if any(m in msg for m in ("503", "service unavailable", "serviceunavailable", "overloaded")):
        return (503, True, retry_after)
    if "504" in msg or "gateway timeout" in msg:
        return (504, True, retry_after)
    if "502" in msg or "bad gateway" in msg:
        return (502, True, retry_after)
    if "500" in msg or "internal server error" in msg or "temporarily unavailable" in msg:
        return (500, True, retry_after)
    if "timed out" in msg or "timeout" in msg:
        return ("timeout", True, retry_after)

    return (None, False, None)


def _wrap_terminal_error(
    exc: Exception,
    *,
    node: str,
    model: str,
    status_code: int | str | None,
    attempts: int,
    is_retryable: bool,
) -> LLMCallError:
    """Wrap an exception into the appropriate typed :class:`LLMCallError` subclass."""
    if isinstance(exc, LLMCallError):
        return exc

    if status_code == 404:
        return LLMModelNotFoundError(
            f"Gemini model '{model}' not found (HTTP 404). "
            f"Check GEMINI_MODEL / GEMINI_FALLBACK_MODEL in .env: {exc}",
            node=node,
            model=model,
            status_code=404,
            attempts=attempts,
            original_error=exc,
            is_retryable=False,
        )

    if isinstance(status_code, int) and 400 <= status_code < 500 and status_code != 429:
        return LLMBadRequestError(
            f"Gemini client error (HTTP {status_code}) in '{node}' for model '{model}': {exc}",
            node=node,
            model=model,
            status_code=status_code,
            attempts=attempts,
            original_error=exc,
            is_retryable=False,
        )

    if is_retryable:
        return LLMTransientError(
            f"Gemini call failed in '{node}' after {attempts} attempt(s) "
            f"(model='{model}', status={status_code}): {exc}",
            node=node,
            model=model,
            status_code=status_code,
            attempts=attempts,
            original_error=exc,
            is_retryable=True,
        )

    return LLMCallError(
        str(exc),
        node=node,
        model=model,
        status_code=status_code,
        attempts=attempts,
        original_error=exc,
        is_retryable=False,
    )


# ── Model Construction & Chain Resolution ────────────────────


def build_chat_model(
    *,
    model: str | None = None,
    temperature: float | None = None,
    max_output_tokens: int | None = None,
) -> ChatGoogleGenerativeAI:
    """Construct a :class:`ChatGoogleGenerativeAI` client from settings."""
    return ChatGoogleGenerativeAI(
        model=model or settings.gemini.model,
        temperature=settings.gemini.temperature if temperature is None else temperature,
        max_output_tokens=(
            settings.gemini.max_output_tokens
            if max_output_tokens is None
            else max_output_tokens
        ),
        google_api_key=settings.google_api_key,
    )


def resolve_model_chain(
    primary_model: str | None = None,
    fallback_model: str | None = None,
) -> list[str]:
    """Return the ordered deduplicated model chain ``[primary, *fallbacks]``."""
    primary = (primary_model or settings.gemini.model).strip()
    raw_fallback = (
        fallback_model
        if fallback_model is not None
        else settings.gemini.fallback_model
    )
    chain: list[str] = [primary] if primary else []
    for candidate in str(raw_fallback or "").split(","):
        cleaned = candidate.strip()
        if cleaned and cleaned not in chain:
            chain.append(cleaned)
    return chain or [settings.gemini.model]


def _instantiate_for_model(
    build_llm: Callable[..., Any],
    model_name: str,
) -> Any:
    """Instantiate an LLM client using ``build_llm``, supporting both 0-arg and model-arg builders."""
    try:
        sig = inspect.signature(build_llm)
        params = list(sig.parameters.values())
        accepts_model = any(
            p.kind in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD)
            or p.name == "model"
            or len(params) >= 1
            for p in params
        )
    except (ValueError, TypeError):
        accepts_model = False

    if accepts_model:
        try:
            return build_llm(model=model_name)
        except TypeError:
            return build_llm(model_name)

    return build_llm()


# ── Shared Async LLM Call Wrapper ────────────────────────────


async def invoke_llm(
    *,
    node: str,
    prompt: Any,
    build_llm: Callable[..., Any],
    structured_schema: type[BaseModel] | None = None,
    skip_structured_on_mock: bool = False,
    extract_text: bool = False,
    primary_model: str | None = None,
    fallback_model: str | None = None,
    max_attempts: int | None = None,
    base_delay: float | None = None,
    max_delay: float | None = None,
    limiter: RateLimiter | None = None,
    tracker: LLMStatsTracker | None = None,
    invoke_kwargs: dict[str, Any] | None = None,
) -> Any:
    """Invoke Gemini through the shared rate-limited retry and fallback pipeline.

    Args:
        node: Logical agent/node name (for error messages & ``per_node_failures``).
        prompt: Prompt string or LangChain message list passed to ``ainvoke``.
        build_llm: Callable returning a chat model (supports both 0-arg test lambdas
            and ``(model=...)`` builders).
        structured_schema: Optional Pydantic schema passed to ``with_structured_output``.
        skip_structured_on_mock: When True, skips ``with_structured_output`` if ``llm`` is a
            ``unittest.mock.Mock`` (preserving raw ``ainvoke`` mock compatibility).
        extract_text: When True and ``structured_schema`` is None, extracts plain text from
            ``response.content``.
        primary_model: Optional override for primary model name.
        fallback_model: Optional override for fallback model name(s).
        max_attempts: Max attempts per model (default from ``settings.gemini.max_attempts``, 4).
        base_delay: Initial backoff delay in seconds (default 1.0).
        max_delay: Maximum exponential backoff delay in seconds (default 16.0).
        limiter: Optional rate limiter (defaults to the shared ``gemini`` bucket).
        tracker: Optional explicit :class:`LLMStatsTracker`.
        invoke_kwargs: Extra kwargs forwarded to ``ainvoke``.
    """
    models = resolve_model_chain(primary_model=primary_model, fallback_model=fallback_model)
    attempts_limit = max(
        1,
        int(max_attempts if max_attempts is not None else settings.gemini.max_attempts),
    )
    retry_base = float(base_delay if base_delay is not None else settings.gemini.retry_base_delay)
    retry_cap = float(max_delay if max_delay is not None else settings.gemini.retry_max_delay)
    rate_limiter = limiter or get_rate_limiter(rpm=settings.gemini.rpm_limit)
    trackers = _active_trackers(tracker)
    extra_kwargs = dict(invoke_kwargs or {})

    for t in trackers:
        t.record_call()

    total_attempts = 0
    last_error: Exception | None = None
    last_status: int | str | None = None
    last_retryable = False
    last_model = models[0]

    for model_idx, model_name in enumerate(models):
        last_model = model_name
        if model_idx > 0:
            logger.warning(
                "LLM fallback (%s): switching from exhausted model to '%s'",
                node,
                model_name,
            )
            for t in trackers:
                t.record_fallback()

        for attempt_idx in range(attempts_limit):
            await rate_limiter.acquire()
            total_attempts += 1
            for t in trackers:
                t.record_attempt()

            try:
                llm = _instantiate_for_model(
                    build_llm,
                    model_name,
                )
                use_structured = structured_schema is not None and (
                    not skip_structured_on_mock
                    or (hasattr(llm, "with_structured_output") and not isinstance(llm, Mock))
                )
                target = llm.with_structured_output(structured_schema) if use_structured else llm
                maybe_coro = target.ainvoke(prompt, **extra_kwargs)
                response = await maybe_coro if inspect.isawaitable(maybe_coro) else maybe_coro
                if extract_text and not use_structured:
                    return extract_text_content(response.content)
                return response
            except Exception as exc:
                last_error = exc
                status_code, is_retryable, retry_after = classify_llm_error(exc)
                last_status = status_code
                last_retryable = is_retryable

                for t in trackers:
                    t.record_failure(status_code)

                if not is_retryable:
                    for t in trackers:
                        t.record_node_failure(node)
                    raise _wrap_terminal_error(
                        exc,
                        node=node,
                        model=model_name,
                        status_code=status_code,
                        attempts=total_attempts,
                        is_retryable=False,
                    ) from exc

                if attempt_idx < attempts_limit - 1:
                    for t in trackers:
                        t.record_retry()
                    exp_delay = min(retry_cap, retry_base * (2**attempt_idx))
                    jitter = random.uniform(0.0, min(0.5, max(0.05, retry_base * 0.5)))
                    delay = exp_delay + jitter
                    if status_code == 429 and retry_after is not None:
                        delay = max(retry_after, 0.0)
                    logger.warning(
                        "LLM transient error in '%s' (model=%s, status=%s, attempt %d/%d); "
                        "retrying in %.2fs: %s",
                        node,
                        model_name,
                        status_code,
                        attempt_idx + 1,
                        attempts_limit,
                        delay,
                        exc,
                    )
                    await asyncio.sleep(delay)
                else:
                    logger.warning(
                        "LLM attempts exhausted in '%s' for model '%s' after %d attempts "
                        "(last status=%s): %s",
                        node,
                        model_name,
                        attempts_limit,
                        status_code,
                        exc,
                    )

    for t in trackers:
        t.record_node_failure(node)
    raise _wrap_terminal_error(
        last_error or RuntimeError("Unknown LLM error"),
        node=node,
        model=last_model,
        status_code=last_status,
        attempts=total_attempts,
        is_retryable=last_retryable,
    ) from last_error


# ── Startup Model Validation ─────────────────────────────────


async def validate_gemini_model(
    model_name: str,
    *,
    api_key: str | None = None,
    client: Any | None = None,
) -> dict[str, Any]:
    """Validate that a Gemini model exists using a zero-token metadata lookup.

    Raises :class:`LLMModelNotFoundError` immediately on 404 or non-retryable 4xx
    client errors so typos like a non-existent model fail fast at startup.
    Transient/network errors log a warning and return ``validated=False``.
    """
    resolved_key = api_key if api_key is not None else os.getenv("GOOGLE_API_KEY", "")
    if client is None:
        if not resolved_key or resolved_key.startswith("your-"):
            logger.warning("Skipping Gemini startup model validation for '%s': API key not set", model_name)
            return {"model": model_name, "validated": False, "skipped": True}
        from google import genai

        client = genai.Client(api_key=resolved_key)

    try:
        model_info = await client.aio.models.get(model=model_name)
        logger.info("Validated Gemini model on startup: %s", model_name)
        return {
            "model": model_name,
            "validated": True,
            "display_name": getattr(model_info, "display_name", model_name),
        }
    except Exception as exc:
        status_code, is_retryable, _ = classify_llm_error(exc)
        if status_code == 404 or (isinstance(status_code, int) and 400 <= status_code < 500 and status_code != 429):
            raise _wrap_terminal_error(
                exc,
                node="startup",
                model=model_name,
                status_code=status_code,
                attempts=1,
                is_retryable=False,
            ) from exc
        if not is_retryable:
            # Unknown or invalid setup when validating live model
            logger.warning("Startup model check warning for '%s': %s", model_name, exc)
        else:
            logger.warning(
                "Startup model check encountered transient error (status=%s) for '%s': %s",
                status_code,
                model_name,
                exc,
            )
        return {"model": model_name, "validated": False, "warning": str(exc)}


async def validate_startup_models(
    *,
    api_key: str | None = None,
    client: Any | None = None,
) -> list[dict[str, Any]]:
    """Validate configured primary and fallback Gemini models at startup."""
    if not settings.gemini.validate_on_startup:
        return []
    results: list[dict[str, Any]] = []
    for model_name in resolve_model_chain():
        results.append(await validate_gemini_model(model_name, api_key=api_key, client=client))
    return results
