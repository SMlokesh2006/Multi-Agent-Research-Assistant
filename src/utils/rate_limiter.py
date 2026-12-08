"""Token-bucket and interval rate limiters for external APIs (Gemini, arXiv, SEC EDGAR).

Ensures API requests stay within provider limits (e.g. Gemini 15 RPM,
arXiv 1 req / 3s, SEC EDGAR < 10 req/s) with exponential backoff on 429/5xx.
"""

from __future__ import annotations

import asyncio
import logging
import random
import time

import httpx

logger = logging.getLogger(__name__)


class RateLimiter:
    """Token-bucket + minimum-interval rate limiter with async retry support.

    Args:
        rpm: Maximum requests per minute (when ``rps`` is not set).
        max_retries: Maximum number of retries on transient / rate-limit errors.
        base_delay: Base delay in seconds for exponential backoff.
        min_interval: Minimum elapsed seconds enforced between consecutive requests.
        rps: Optional requests-per-second cap (overrides ``rpm`` refill rate when set).
    """

    def __init__(
        self,
        rpm: int = 15,
        max_retries: int = 5,
        base_delay: float = 2.0,
        min_interval: float = 0.0,
        rps: float | None = None,
    ):
        self.rpm = rpm
        self.rps = rps
        self.max_retries = max_retries
        self.base_delay = base_delay
        self.min_interval = max(0.0, float(min_interval))

        # Token bucket state
        capacity = float(rps) if rps is not None else float(rpm)
        self._tokens = capacity
        self._max_tokens = capacity
        self._refill_rate = float(rps) if rps is not None else (rpm / 60.0)
        self._last_refill = time.monotonic()
        self._last_request_at = 0.0
        self._lock = asyncio.Lock()

        # Stats
        self.total_requests = 0
        self.total_waits = 0
        self.total_wait_time = 0.0

    def _refill(self) -> None:
        """Refill tokens based on elapsed time."""
        now = time.monotonic()
        elapsed = now - self._last_refill
        self._tokens = min(self._max_tokens, self._tokens + elapsed * self._refill_rate)
        self._last_refill = now

    async def acquire(self) -> None:
        """Acquire a token and respect ``min_interval``, waiting if necessary."""
        async with self._lock:
            if self.min_interval > 0 and self._last_request_at > 0:
                since_last = time.monotonic() - self._last_request_at
                if since_last < self.min_interval:
                    wait_for_interval = self.min_interval - since_last
                    self.total_waits += 1
                    self.total_wait_time += wait_for_interval
                    await asyncio.sleep(wait_for_interval)

            self._refill()

            if self._tokens < 1.0:
                wait_time = (1.0 - self._tokens) / self._refill_rate
                jitter = random.uniform(0, 0.25)
                total_wait = wait_time + jitter

                logger.info(f"Rate limiter: waiting {total_wait:.1f}s (tokens={self._tokens:.2f})")
                self.total_waits += 1
                self.total_wait_time += total_wait

                await asyncio.sleep(total_wait)
                self._refill()

            self._tokens -= 1.0
            self._last_request_at = time.monotonic()
            self.total_requests += 1

    @staticmethod
    def _is_retryable(exc: Exception) -> bool:
        """Return True for HTTP 429/5xx, timeouts, and LLM rate-limit messages."""
        if isinstance(exc, httpx.HTTPStatusError):
            status = exc.response.status_code
            return status == 429 or 500 <= status < 600
        if isinstance(exc, (httpx.TimeoutException, httpx.TransportError)):
            return True

        error_msg = str(exc).lower()
        return any(
            phrase in error_msg
            for phrase in [
                "rate limit",
                "429",
                "500",
                "502",
                "503",
                "504",
                "quota",
                "resource exhausted",
                "temporarily unavailable",
            ]
        )

    async def execute_with_retry(self, coro_factory, *args, **kwargs):
        """Execute an async callable with rate limiting and exponential backoff."""
        last_exception = None

        for attempt in range(self.max_retries + 1):
            await self.acquire()

            try:
                return await coro_factory(*args, **kwargs)
            except Exception as e:
                last_exception = e

                if not self._is_retryable(e) or attempt >= self.max_retries:
                    raise

                delay = self.base_delay * (2**attempt) + random.uniform(0, 0.5)
                logger.warning(
                    f"Retryable error (attempt {attempt + 1}/{self.max_retries}), "
                    f"retrying in {delay:.1f}s: {e}"
                )
                await asyncio.sleep(delay)

        raise last_exception  # type: ignore[misc]

    @property
    def stats(self) -> dict:
        """Return usage statistics."""
        return {
            "total_requests": self.total_requests,
            "total_waits": self.total_waits,
            "total_wait_time_seconds": round(self.total_wait_time, 2),
            "tokens_remaining": round(self._tokens, 2),
        }


# ── Named bucket registry ────────────────────────────────────

_limiters: dict[str, RateLimiter] = {}


def get_rate_limiter(
    rpm: int = 15,
    name: str = "gemini",
    min_interval: float = 0.0,
    rps: float | None = None,
    max_retries: int = 5,
    base_delay: float = 2.0,
) -> RateLimiter:
    """Get or create a named rate-limiter bucket (default: ``'gemini'``)."""
    if name not in _limiters:
        _limiters[name] = RateLimiter(
            rpm=rpm,
            max_retries=max_retries,
            base_delay=base_delay,
            min_interval=min_interval,
            rps=rps,
        )
    return _limiters[name]


def reset_rate_limiters() -> None:
    """Clear all cached rate-limiter buckets (primarily for tests)."""
    _limiters.clear()
