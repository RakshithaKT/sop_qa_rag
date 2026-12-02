import logging
import threading
import time
from collections import deque
from typing import Any, Callable, TypeVar

from config import MODEL_RATE_LIMITS

log = logging.getLogger(__name__)

T = TypeVar("T")

MINUTE_WINDOW = 60.0
DAY_WINDOW = 86400.0


class RateLimitExceeded(Exception):
    """Raised when a model's rate limit is exceeded and cannot be satisfied."""

    def __init__(self, model: str, limit_type: str, retry_after: float):
        self.model = model
        self.limit_type = limit_type
        self.retry_after = retry_after
        super().__init__(
            f"Rate limit ({limit_type}) exceeded for model '{model}'. "
            f"Retry after {retry_after:.2f}s."
        )


def estimate_tokens(text: str, max_completion_tokens: int = 0) -> int:
    """Roughly estimate token count (~4 chars per token) plus completion budget."""
    prompt_tokens = max(1, len(text) // 4) if text else 0
    return prompt_tokens + max(0, max_completion_tokens)


class ModelRateLimiter:
    """
    Thread-safe, per-model sliding-window rate limiter enforcing RPM, RPD, TPM, and TPD.
    """

    def __init__(self, limits_map: dict[str, dict[str, int | None]] | None = None):
        self._limits_map = limits_map if limits_map is not None else MODEL_RATE_LIMITS
        self._lock = threading.Lock()
        # Per-model deques storing (timestamp, tokens)
        self._minute_history: dict[str, deque[tuple[float, int]]] = {}
        self._day_history: dict[str, deque[tuple[float, int]]] = {}

    def _get_limits(self, model: str) -> dict[str, int | None] | None:
        return self._limits_map.get(model)

    def _prune(self, model: str, now: float) -> None:
        m_hist = self._minute_history.setdefault(model, deque())
        while m_hist and (now - m_hist[0][0]) >= MINUTE_WINDOW:
            m_hist.popleft()

        d_hist = self._day_history.setdefault(model, deque())
        while d_hist and (now - d_hist[0][0]) >= DAY_WINDOW:
            d_hist.popleft()

    def _check_capacity(
        self, model: str, estimated_tokens: int, now: float
    ) -> tuple[bool, str | None, float]:
        limits = self._get_limits(model)
        if not limits:
            return True, None, 0.0

        self._prune(model, now)
        m_hist = self._minute_history[model]
        d_hist = self._day_history[model]

        rpm = limits.get("rpm")
        if rpm is not None and len(m_hist) >= rpm:
            wait = MINUTE_WINDOW - (now - m_hist[0][0])
            return False, "RPM", max(0.05, wait)

        rpd = limits.get("rpd")
        if rpd is not None and len(d_hist) >= rpd:
            wait = DAY_WINDOW - (now - d_hist[0][0])
            return False, "RPD", max(0.05, wait)

        tpm = limits.get("tpm")
        if tpm is not None and estimated_tokens > 0:
            used_tpm = sum(t for _, t in m_hist)
            if used_tpm + estimated_tokens > tpm and len(m_hist) > 0:
                wait = MINUTE_WINDOW - (now - m_hist[0][0])
                return False, "TPM", max(0.05, wait)

        tpd = limits.get("tpd")
        if tpd is not None and estimated_tokens > 0:
            used_tpd = sum(t for _, t in d_hist)
            if used_tpd + estimated_tokens > tpd and len(d_hist) > 0:
                wait = DAY_WINDOW - (now - d_hist[0][0])
                return False, "TPD", max(0.05, wait)

        return True, None, 0.0

    def acquire(
        self,
        model: str,
        estimated_tokens: int = 0,
        block: bool = True,
        max_wait: float = 65.0,
    ) -> float:
        """
        Acquire permission to make a request for `model`.
        Returns the timestamp key used for the reservation so token usage can be reconciled.
        """
        start = time.monotonic()
        while True:
            now = time.time()
            with self._lock:
                ok, limit_type, wait_sec = self._check_capacity(model, estimated_tokens, now)
                if ok:
                    self._minute_history.setdefault(model, deque()).append((now, estimated_tokens))
                    self._day_history.setdefault(model, deque()).append((now, estimated_tokens))
                    return now

            if not block:
                raise RateLimitExceeded(model, limit_type or "UNKNOWN", wait_sec)

            elapsed = time.monotonic() - start
            if elapsed + wait_sec > max_wait:
                raise RateLimitExceeded(model, limit_type or "UNKNOWN", wait_sec)

            sleep_time = min(wait_sec, 5.0)
            log.info(
                "Rate limit (%s) reached for '%s'. Waiting %.2fs...",
                limit_type,
                model,
                sleep_time,
            )
            time.sleep(sleep_time)

    def reconcile_tokens(self, model: str, timestamp: float, actual_tokens: int) -> None:
        """Update the recorded token count for a request once actual usage is known."""
        if actual_tokens < 0:
            return
        with self._lock:
            for hist in (self._minute_history.get(model), self._day_history.get(model)):
                if not hist:
                    continue
                for idx in range(len(hist) - 1, -1, -1):
                    ts, _ = hist[idx]
                    if ts == timestamp:
                        hist[idx] = (ts, actual_tokens)
                        break


# Global singleton rate limiter
rate_limiter = ModelRateLimiter()


def call_with_rate_limit(
    model: str,
    fn: Callable[[], T],
    estimated_tokens: int = 0,
    block: bool = True,
    max_wait: float = 65.0,
    max_retries: int = 3,
) -> T:
    """
    Execute `fn()` under per-model rate limiting with reactive 429 retry/backoff.
    """
    try:
        from groq import RateLimitError as GroqRateLimitError
    except ImportError:
        GroqRateLimitError = ()  # type: ignore[assignment]

    last_exc: Exception | None = None
    for attempt in range(max_retries + 1):
        ts = rate_limiter.acquire(
            model=model,
            estimated_tokens=estimated_tokens,
            block=block,
            max_wait=max_wait,
        )
        try:
            result: Any = fn()
            usage = getattr(result, "usage", None)
            total_tokens = getattr(usage, "total_tokens", None)
            if isinstance(total_tokens, int):
                rate_limiter.reconcile_tokens(model, ts, total_tokens)
            return result
        except GroqRateLimitError as exc:
            last_exc = exc
            if attempt >= max_retries:
                raise
            retry_after = 2.0 * (2**attempt)
            response = getattr(exc, "response", None)
            if response is not None:
                header_val = response.headers.get("retry-after")
                if header_val:
                    try:
                        retry_after = float(header_val)
                    except ValueError:
                        pass
            log.warning(
                "Groq 429 RateLimitError for '%s' (attempt %d/%d). Retrying in %.2fs...",
                model,
                attempt + 1,
                max_retries,
                retry_after,
            )
            time.sleep(retry_after)

    if last_exc is not None:
        raise last_exc
    raise RuntimeError("Unexpected exit from call_with_rate_limit")
