"""Resilience utilities: retry, timeout, rate limiting, and token/cost tracking."""

from __future__ import annotations

import functools
import logging
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Type

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Retry with exponential backoff
# ---------------------------------------------------------------------------

def retry_with_backoff(
    max_retries: int = 3,
    base_delay: float = 1.0,
    max_delay: float = 60.0,
    retryable_exceptions: Sequence[Type[BaseException]] = (Exception,),
) -> Callable:
    """Decorator: retry a function with exponential backoff.

    Modeled on the ssh_executor.py / lambda_api.py patterns already in the
    codebase but generalized for any callable.
    """

    def decorator(fn: Callable) -> Callable:
        @functools.wraps(fn)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            last_exc: BaseException | None = None
            for attempt in range(max_retries + 1):
                try:
                    return fn(*args, **kwargs)
                except tuple(retryable_exceptions) as exc:
                    last_exc = exc
                    if attempt == max_retries:
                        break
                    delay = min(base_delay * (2 ** attempt), max_delay)
                    logger.warning(
                        "Retry %d/%d for %s after %.1fs — %s",
                        attempt + 1, max_retries, fn.__name__, delay, exc,
                    )
                    time.sleep(delay)
            raise last_exc  # type: ignore[misc]

        return wrapper

    return decorator


# ---------------------------------------------------------------------------
# Hard timeout wrapper
# ---------------------------------------------------------------------------

class _TimeoutError(Exception):
    """Raised when a function call exceeds its time budget."""


def timeout_call(fn: Callable[..., Any], timeout_sec: float, *args: Any, **kwargs: Any) -> Any:
    """Run *fn* in a thread and raise ``_TimeoutError`` if it doesn't finish.

    Thread-based so it works regardless of OS signal support (Windows).
    """
    result: list = []
    exc_holder: list = []

    def _target() -> None:
        try:
            result.append(fn(*args, **kwargs))
        except BaseException as e:
            exc_holder.append(e)

    t = threading.Thread(target=_target, daemon=True)
    t.start()
    t.join(timeout=timeout_sec)
    if t.is_alive():
        raise _TimeoutError(
            f"{fn.__name__} did not finish within {timeout_sec}s"
        )
    if exc_holder:
        raise exc_holder[0]
    return result[0] if result else None


TimeoutError_ = _TimeoutError  # public alias


# ---------------------------------------------------------------------------
# Token-bucket rate limiter
# ---------------------------------------------------------------------------

class RateLimiter:
    """Thread-safe token-bucket rate limiter.

    Usage::

        limiter = RateLimiter(requests_per_second=1.0, burst_size=3)
        limiter.acquire()   # blocks until a token is available
    """

    def __init__(self, requests_per_second: float = 1.0, burst_size: int = 1) -> None:
        self._rate = requests_per_second
        self._burst = max(burst_size, 1)
        self._tokens = float(self._burst)
        self._last_refill = time.monotonic()
        self._lock = threading.Lock()

    def acquire(self) -> None:
        """Block until a token is available, then consume one."""
        while True:
            with self._lock:
                self._refill()
                if self._tokens >= 1.0:
                    self._tokens -= 1.0
                    return
            # Sleep for a fraction of the refill interval
            time.sleep(1.0 / self._rate / 4)

    def _refill(self) -> None:
        now = time.monotonic()
        elapsed = now - self._last_refill
        self._tokens = min(self._burst, self._tokens + elapsed * self._rate)
        self._last_refill = now


# ---------------------------------------------------------------------------
# Token / cost tracker
# ---------------------------------------------------------------------------

# Cost per million tokens (input, output) as of early 2025
_COST_TABLE: Dict[str, Tuple[float, float]] = {
    "claude":  (3.00, 15.00),
    "gemini":  (0.075, 0.30),
    "openai":  (2.50, 10.00),
}


class TokenTracker:
    """Thread-safe token and cost tracker across providers.

    Fires *budget_alert_callback(pct, cost, budget)* when cumulative cost
    crosses 50 %, 80 %, or 100 % of the configured budget.
    """

    def __init__(
        self,
        budget_usd: float = 50.0,
        budget_alert_callback: Optional[Callable[[float, float, float], None]] = None,
    ) -> None:
        self.budget_usd = budget_usd
        self._alert_cb = budget_alert_callback
        self._lock = threading.Lock()
        # provider -> [input_tokens, output_tokens]
        self._usage: Dict[str, List[int]] = {}
        self._alerted_thresholds: set = set()

    def record(self, provider: str, input_tokens: int, output_tokens: int) -> None:
        """Record token usage for a provider."""
        with self._lock:
            if provider not in self._usage:
                self._usage[provider] = [0, 0]
            self._usage[provider][0] += input_tokens
            self._usage[provider][1] += output_tokens
        self._check_budget()

    @property
    def total_cost_usd(self) -> float:
        with self._lock:
            return self._compute_cost()

    @property
    def budget_exceeded(self) -> bool:
        """True if cumulative cost has reached or exceeded the budget."""
        return self.budget_usd > 0 and self.total_cost_usd >= self.budget_usd

    def summary(self) -> Dict[str, Any]:
        """Return a serializable summary of usage and cost."""
        with self._lock:
            result: Dict[str, Any] = {}
            for provider, (inp, out) in self._usage.items():
                inp_rate, out_rate = _COST_TABLE.get(provider, (0.0, 0.0))
                cost = (inp / 1_000_000) * inp_rate + (out / 1_000_000) * out_rate
                result[provider] = {
                    "input_tokens": inp,
                    "output_tokens": out,
                    "cost_usd": round(cost, 4),
                }
            result["total_cost_usd"] = round(self._compute_cost(), 4)
            result["budget_usd"] = self.budget_usd
            return result

    # -- internals --

    def _compute_cost(self) -> float:
        total = 0.0
        for provider, (inp, out) in self._usage.items():
            inp_rate, out_rate = _COST_TABLE.get(provider, (0.0, 0.0))
            total += (inp / 1_000_000) * inp_rate + (out / 1_000_000) * out_rate
        return total

    def _check_budget(self) -> None:
        if self.budget_usd <= 0 or self._alert_cb is None:
            return
        # Compute cost and collect alerts under the lock
        alerts_to_fire = []
        with self._lock:
            cost = self._compute_cost()
            pct = cost / self.budget_usd * 100
            for threshold in (50, 80, 100):
                if pct >= threshold and threshold not in self._alerted_thresholds:
                    self._alerted_thresholds.add(threshold)
                    alerts_to_fire.append((threshold, cost, self.budget_usd))
        # Fire callbacks OUTSIDE the lock to prevent deadlock
        for alert in alerts_to_fire:
            try:
                self._alert_cb(*alert)
            except Exception as exc:
                logger.warning("Budget alert callback failed: %s", exc)


# ---------------------------------------------------------------------------
# Module-level singleton for TokenTracker
# ---------------------------------------------------------------------------

_token_tracker: Optional[TokenTracker] = None
_tracker_lock = threading.Lock()


def set_token_tracker(tracker: TokenTracker) -> None:
    global _token_tracker
    with _tracker_lock:
        _token_tracker = tracker


def get_token_tracker() -> Optional[TokenTracker]:
    with _tracker_lock:
        return _token_tracker
