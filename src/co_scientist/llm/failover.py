"""LLM provider failover: auto-switch on repeated failures."""

import logging
from typing import Optional

from co_scientist.llm.providers import LLMProvider

logger = logging.getLogger(__name__)


class FailoverProvider(LLMProvider):
    """Wraps a primary + fallback provider. Switches on consecutive failures."""

    def __init__(
        self,
        primary: LLMProvider,
        fallback: Optional[LLMProvider] = None,
        max_failures: int = 3,
    ) -> None:
        self._primary = primary
        self._fallback = fallback
        self._max_failures = max_failures
        self._consecutive_failures = 0
        self._using_fallback = False

    @property
    def _active(self) -> LLMProvider:
        if self._using_fallback and self._fallback:
            return self._fallback
        return self._primary

    def _handle_success(self) -> None:
        self._consecutive_failures = 0

    def _handle_failure(self, exc: Exception) -> None:
        self._consecutive_failures += 1
        if (
            self._consecutive_failures >= self._max_failures
            and self._fallback
            and not self._using_fallback
        ):
            logger.warning(
                "Primary LLM failed %d times, switching to fallback",
                self._consecutive_failures,
            )
            self._using_fallback = True
            self._consecutive_failures = 0

    def text(self, system, prompt, **kwargs):
        try:
            result = self._active.text(system, prompt, **kwargs)
            self._handle_success()
            return result
        except Exception as exc:
            self._handle_failure(exc)
            if self._fallback and not self._using_fallback:
                return self._fallback.text(system, prompt, **kwargs)
            raise

    def json(self, system, prompt, **kwargs):
        try:
            result = self._active.json(system, prompt, **kwargs)
            self._handle_success()
            return result
        except Exception as exc:
            self._handle_failure(exc)
            if self._fallback and not self._using_fallback:
                return self._fallback.json(system, prompt, **kwargs)
            raise

    def judge_pair(self, hypothesis_a, hypothesis_b, debate_depth):
        try:
            result = self._active.judge_pair(hypothesis_a, hypothesis_b, debate_depth)
            self._handle_success()
            return result
        except Exception as exc:
            self._handle_failure(exc)
            if self._fallback and not self._using_fallback:
                return self._fallback.judge_pair(
                    hypothesis_a, hypothesis_b, debate_depth
                )
            raise
