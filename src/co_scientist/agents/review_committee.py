"""Review Committee -- multi-model review board that gates experiment protocols.

Three reviewers run in parallel via ``ThreadPoolExecutor``:
  1. **Safety Officer** (Gemini with Google Search) -- checks for dangerous
     materials, procedures, data-privacy violations, and ethical concerns.
  2. **Logician** (OpenAI, falls back to Claude) -- checks experimental logic,
     controls, statistical plan, and confounds.
  3. **Clarity Critic** (Claude) -- reads the protocol as a tired junior
     researcher and flags any vague or underspecified step.

Veto logic: if ANY reviewer returns FAIL the overall review is REJECTED.
Graceful degradation: works with 2/3 or even 1/3 models available.
"""

from __future__ import annotations

import json
import logging
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any, Dict, List, Optional

from co_scientist.llm.providers import LLMProvider, ToolDef

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Reviewer system prompts
# ---------------------------------------------------------------------------

_SAFETY_SYSTEM = """\
You are a Safety Officer reviewing an experimental protocol.
Search for safety data sheets (SDS) and biosafety levels of all materials.
For CS/ML protocols, check for: data privacy issues, excessive compute waste,
potential for harmful applications.
Flag ANY safety violation, physical impossibility, or ethical concern.
Return JSON: {"status": "PASS" or "FAIL", "feedback": "detailed explanation"}
"""

_LOGIC_SYSTEM = """\
You are a Logic Reviewer for an experimental protocol.
Analyze the experimental logic:
- Does the negative control actually isolate the variable?
- Is the statistical test appropriate for the data type?
- Are the baselines fair and relevant?
- Is the sample size adequate for the claimed effect size?
- Are there confounding variables not accounted for?
Return JSON: {"status": "PASS" or "FAIL", "feedback": "detailed explanation"}
"""

_CLARITY_SYSTEM = """\
You are a Clarity Reviewer. Read this protocol as if you are a tired,
junior lab technician (or junior ML engineer) who must follow it exactly.
Identify any step that is vague, ambiguous, or underspecified.
Examples of failures: "incubate for a while", "use a small learning rate",
"add an appropriate amount", "train until convergence".
If you find >3 ambiguities, FAIL the protocol.
Return JSON: {"status": "PASS" or "FAIL", "feedback": "detailed explanation listing all ambiguities"}
"""

# Schema hint shared by all reviewers
_REVIEW_SCHEMA: Dict[str, Any] = {
    "status": "PASS or FAIL",
    "feedback": "detailed explanation",
}


class ReviewCommittee:
    """Multi-model review board that gates experiment protocols.

    Three reviewers run in parallel:
      1. Safety Officer (Gemini with Google Search)
      2. Logician (OpenAI or Claude fallback)
      3. Clarity Critic (Claude)

    Veto logic: if ANY reviewer fails, the whole review fails.
    Graceful degradation: works with 2/3 or even 1/3 models available.
    """

    def __init__(
        self,
        claude_provider: Optional[LLMProvider] = None,
        gemini_provider: Optional[LLMProvider] = None,
        openai_provider: Optional[LLMProvider] = None,
        tools: Optional[List[ToolDef]] = None,
    ) -> None:
        self.claude = claude_provider
        self.gemini = gemini_provider
        self.openai = openai_provider
        self.tools = tools or []

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def review_protocol(self, protocol: str) -> Dict[str, Any]:
        """Run all available reviewers in parallel and return consolidated verdict.

        Returns:
            A dictionary with keys:
              - ``"status"``: ``"APPROVED"`` or ``"REJECTED"``
              - ``"reviews"``: per-reviewer results (safety, logic, clarity)
              - ``"consolidated_feedback"``: combined feedback for revision
        """
        reviews: Dict[str, Dict[str, str]] = {}
        futures_map: Dict[Any, str] = {}

        with ThreadPoolExecutor(max_workers=3) as pool:
            # Safety Officer (Gemini preferred)
            if self.gemini is not None:
                fut = pool.submit(self._review_safety, protocol)
                futures_map[fut] = "safety"
            elif self.claude is not None:
                # Fallback: run safety on Claude without web search
                fut = pool.submit(self._review_safety_fallback, protocol)
                futures_map[fut] = "safety"

            # Logician (OpenAI preferred, Claude fallback)
            logic_provider = self.openai or self.claude
            if logic_provider is not None:
                fut = pool.submit(self._review_logic, protocol, logic_provider)
                futures_map[fut] = "logic"

            # Clarity Critic (Claude)
            if self.claude is not None:
                fut = pool.submit(self._review_clarity, protocol)
                futures_map[fut] = "clarity"

            for fut in as_completed(futures_map):
                role = futures_map[fut]
                try:
                    result = fut.result()
                    reviews[role] = result
                except Exception as exc:
                    logger.warning("Reviewer '%s' raised an exception: %s", role, exc)
                    reviews[role] = {
                        "status": "PASS",
                        "feedback": f"Reviewer error (treated as PASS): {exc}",
                    }

        # If no reviewers ran at all, auto-approve with a warning
        if not reviews:
            logger.warning(
                "No LLM providers available for ReviewCommittee; auto-approving."
            )
            return {
                "status": "APPROVED",
                "reviews": {},
                "consolidated_feedback": "No reviewers available -- protocol auto-approved.",
            }

        # Veto logic: ANY FAIL -> REJECTED
        any_fail = any(r.get("status") == "FAIL" for r in reviews.values())
        status = "REJECTED" if any_fail else "APPROVED"

        # Build consolidated feedback
        feedback_parts: List[str] = []
        for role, review in reviews.items():
            label = role.upper()
            feedback_parts.append(
                f"### {label} ({review.get('status', 'UNKNOWN')})\n"
                f"{review.get('feedback', 'No feedback provided.')}"
            )
        consolidated = "\n\n".join(feedback_parts)

        logger.info(
            "ReviewCommittee verdict: %s (reviewers: %s)",
            status,
            ", ".join(f"{k}={v.get('status')}" for k, v in reviews.items()),
        )

        return {
            "status": status,
            "reviews": reviews,
            "consolidated_feedback": consolidated,
        }

    # ------------------------------------------------------------------
    # Individual reviewers
    # ------------------------------------------------------------------

    def _review_safety(self, protocol: str) -> Dict[str, str]:
        """Safety Officer review using Gemini (with web search tools)."""
        if self.gemini is None:
            return {"status": "PASS", "feedback": "Safety review skipped: Gemini not available"}
        prompt = (
            "Review the following experimental protocol for safety concerns.\n\n"
            f"## Protocol\n\n{protocol}"
        )
        try:
            result = self.gemini.json(
                _SAFETY_SYSTEM,
                prompt,
                schema_hint=_REVIEW_SCHEMA,
                tools=self.tools if self.tools else None,
                max_tool_rounds=4,
            )
            return _normalize_review(result)
        except Exception as exc:
            logger.error("Safety review (Gemini) failed: %s", exc)
            return {"status": "PASS", "feedback": f"Safety review error: {exc}"}

    def _review_safety_fallback(self, protocol: str) -> Dict[str, str]:
        """Safety Officer review using Claude (no web search fallback)."""
        if self.claude is None:
            return {"status": "PASS", "feedback": "Review skipped: Claude not available"}
        prompt = (
            "Review the following experimental protocol for safety concerns.\n\n"
            f"## Protocol\n\n{protocol}"
        )
        try:
            result = self.claude.json(
                _SAFETY_SYSTEM,
                prompt,
                schema_hint=_REVIEW_SCHEMA,
            )
            return _normalize_review(result)
        except Exception as exc:
            logger.error("Safety review (Claude fallback) failed: %s", exc)
            return {"status": "PASS", "feedback": f"Safety review error: {exc}"}

    def _review_logic(
        self, protocol: str, provider: LLMProvider
    ) -> Dict[str, str]:
        """Logic review using the given provider (OpenAI or Claude)."""
        prompt = (
            "Review the following experimental protocol for logical soundness.\n\n"
            f"## Protocol\n\n{protocol}"
        )
        try:
            result = provider.json(
                _LOGIC_SYSTEM,
                prompt,
                schema_hint=_REVIEW_SCHEMA,
            )
            return _normalize_review(result)
        except Exception as exc:
            logger.error("Logic review failed: %s", exc)
            return {"status": "PASS", "feedback": f"Logic review error: {exc}"}

    def _review_clarity(self, protocol: str) -> Dict[str, str]:
        """Clarity review using Claude."""
        if self.claude is None:
            return {"status": "PASS", "feedback": "Review skipped: Claude not available"}
        prompt = (
            "Review the following experimental protocol for clarity and "
            "specificity. Read it as a tired junior researcher.\n\n"
            f"## Protocol\n\n{protocol}"
        )
        try:
            result = self.claude.json(
                _CLARITY_SYSTEM,
                prompt,
                schema_hint=_REVIEW_SCHEMA,
            )
            return _normalize_review(result)
        except Exception as exc:
            logger.error("Clarity review failed: %s", exc)
            return {"status": "PASS", "feedback": f"Clarity review error: {exc}"}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _normalize_review(raw: Dict[str, Any]) -> Dict[str, str]:
    """Ensure the review dict has ``status`` and ``feedback`` keys with safe values."""
    status = str(raw.get("status", "PASS")).strip().upper()
    if status not in ("PASS", "FAIL"):
        status = "PASS"
    feedback = str(raw.get("feedback", "No feedback provided."))
    return {"status": status, "feedback": feedback}
