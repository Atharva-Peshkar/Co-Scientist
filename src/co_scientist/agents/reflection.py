from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional, Tuple

from co_scientist.llm.providers import LLMProvider, ToolDef
from co_scientist.memory import ContextMemory
from co_scientist.models import Hypothesis, PaperRecord, ReviewBundle, ReviewPass

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Schema shared by every review pass
# ---------------------------------------------------------------------------

REVIEW_SCHEMA: Dict[str, Any] = {
    "verdict": "string",
    "summary": "string",
    "issues": ["string"],
    "strengths": ["string"],
    "risk_flags": ["string"],
    "confidence": 0.0,
}

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _format_constraints(constraints: Dict[str, Any]) -> str:
    if not constraints:
        return "None"
    if "text" in constraints and len(constraints) == 1:
        return str(constraints["text"])
    return "\n".join(f"- {k}: {v}" for k, v in constraints.items()) or "None"


def _format_prior_reviews(reviews: List[Tuple[str, ReviewPass]]) -> str:
    """Format all completed review passes for inclusion in the next pass's prompt."""
    if not reviews:
        return ""
    sections: List[str] = ["## Prior Review Results"]
    for idx, (label, rp) in enumerate(reviews, start=1):
        sections.append(
            f"\n### Pass {idx}: {label}\n"
            f"Verdict: {rp.verdict}\n"
            f"Summary: {rp.summary}\n"
            f"Issues: {', '.join(rp.issues) if rp.issues else 'None'}\n"
            f"Strengths: {', '.join(rp.strengths) if rp.strengths else 'None'}\n"
            f"Risk flags: {', '.join(rp.risk_flags) if rp.risk_flags else 'None'}\n"
            f"Confidence: {rp.confidence:.2f}"
        )
    return "\n".join(sections)


def _parse_review(data: Dict[str, Any]) -> ReviewPass:
    """Parse a raw dict into a ReviewPass, applying safe defaults."""
    return ReviewPass(
        verdict=str(data.get("verdict", "UNKNOWN")),
        summary=str(data.get("summary", "")),
        issues=[str(i) for i in data.get("issues", [])],
        strengths=[str(i) for i in data.get("strengths", [])],
        risk_flags=[str(i) for i in data.get("risk_flags", [])],
        confidence=max(0.0, min(1.0, float(data.get("confidence", 0.0)))),
    )


# ---------------------------------------------------------------------------
# Reflection Agent
# ---------------------------------------------------------------------------


class ReflectionAgent:
    """Run six structured review passes over a hypothesis.

    When *sequential* mode is enabled **and** tools are provided, each pass
    is a separate LLM call.  The results of earlier passes are fed into the
    prompt of later passes so the model can build on its own analysis.

    Otherwise the agent falls back to a single LLM call that returns all six
    reviews at once (the original behaviour).
    """

    def __init__(
        self,
        llm: LLMProvider,
        tools: Optional[List[ToolDef]] = None,
        memory: Optional[ContextMemory] = None,
        sequential: bool = True,
    ) -> None:
        self.llm = llm
        self.tools = tools or []
        self.memory = memory
        self.sequential = sequential

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def run(
        self,
        hypothesis: Hypothesis,
        papers: List[PaperRecord],
        constraints: Optional[Dict[str, Any]] = None,
        state: Any = None,
    ) -> ReviewBundle:
        if self.sequential and self.tools:
            bundle = self._run_sequential(hypothesis, papers, constraints, state)
        else:
            bundle = self._run_single_call(hypothesis, papers, constraints)

        # ----- shared post-processing (preserved from original) ----------
        if not hypothesis.evidence:
            bundle.full_review.risk_flags.append("no_evidence_items")
            bundle.full_review.confidence = min(bundle.full_review.confidence, 0.45)
        if hypothesis.novelty_score < 0.35:
            bundle.initial_review.risk_flags.append("low_novelty_signal")

        hypothesis.critique = (
            f"Full review: {bundle.full_review.summary}\n"
            f"Deep verification issues: {', '.join(bundle.deep_verification.issues)}\n"
            f"Safety/risk flags: {', '.join(bundle.full_review.risk_flags)}"
        )
        return bundle

    # ------------------------------------------------------------------
    # Sequential 6-pass pathway
    # ------------------------------------------------------------------

    def _run_sequential(
        self,
        hypothesis: Hypothesis,
        papers: List[PaperRecord],
        constraints: Optional[Dict[str, Any]],
        state: Any,
    ) -> ReviewBundle:
        """Execute six sequential review passes, each as a separate LLM call."""

        hypothesis_block = self._hypothesis_prompt_block(hypothesis, papers, constraints)
        memory_context = self._get_memory_context()

        completed: List[Tuple[str, ReviewPass]] = []

        # ---- Pass 1: Initial Review (NO tools) --------------------------
        logger.info("Reflection pass 1/6: Initial Review (no tools)")
        system_1 = (
            "You are a scientific reviewer performing an initial screening of a "
            "research hypothesis. Evaluate plausibility, novelty, and safety. "
            "Be concise but rigorous."
        )
        prompt_1 = (
            f"{memory_context}"
            f"{hypothesis_block}\n\n"
            "Perform a quick initial review. Check for:\n"
            "- Scientific plausibility\n"
            "- Basic novelty (is this trivially known?)\n"
            "- Safety or ethical red flags\n"
            "Return your review as structured JSON."
        )
        data_1 = self.llm.json(system_1, prompt_1, schema_hint=REVIEW_SCHEMA)
        initial_review = _parse_review(data_1)
        completed.append(("Initial Review", initial_review))
        logger.info("Pass 1 verdict: %s (confidence %.2f)", initial_review.verdict, initial_review.confidence)

        # Early exit on REJECT
        if initial_review.verdict.upper() == "REJECT":
            logger.warning("Hypothesis rejected at initial screening -- skipping remaining passes")
            empty = ReviewPass(verdict="SKIPPED", summary="Skipped due to initial rejection.", confidence=0.0)
            return ReviewBundle(
                hypothesis_id=hypothesis.id,
                initial_review=initial_review,
                full_review=empty,
                deep_verification=empty,
                observation_review=empty,
                simulation_review=empty,
                recurrent_review=empty,
            )

        # ---- Pass 2: Full Review + Negative Knowledge (WITH tools) ---------
        logger.info("Reflection pass 2/6: Full Review + Negative Knowledge (with tools)")
        system_2 = (
            "You are a thorough scientific reviewer. Your job has two parts:\n\n"
            "PART 1 — NOVELTY & CORRECTNESS: Search for papers related to this "
            "hypothesis. Check if it has been done before. Evaluate novelty, "
            "correctness, and feasibility.\n\n"
            "PART 2 — NEGATIVE KNOWLEDGE (The Graveyard): Specifically search "
            "for papers where similar approaches were TRIED AND FAILED. Look for "
            "papers with 'Limitations' sections, negative results, or 'Future Work' "
            "that describes what didn't work. If you find failed approaches related "
            "to this hypothesis, list them in the 'issues' field with prefix "
            "'[KNOWN FAILURE]'. This prevents the scientist from repeating dead-end "
            "experiments."
        )
        prompt_2 = (
            f"{memory_context}"
            f"{hypothesis_block}\n\n"
            f"{_format_prior_reviews(completed)}\n\n"
            "Perform a full review. Use your search tools to:\n"
            "1. Find related work and assess novelty\n"
            "2. Search for FAILED attempts at similar approaches (negative knowledge)\n"
            "3. Check 'Limitations' and 'Future Work' sections of relevant papers\n\n"
            "Return your review as structured JSON. Include any known failures "
            "in the 'issues' list with '[KNOWN FAILURE]' prefix."
        )
        data_2 = self.llm.json(system_2, prompt_2, schema_hint=REVIEW_SCHEMA, tools=self.tools)
        full_review = _parse_review(data_2)
        completed.append(("Full Review", full_review))
        logger.info("Pass 2 verdict: %s (confidence %.2f)", full_review.verdict, full_review.confidence)

        # Extract known failures and store on hypothesis
        for issue in full_review.issues:
            if "[KNOWN FAILURE]" in issue:
                hypothesis.known_failures.append(issue.replace("[KNOWN FAILURE]", "").strip())

        # ---- Pass 3: Deep Verification (WITH tools) ----------------------
        logger.info("Reflection pass 3/6: Deep Verification (with tools)")
        system_3 = (
            "You are a scientific reviewer specialising in deep verification. "
            "Decompose this hypothesis into constituent assumptions. Search for "
            "evidence supporting or contradicting each assumption."
        )
        prompt_3 = (
            f"{memory_context}"
            f"{hypothesis_block}\n\n"
            f"{_format_prior_reviews(completed)}\n\n"
            "Decompose the hypothesis into its core assumptions and verify each "
            "one against the literature. Use your search tools. Return your "
            "review as structured JSON."
        )
        data_3 = self.llm.json(system_3, prompt_3, schema_hint=REVIEW_SCHEMA, tools=self.tools)
        deep_verification = _parse_review(data_3)
        completed.append(("Deep Verification", deep_verification))
        logger.info("Pass 3 verdict: %s (confidence %.2f)", deep_verification.verdict, deep_verification.confidence)

        # ---- Pass 4: Observation Review (WITH tools) ---------------------
        logger.info("Reflection pass 4/6: Observation Review (with tools)")
        system_4 = (
            "You are a scientific reviewer focused on empirical observations. "
            "Search for existing experimental observations that this hypothesis "
            "should explain. Does it account for known phenomena?"
        )
        prompt_4 = (
            f"{memory_context}"
            f"{hypothesis_block}\n\n"
            f"{_format_prior_reviews(completed)}\n\n"
            "Search for existing experimental observations and known phenomena "
            "relevant to this hypothesis. Evaluate whether the hypothesis "
            "accounts for them. Return your review as structured JSON."
        )
        data_4 = self.llm.json(system_4, prompt_4, schema_hint=REVIEW_SCHEMA, tools=self.tools)
        observation_review = _parse_review(data_4)
        completed.append(("Observation Review", observation_review))
        logger.info("Pass 4 verdict: %s (confidence %.2f)", observation_review.verdict, observation_review.confidence)

        # ---- Pass 5: Simulation Review (NO tools) ------------------------
        logger.info("Reflection pass 5/6: Simulation Review (no tools)")
        system_5 = (
            "You are a scientific reviewer performing a mental simulation of "
            "the proposed experiment. Simulate the proposed experiment "
            "step-by-step. What happens at each stage? What could go wrong?"
        )
        prompt_5 = (
            f"{memory_context}"
            f"{hypothesis_block}\n\n"
            f"{_format_prior_reviews(completed)}\n\n"
            "Simulate the proposed experiment step-by-step. Identify what "
            "happens at each stage and what could go wrong. Return your review "
            "as structured JSON."
        )
        data_5 = self.llm.json(system_5, prompt_5, schema_hint=REVIEW_SCHEMA)
        simulation_review = _parse_review(data_5)
        completed.append(("Simulation Review", simulation_review))
        logger.info("Pass 5 verdict: %s (confidence %.2f)", simulation_review.verdict, simulation_review.confidence)

        # ---- Pass 6: Recurrent / Tournament Review (NO tools) ------------
        logger.info("Reflection pass 6/6: Recurrent/Tournament Review (no tools)")
        tournament_context = self._format_tournament_history(state)
        system_6 = (
            "You are a scientific reviewer delivering a final assessment. "
            "Consider all prior reviews and the tournament history. Give a "
            "balanced final verdict."
        )
        prompt_6 = (
            f"{memory_context}"
            f"{hypothesis_block}\n\n"
            f"{_format_prior_reviews(completed)}\n\n"
            f"{tournament_context}"
            "Synthesise all prior review passes and any tournament context into "
            "a final assessment. Return your review as structured JSON."
        )
        data_6 = self.llm.json(system_6, prompt_6, schema_hint=REVIEW_SCHEMA)
        recurrent_review = _parse_review(data_6)
        completed.append(("Recurrent/Tournament Review", recurrent_review))
        logger.info("Pass 6 verdict: %s (confidence %.2f)", recurrent_review.verdict, recurrent_review.confidence)

        return ReviewBundle(
            hypothesis_id=hypothesis.id,
            initial_review=initial_review,
            full_review=full_review,
            deep_verification=deep_verification,
            observation_review=observation_review,
            simulation_review=simulation_review,
            recurrent_review=recurrent_review,
        )

    # ------------------------------------------------------------------
    # Single-call fallback (original behaviour)
    # ------------------------------------------------------------------

    def _run_single_call(
        self,
        hypothesis: Hypothesis,
        papers: List[PaperRecord],
        constraints: Optional[Dict[str, Any]],
    ) -> ReviewBundle:
        """Original single-LLM-call pathway that returns all six reviews."""

        constraints_text = _format_constraints(constraints or {})
        paper_text = "\n".join(
            f"- {p.title} ({p.venue or 'n/a'}, {p.published_date or 'n/a'}): {p.abstract[:300]}"
            for p in papers[:40]
        )

        memory_context = self._get_memory_context()
        prompt = (
            f"{memory_context}"
            f"Hypothesis title: {hypothesis.title}\n"
            f"Description: {hypothesis.description}\n"
            f"Rationale: {hypothesis.rationale}\n"
            f"Proposal: {hypothesis.proposal}\n\n"
            f"Constraints:\n{constraints_text}\n\n"
            "Paper context:\n"
            f"{paper_text}\n\n"
            "Return six structured reviews. Flag any constraint violations."
        )

        all_reviews_schema = {
            key: dict(REVIEW_SCHEMA)
            for key in (
                "initial_review",
                "full_review",
                "deep_verification",
                "observation_review",
                "simulation_review",
                "recurrent_review",
            )
        }

        data = self.llm.json(
            system=(
                "You are the Reflection Agent. Run six review passes: initial, full, deep verification, "
                "observation, simulation, recurrent/tournament."
            ),
            prompt=prompt,
            schema_hint=all_reviews_schema,
        )

        def parse_pass(key: str) -> ReviewPass:
            p = data.get(key, {})
            return _parse_review(p)

        return ReviewBundle(
            hypothesis_id=hypothesis.id,
            initial_review=parse_pass("initial_review"),
            full_review=parse_pass("full_review"),
            deep_verification=parse_pass("deep_verification"),
            observation_review=parse_pass("observation_review"),
            simulation_review=parse_pass("simulation_review"),
            recurrent_review=parse_pass("recurrent_review"),
        )

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _hypothesis_prompt_block(
        self,
        hypothesis: Hypothesis,
        papers: List[PaperRecord],
        constraints: Optional[Dict[str, Any]],
    ) -> str:
        """Build the shared hypothesis + paper context block used by every pass."""
        constraints_text = _format_constraints(constraints or {})
        paper_text = "\n".join(
            f"- {p.title} ({p.venue or 'n/a'}, {p.published_date or 'n/a'}): {p.abstract[:300]}"
            for p in papers[:40]
        )
        return (
            f"Hypothesis title: {hypothesis.title}\n"
            f"Description: {hypothesis.description}\n"
            f"Rationale: {hypothesis.rationale}\n"
            f"Proposal: {hypothesis.proposal}\n\n"
            f"Constraints:\n{constraints_text}\n\n"
            f"Paper context:\n{paper_text}\n"
        )

    def _get_memory_context(self) -> str:
        """Retrieve agent context from memory, if available."""
        if self.memory is None:
            return ""
        ctx = self.memory.get_agent_context("reflection")
        if ctx:
            return ctx + "\n\n"
        return ""

    @staticmethod
    def _format_tournament_history(state: Any) -> str:
        """Extract tournament match history from the pipeline state, if present."""
        if state is None:
            return ""
        # state may be a ResearchState or a plain dict
        matches = None
        if hasattr(state, "matches"):
            matches = state.matches
        elif isinstance(state, dict):
            matches = state.get("matches")
        if not matches:
            return ""
        lines = ["## Tournament Match History"]
        for m in matches:
            if hasattr(m, "hypothesis_a"):
                lines.append(
                    f"- {m.hypothesis_a} vs {m.hypothesis_b}: "
                    f"winner={m.winner}, rationale={m.rationale}"
                )
            elif isinstance(m, dict):
                lines.append(
                    f"- {m.get('hypothesis_a', '?')} vs {m.get('hypothesis_b', '?')}: "
                    f"winner={m.get('winner', '?')}, rationale={m.get('rationale', '')}"
                )
        return "\n".join(lines) + "\n\n"
