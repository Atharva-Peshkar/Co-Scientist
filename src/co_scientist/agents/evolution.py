"""Evolution Agent — creates improved child hypotheses via six strategies.

From the paper (Section 3.3.5): the Evolution agent selects the top-performing
hypotheses (top 20 % by Elo), pairs each with a partner, and applies one of six
evolution strategies to produce a child hypothesis that fixes known flaws while
preserving novelty.

Strategies that benefit from literature grounding (grounding_enhancement,
out_of_box) pass ``tools`` to the LLM so it can autonomously search for
papers during generation.
"""

from __future__ import annotations

import logging
from math import ceil
from typing import Any, Dict, List, Optional

from co_scientist.llm.providers import LLMProvider, ToolDef
from co_scientist.memory import ContextMemory
from co_scientist.models import Hypothesis, ReviewBundle

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _format_constraints(constraints: Dict[str, Any]) -> str:
    if not constraints:
        return "None"
    if "text" in constraints and len(constraints) == 1:
        return str(constraints["text"])
    return "\n".join(f"- {k}: {v}" for k, v in constraints.items()) or "None"


def _format_hypothesis(h: Hypothesis) -> str:
    """Render a hypothesis into a compact text block for prompts."""
    return (
        f"Title: {h.title}\n"
        f"Description: {h.description}\n"
        f"Proposal: {h.proposal}\n"
        f"Rationale: {h.rationale}\n"
        f"Scores: novelty={h.novelty_score:.2f}, "
        f"testability={h.testability_score:.2f}, "
        f"feasibility={h.feasibility_score:.2f}\n"
        f"TrueSkill: mu={h.trueskill_mu:.1f}, sigma={h.trueskill_sigma:.1f}\n"
        f"Elo: {h.elo_score:.1f}"
    )


# ---------------------------------------------------------------------------
# Schema shared by all strategy prompts
# ---------------------------------------------------------------------------

_CHILD_SCHEMA: Dict[str, Any] = {
    "title": "string",
    "description": "string",
    "rationale": "string",
    "proposal": "string",
    "citations": ["string"],
    "novelty_score": 0.0,
    "testability_score": 0.0,
    "feasibility_score": 0.0,
}


# ---------------------------------------------------------------------------
# Evolution Agent
# ---------------------------------------------------------------------------

class EvolutionAgent:
    """Evolve top hypotheses into improved children via six strategies."""

    # The six named strategies in order.  The agent cycles through them.
    STRATEGIES = [
        "grounding_enhancement",
        "feasibility_improvement",
        "inspiration",
        "combination",
        "simplification",
        "out_of_box",
    ]

    # Strategies that benefit from tool-augmented search.
    _TOOL_STRATEGIES = {"grounding_enhancement", "out_of_box", "feasibility_improvement"}

    def __init__(
        self,
        llm: LLMProvider,
        tools: Optional[List[ToolDef]] = None,
        memory: Optional[ContextMemory] = None,
    ) -> None:
        self.llm = llm
        self.tools = tools or []
        self.memory = memory

    # ------------------------------------------------------------------
    # Public entry-point
    # ------------------------------------------------------------------

    def run(
        self,
        hypotheses: List[Hypothesis],
        reviews: List[ReviewBundle],
        max_children: int = 4,
        iteration: int = 0,
        constraints: Optional[Dict[str, Any]] = None,
    ) -> List[Hypothesis]:
        """Select top 20 % hypotheses and evolve children.

        Args:
            hypotheses: Full hypothesis pool (ranked by Elo internally).
            reviews: Available review bundles for critique extraction.
            max_children: Maximum number of children to produce.
            iteration: Current pipeline iteration number.
            constraints: Optional research constraints dict.

        Returns:
            List of newly created child :class:`Hypothesis` objects.
        """
        if not hypotheses:
            return []

        # --- Select top 20 % by TrueSkill conservative score (at least 1) --
        from co_scientist.agents.ranking import conservative_score
        top_n = max(1, ceil(len(hypotheses) * 0.2))
        top = sorted(
            hypotheses,
            key=lambda h: conservative_score(h.trueskill_mu, h.trueskill_sigma),
            reverse=True,
        )[:top_n]
        logger.info(
            "Evolution: selected top %d / %d hypotheses (best TrueSkill mu=%.1f)",
            len(top), len(hypotheses), top[0].trueskill_mu,
        )

        review_map: Dict[str, ReviewBundle] = {r.hypothesis_id: r for r in reviews}

        children: List[Hypothesis] = []
        for idx, parent in enumerate(top[:max_children]):
            # Build critique text from reviews
            critique = self._extract_critique(parent, review_map)

            # Pick a partner (the next top hypothesis, wrapping around)
            partner = top[(idx + 1) % len(top)] if len(top) > 1 else parent

            # Select strategy based on the parent's weaknesses from its review
            review_for_parent = review_map.get(parent.id)
            strategy_name = self._select_strategy(parent, review_for_parent)

            logger.info(
                "Evolving child %d/%d: strategy=%s, parent=%s",
                idx + 1, max_children, strategy_name, parent.title[:60],
            )

            strategy_fn = getattr(self, f"_{strategy_name}")
            data = strategy_fn(parent, partner, critique, constraints)

            child = Hypothesis(
                title=str(data.get("title", f"{parent.title} (child)")),
                description=str(data.get("description", "")),
                rationale=str(data.get("rationale", "")),
                proposal=str(data.get("proposal", "")),
                citations=[str(c) for c in data.get("citations", [])],
                parent_id=parent.id,
                created_iteration=iteration,
                generation_mode=strategy_name,
                novelty_score=float(data.get("novelty_score", parent.novelty_score)),
                testability_score=float(data.get("testability_score", parent.testability_score)),
                feasibility_score=float(data.get("feasibility_score", parent.feasibility_score)),
            )
            children.append(child)
            logger.debug("Created child: %s (strategy=%s)", child.title[:60], strategy_name)

        return children

    # ------------------------------------------------------------------
    # Six evolution strategies (Section 3.3.5)
    # ------------------------------------------------------------------

    def _grounding_enhancement(
        self,
        parent: Hypothesis,
        partner: Hypothesis,
        critique: str,
        constraints: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Strategy 1 -- WITH tools.

        The LLM searches for papers that support or extend the parent
        hypothesis, reads them, and writes an improved child with stronger
        grounding in existing literature.
        """
        system = (
            "You are a **Scientific Evidence Specialist** (Grounding Enhancement strategy).\n"
            "A hypothesis has been flagged for WEAK EVIDENCE. Your task: strengthen its grounding.\n\n"
            "PROCESS:\n"
            "1. Identify the specific claims that lack evidence (from the critique)\n"
            "2. Use your search tools to find papers that SUPPORT or EXTEND these claims\n"
            "3. Read the most relevant papers to extract specific findings\n"
            "4. Rewrite the hypothesis incorporating the new evidence\n\n"
            "RULES:\n"
            "- Do NOT change the core idea — only improve its evidence base\n"
            "- Replace speculative claims with cited findings\n"
            "- If the evidence CONTRADICTS the original claim, PIVOT the mechanism to align with facts\n"
            "- The child must be a DISTINCT hypothesis from the parent (not a copy)\n"
            "- Explain WHAT you changed and WHY in the rationale"
        )
        prompt = self._build_prompt(
            strategy_description=(
                "GROUNDING ENHANCEMENT: Search for papers that provide evidence "
                "for the parent hypothesis's claims. Use what you find to "
                "strengthen the rationale, add missing citations, and resolve "
                "any weak-evidence issues from the critique."
            ),
            parent=parent,
            partner=partner,
            critique=critique,
            constraints=constraints,
        )
        return self._llm_call(system, prompt, use_tools=True)

    def _feasibility_improvement(
        self,
        parent: Hypothesis,
        partner: Hypothesis,
        critique: str,
        constraints: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Strategy 2 -- WITH tools optionally.

        The LLM fixes practical / feasibility issues identified in the
        critique, optionally searching for methodology papers.
        """
        system = (
            "You are a **Practical Research Engineer** (Feasibility Improvement strategy).\n"
            "A hypothesis has been flagged for IMPRACTICAL experimental design. Your task: make it executable.\n\n"
            "PROCESS:\n"
            "1. Identify specific feasibility issues from the critique\n"
            "2. Search for alternative methods, cheaper reagents, publicly available datasets, or simpler protocols\n"
            "3. Rewrite the proposal to be achievable with standard resources\n\n"
            "COMMON FIXES:\n"
            "- Replace rare/expensive materials with accessible alternatives\n"
            "- Simplify multi-step protocols into fewer, more robust steps\n"
            "- Scale down ambitious experiments into achievable pilot studies\n"
            "- Replace custom hardware requirements with commodity alternatives\n"
            "- Suggest proxy metrics when gold-standard measurements are impractical\n\n"
            "The child must be DISTINCT from the parent. Explain WHAT you changed and WHY."
        )
        prompt = self._build_prompt(
            strategy_description=(
                "FEASIBILITY IMPROVEMENT: Fix practical issues from the critique. "
                "Simplify the experimental design where needed, propose alternative "
                "methodologies if the current one is impractical, and ensure the "
                "proposal can be realistically executed."
            ),
            parent=parent,
            partner=partner,
            critique=critique,
            constraints=constraints,
        )
        return self._llm_call(system, prompt, use_tools=True)

    def _inspiration(
        self,
        parent: Hypothesis,
        partner: Hypothesis,
        critique: str,
        constraints: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Strategy 3 -- No tools.

        The LLM creates a new hypothesis *inspired by* the parent and partner
        rather than incrementally fixing one.
        """
        system = (
            "You are a **Visionary Scientist** (Inspiration strategy).\n"
            "Your task: create a GENUINELY NEW hypothesis inspired by (but distinct from) the parent.\n"
            "Do NOT patch the parent — REIMAGINE it.\n\n"
            "LATERAL THINKING OPERATORS:\n"
            "- TRANSFER: Can this mechanism be applied to a completely different domain?\n"
            "- INVERT: What if the opposite mechanism is true?\n"
            "- SCALE: What if this happens at a different scale (molecular→cellular, local→global)?\n"
            "- COMBINE: What if two unrelated mechanisms interact?\n"
            "- ABSTRACT: What is the GENERAL PRINCIPLE and where else does it apply?\n\n"
            "The child should make a reader say 'I never thought about it that way.'\n"
            "Explain your creative reasoning in the rationale."
        )
        prompt = self._build_prompt(
            strategy_description=(
                "INSPIRATION: Use the parent and partner hypotheses as creative "
                "springboards. Identify the most promising kernel of each and "
                "build a new hypothesis that explores an unexpected angle or "
                "application of those ideas."
            ),
            parent=parent,
            partner=partner,
            critique=critique,
            constraints=constraints,
        )
        return self._llm_call(system, prompt, use_tools=False)

    def _combination(
        self,
        parent: Hypothesis,
        partner: Hypothesis,
        critique: str,
        constraints: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Strategy 4 -- No tools.

        The LLM combines the best aspects of the parent and partner
        hypotheses into a single, stronger child.
        """
        system = (
            "You are a **Research Synthesist** (Combination strategy).\n"
            "Your task: merge the BEST aspects of two hypotheses into one STRONGER child.\n\n"
            "PROCESS:\n"
            "1. Identify the unique STRENGTH of each parent (what does each one do better?)\n"
            "2. Identify the unique WEAKNESS of each parent (what does each one miss?)\n"
            "3. Design a child that inherits both strengths and compensates for both weaknesses\n"
            "4. Ensure the combination is COHERENT — not just two ideas stapled together\n\n"
            "The child must be MORE than the sum of its parts. It should address a limitation\n"
            "that neither parent addresses alone. Explain the synthesis logic in the rationale."
        )
        prompt = self._build_prompt(
            strategy_description=(
                "COMBINATION: Identify the strongest elements of the parent and "
                "the partner hypothesis. Merge them into a coherent, unified "
                "child that inherits strengths and discards weaknesses from each."
            ),
            parent=parent,
            partner=partner,
            critique=critique,
            constraints=constraints,
        )
        return self._llm_call(system, prompt, use_tools=False)

    def _simplification(
        self,
        parent: Hypothesis,
        partner: Hypothesis,
        critique: str,
        constraints: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Strategy 5 -- No tools.

        The LLM simplifies the parent hypothesis so it is easier to test,
        reducing complexity while preserving the core insight.
        """
        system = (
            "You are a **Occam's Razor Specialist** (Simplification strategy).\n"
            "A hypothesis is overly complex. Your task: distill it to its CORE INSIGHT.\n\n"
            "PROCESS:\n"
            "1. Identify the SINGLE most important claim in the hypothesis\n"
            "2. Strip away all auxiliary assumptions that are not strictly necessary\n"
            "3. Design the MINIMUM VIABLE EXPERIMENT that tests this core claim\n"
            "4. The simplified version should be testable in ONE experiment, not a series\n\n"
            "A good simplification preserves the NOVELTY while reducing the RISK.\n"
            "The child should be something a single PhD student could test in 3-6 months.\n"
            "Explain what you removed and why it wasn't essential."
        )
        prompt = self._build_prompt(
            strategy_description=(
                "SIMPLIFICATION: Strip the parent hypothesis down to its core "
                "insight. Remove extraneous components, simplify the experimental "
                "design, and propose the simplest possible test that would "
                "provide meaningful evidence for or against the central claim."
            ),
            parent=parent,
            partner=partner,
            critique=critique,
            constraints=constraints,
        )
        return self._llm_call(system, prompt, use_tools=False)

    def _out_of_box(
        self,
        parent: Hypothesis,
        partner: Hypothesis,
        critique: str,
        constraints: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Strategy 6 -- WITH tools.

        The LLM searches *divergent* fields for cross-pollination ideas
        and generates an out-of-the-box hypothesis.
        """
        system = (
            "You are a **Cross-Disciplinary Innovation Scout** (Out-of-the-box strategy).\n"
            "Your task: find inspiration from COMPLETELY DIFFERENT scientific fields.\n\n"
            "PROCESS:\n"
            "1. Identify the ABSTRACT PROBLEM the parent hypothesis addresses\n"
            "   (e.g., 'protein folding' → 'predicting 3D structure from 1D sequence')\n"
            "2. Search for analogous problems in UNRELATED fields\n"
            "   (e.g., 'RNA secondary structure prediction', 'origami engineering', 'knot theory')\n"
            "3. Find a METHOD or INSIGHT from the distant field that could transfer\n"
            "4. Create a hypothesis that bridges both fields\n\n"
            "This is where Nobel Prize-level insights come from: cross-pollination between fields\n"
            "that don't normally talk to each other.\n"
            "Use your search tools to explore the distant field. Explain the analogy clearly."
        )
        prompt = self._build_prompt(
            strategy_description=(
                "OUT-OF-THE-BOX: Search for ideas in divergent scientific fields "
                "that could provide unexpected solutions or analogies for the "
                "problem addressed by the parent hypothesis. Generate a creative, "
                "cross-disciplinary child hypothesis."
            ),
            parent=parent,
            partner=partner,
            critique=critique,
            constraints=constraints,
        )
        return self._llm_call(system, prompt, use_tools=True)

    # ------------------------------------------------------------------
    # Smart strategy selection
    # ------------------------------------------------------------------

    def _select_strategy(self, parent: Hypothesis, review: Optional[ReviewBundle]) -> str:
        """Select the best evolution strategy based on the parent's weaknesses."""
        if review is None:
            return self.STRATEGIES[0]  # default to grounding_enhancement

        # Analyze review to identify primary weakness
        issues = review.full_review.issues + review.deep_verification.issues
        risk_flags = review.full_review.risk_flags
        issues_text = " ".join(issues).lower()
        flags_text = " ".join(risk_flags).lower()

        # Match strategy to weakness
        if any(kw in issues_text or kw in flags_text for kw in ["evidence", "grounding", "citation", "unsupported", "no_evidence"]):
            return "grounding_enhancement"
        if any(kw in issues_text or kw in flags_text for kw in ["feasib", "practical", "cost", "resource", "impractical"]):
            return "feasibility_improvement"
        if any(kw in issues_text or kw in flags_text for kw in ["novelty", "incremental", "known", "already", "low_novelty"]):
            return "out_of_box"
        if any(kw in issues_text or kw in flags_text for kw in ["complex", "convolut", "overcomplicated", "unclear"]):
            return "simplification"
        if any(kw in issues_text or kw in flags_text for kw in ["narrow", "limited", "scope"]):
            return "combination"

        # No specific weakness matched -- use inspiration for creative exploration
        return "inspiration"

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _build_prompt(
        self,
        strategy_description: str,
        parent: Hypothesis,
        partner: Hypothesis,
        critique: str,
        constraints: Optional[Dict[str, Any]] = None,
    ) -> str:
        """Assemble the full prompt for a strategy call."""
        constraints_text = _format_constraints(constraints or {})

        # Prepend shared context from memory when available
        memory_context = ""
        if self.memory:
            ctx = self.memory.get_agent_context("evolution")
            if ctx:
                memory_context = f"{ctx}\n\n"

        return (
            f"{memory_context}"
            f"Evolution strategy: {strategy_description}\n\n"
            f"Constraints:\n{constraints_text}\n\n"
            f"Parent hypothesis:\n{_format_hypothesis(parent)}\n\n"
            f"Secondary inspiration hypothesis:\n{_format_hypothesis(partner)}\n\n"
            f"Critique of parent:\n{critique or 'No critique available.'}\n\n"
            "Return JSON with keys: title, description, rationale, proposal, "
            "citations, novelty_score, testability_score, feasibility_score. "
            "Respect all constraints."
        )

    def _llm_call(
        self,
        system: str,
        prompt: str,
        use_tools: bool = False,
    ) -> Dict[str, Any]:
        """Execute an LLM JSON call, optionally with tools."""
        tools = self.tools if (use_tools and self.tools) else None
        return self.llm.json(
            system=system,
            prompt=prompt,
            schema_hint=_CHILD_SCHEMA,
            tools=tools,
        )

    @staticmethod
    def _extract_critique(parent: Hypothesis, review_map: Dict[str, ReviewBundle]) -> str:
        """Build a critique string from the parent's review bundle."""
        if parent.id not in review_map:
            # Fall back to the hypothesis's own critique field
            return parent.critique or ""
        rb = review_map[parent.id]
        parts = [f"Full review: {rb.full_review.summary}"]
        if rb.deep_verification.issues:
            parts.append(f"Deep verification issues: {', '.join(rb.deep_verification.issues)}")
        if rb.full_review.risk_flags:
            parts.append(f"Risk flags: {', '.join(rb.full_review.risk_flags)}")
        if rb.full_review.strengths:
            parts.append(f"Strengths: {', '.join(rb.full_review.strengths)}")
        return "\n".join(parts)
