"""Meta-Review Agent — synthesises reviews and provides cross-agent feedback.

From the paper (Section 3.3.6): the Meta-Review agent reads all reviews and
tournament results, identifies recurring issues, writes guidance that is
appended to *all* agents' prompts in the next iteration, maps the knowledge
boundary via a research overview, and identifies domain experts.

Tasks 1-2 (critique synthesis, prompt feedback) run without tools.
Task 3 (research overview) uses tools to search for survey papers.
Task 4 (research contacts) runs without tools.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional

from co_scientist.llm.providers import LLMProvider, ToolDef
from co_scientist.memory import ContextMemory
from co_scientist.models import Hypothesis, MetaReview, ReviewBundle, TournamentMatch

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


# ---------------------------------------------------------------------------
# Meta-Review Agent
# ---------------------------------------------------------------------------

class MetaReviewAgent:
    """Synthesise reviews, generate cross-agent feedback, and map research landscape."""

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
        matches: List[TournamentMatch],
        constraints: Optional[Dict[str, Any]] = None,
    ) -> MetaReview:
        """Execute the four meta-review tasks and return a :class:`MetaReview`.

        Tasks:
            1. **Critique synthesis** -- identify recurring issues across reviews.
            2. **Prompt feedback** -- write guidance appended to all agents' prompts.
            3. **Research overview** (WITH tools) -- search for surveys, map boundaries.
            4. **Research contacts** -- identify domain experts from literature.

        Args:
            hypotheses: Full hypothesis pool.
            reviews: All collected review bundles.
            matches: Tournament match history.
            constraints: Optional research constraints dict.

        Returns:
            A populated :class:`MetaReview` instance.
        """
        # --- Build shared context fragments for the prompts ---------------
        from co_scientist.agents.ranking import conservative_score
        hyp_text = "\n".join(
            f"- {h.title} (μ={h.trueskill_mu:.1f}, σ={h.trueskill_sigma:.2f}, "
            f"cs={conservative_score(h.trueskill_mu, h.trueskill_sigma):.1f}, "
            f"novelty={h.novelty_distance:.2f}, mode={h.generation_mode})"
            for h in sorted(
                hypotheses,
                key=lambda x: conservative_score(x.trueskill_mu, x.trueskill_sigma),
                reverse=True,
            )[:10]
        )
        review_text = "\n".join(
            f"- [{r.hypothesis_id[:8]}] {r.full_review.verdict}: {r.full_review.summary}"
            for r in reviews[-20:]
        )
        match_text = "\n".join(
            f"- {m.hypothesis_a[:8]} vs {m.hypothesis_b[:8]}, "
            f"winner={m.winner[:8]}, depth={m.debate_depth}"
            for m in matches[-30:]
        )
        constraints_text = _format_constraints(constraints or {})

        # Prepend shared memory context when available
        memory_context = ""
        if self.memory:
            ctx = self.memory.get_agent_context("meta_review")
            if ctx:
                memory_context = f"{ctx}\n\n"

        # --- Task 1: Critique synthesis (no tools) ------------------------
        logger.info("Meta-review: Task 1 -- critique synthesis")
        synthesis = self._critique_synthesis(
            memory_context, hyp_text, review_text, match_text, constraints_text,
        )

        # --- Task 2: Prompt feedback (no tools) ---------------------------
        logger.info("Meta-review: Task 2 -- prompt feedback")
        feedback = self._prompt_feedback(
            memory_context, hyp_text, review_text, match_text, constraints_text,
            synthesis,
        )

        # --- Task 3: Research overview (WITH tools) -----------------------
        logger.info("Meta-review: Task 3 -- research overview (with tools)")
        overview = self._research_overview(
            memory_context, hyp_text, constraints_text,
        )

        # --- Task 4: Research contacts (no tools) -------------------------
        logger.info("Meta-review: Task 4 -- research contacts")
        contacts = self._research_contacts(
            memory_context, hyp_text, review_text, constraints_text,
        )

        # --- Assemble result ----------------------------------------------
        result = MetaReview(
            summary=str(synthesis.get("summary", "")),
            recurring_issues=[str(i) for i in synthesis.get("recurring_issues", [])],
            prompt_feedback=str(feedback.get("prompt_feedback", "")),
            research_overview=str(overview.get("research_overview", "")),
            research_contacts=[str(c) for c in contacts.get("research_contacts", [])],
        )

        # --- Write feedback + overview to Context Memory ------------------
        if self.memory:
            self.memory.write("meta_review_feedback", result.prompt_feedback)
            self.memory.write("research_overview", result.research_overview)
            logger.info("Meta-review: wrote feedback + overview to context memory")

        return result

    # ------------------------------------------------------------------
    # Task 1: Critique synthesis
    # ------------------------------------------------------------------

    def _critique_synthesis(
        self,
        memory_context: str,
        hyp_text: str,
        review_text: str,
        match_text: str,
        constraints_text: str,
    ) -> Dict[str, Any]:
        """Read all reviews + tournament results, identify recurring issues."""
        system = (
            "You are the **Meta-Review Agent** performing CRITIQUE SYNTHESIS.\n"
            "You have access to all reviews and tournament results across this research campaign.\n\n"
            "TASK: Identify patterns that individual reviews might miss.\n\n"
            "ANALYSIS CATEGORIES:\n"
            "1. RECURRING WEAKNESSES: Which flaws appear across multiple hypotheses?\n"
            "   (e.g., 'Most hypotheses ignore computational cost' or 'Evidence is predominantly from 2020-era papers')\n"
            "2. SYSTEMATIC BLIND SPOTS: What are the reviewers consistently NOT checking?\n"
            "3. QUALITY TRENDS: Are hypotheses improving across iterations? Are scores converging?\n"
            "4. GAP COVERAGE: Which research gaps from the original mining are STILL unaddressed?\n"
            "5. METHODOLOGY PATTERNS: Which generation modes (debate, exploration, assumptions) produce better hypotheses?\n\n"
            "Be specific. Cite hypothesis titles and match results as evidence for your claims."
        )
        prompt = (
            f"{memory_context}"
            f"Constraints:\n{constraints_text}\n\n"
            f"Top hypotheses:\n{hyp_text}\n\n"
            f"Recent reviews:\n{review_text}\n\n"
            f"Recent tournament matches:\n{match_text}\n\n"
            "Synthesize the reviews. Return JSON with:\n"
            "- summary: overall assessment of the hypothesis pool quality\n"
            "- recurring_issues: list of issues that appear across multiple hypotheses"
        )
        return self.llm.json(
            system=system,
            prompt=prompt,
            schema_hint={
                "summary": "string",
                "recurring_issues": ["string"],
            },
        )

    # ------------------------------------------------------------------
    # Task 2: Prompt feedback
    # ------------------------------------------------------------------

    def _prompt_feedback(
        self,
        memory_context: str,
        hyp_text: str,
        review_text: str,
        match_text: str,
        constraints_text: str,
        synthesis: Dict[str, Any],
    ) -> Dict[str, Any]:
        """Write actionable guidance appended to ALL agents' prompts next iteration."""
        system = (
            "You are the **Meta-Review Agent** generating ACTIONABLE FEEDBACK for the next iteration.\n"
            "This feedback will be prepended to EVERY agent's prompt, so it must be universally useful.\n\n"
            "Write feedback that is:\n"
            "1. SPECIFIC: Not 'be more novel' but 'focus on mechanisms involving X, which are under-explored'\n"
            "2. ACTIONABLE: Each point should suggest a concrete change in behavior\n"
            "3. PRIORITIZED: Most important guidance first\n"
            "4. BRIEF: 3-5 bullet points maximum (agents have limited context)\n\n"
            "DIFFERENTIATE by agent role:\n"
            "- For GENERATION: What topics/approaches to explore or avoid next\n"
            "- For REFLECTION: What specific issues to watch for in reviews\n"
            "- For EVOLUTION: Which strategies have been most/least effective\n"
            "- For ALL: What the evaluation criteria should emphasize"
        )
        prompt = (
            f"{memory_context}"
            f"Constraints:\n{constraints_text}\n\n"
            f"Top hypotheses:\n{hyp_text}\n\n"
            f"Recent reviews:\n{review_text}\n\n"
            f"Recent tournament matches:\n{match_text}\n\n"
            f"Critique synthesis summary:\n{synthesis.get('summary', 'N/A')}\n"
            f"Recurring issues:\n"
            + "\n".join(f"- {i}" for i in synthesis.get("recurring_issues", []))
            + "\n\n"
            "Write guidance that all agents should follow. Return JSON with:\n"
            "- prompt_feedback: a paragraph of actionable instructions for all agents"
        )
        return self.llm.json(
            system=system,
            prompt=prompt,
            schema_hint={
                "prompt_feedback": "string",
            },
        )

    # ------------------------------------------------------------------
    # Task 3: Research overview (WITH tools)
    # ------------------------------------------------------------------

    def _research_overview(
        self,
        memory_context: str,
        hyp_text: str,
        constraints_text: str,
    ) -> Dict[str, Any]:
        """Search for survey papers and map knowledge boundaries."""
        system = (
            "You are the Meta-Review Agent (research overview task). "
            "Search for recent survey papers, review articles, and meta-analyses "
            "relevant to the current hypothesis pool. Map the boundaries of "
            "existing knowledge: what is well-established, what is actively "
            "debated, and where the frontier lies. Identify gaps where the "
            "hypotheses could make the most impactful contributions."
        )
        prompt = (
            f"{memory_context}"
            f"Constraints:\n{constraints_text}\n\n"
            f"Top hypotheses being explored:\n{hyp_text}\n\n"
            "Search for survey papers and reviews relevant to these hypotheses. "
            "Map the state of the art. Return JSON with:\n"
            "- research_overview: a multi-paragraph summary of the research "
            "landscape, what is known, what is debated, and where the frontier is"
        )
        tools = self.tools if self.tools else None
        return self.llm.json(
            system=system,
            prompt=prompt,
            schema_hint={
                "research_overview": "string",
            },
            tools=tools,
        )

    # ------------------------------------------------------------------
    # Task 4: Research contacts
    # ------------------------------------------------------------------

    def _research_contacts(
        self,
        memory_context: str,
        hyp_text: str,
        review_text: str,
        constraints_text: str,
    ) -> Dict[str, Any]:
        """Identify domain experts from the literature for potential collaboration."""
        system = (
            "You are the Meta-Review Agent (research contacts task). "
            "Based on the hypotheses and reviews, identify domain experts who "
            "would be most valuable to consult. Focus on researchers whose "
            "published work is directly relevant to the hypotheses being explored. "
            "Include their name, affiliation (if known), and why they are relevant."
        )
        prompt = (
            f"{memory_context}"
            f"Constraints:\n{constraints_text}\n\n"
            f"Top hypotheses:\n{hyp_text}\n\n"
            f"Recent reviews:\n{review_text}\n\n"
            "Identify domain experts. Return JSON with:\n"
            "- research_contacts: list of strings, each describing an expert "
            "(name, affiliation, relevance)"
        )
        return self.llm.json(
            system=system,
            prompt=prompt,
            schema_hint={
                "research_contacts": ["string"],
            },
        )
