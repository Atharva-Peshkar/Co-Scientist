from __future__ import annotations

from math import ceil
from typing import Any, Dict, List, Optional

from co_scientist.llm.client import ClaudeClient
from co_scientist.models import Hypothesis, ReviewBundle


def _format_constraints(constraints: Dict[str, Any]) -> str:
    if not constraints:
        return "None"
    if "text" in constraints and len(constraints) == 1:
        return str(constraints["text"])
    return "\n".join(f"- {k}: {v}" for k, v in constraints.items()) or "None"


class EvolutionAgent:
    def __init__(self, llm: ClaudeClient) -> None:
        self.llm = llm

    def run(
        self,
        hypotheses: List[Hypothesis],
        reviews: List[ReviewBundle],
        max_children: int = 4,
        iteration: int = 0,
        constraints: Optional[Dict[str, Any]] = None,
    ) -> List[Hypothesis]:
        if not hypotheses:
            return []

        top_n = max(1, ceil(len(hypotheses) * 0.2))
        top = sorted(hypotheses, key=lambda h: h.elo_score, reverse=True)[:top_n]
        review_map: Dict[str, ReviewBundle] = {r.hypothesis_id: r for r in reviews}
        strategies = [
            "grounding_enhancement",
            "feasibility_improvement",
            "combination",
            "simplification",
            "divergent_idea",
        ]

        children: List[Hypothesis] = []
        for idx, parent in enumerate(top[:max_children]):
            critique = ""
            if parent.id in review_map:
                rb = review_map[parent.id]
                critique = (
                    f"Full: {rb.full_review.summary}\n"
                    f"Deep issues: {', '.join(rb.deep_verification.issues)}\n"
                    f"Risk flags: {', '.join(rb.full_review.risk_flags)}"
                )

            partner = top[(idx + 1) % len(top)] if len(top) > 1 else parent
            strategy = strategies[idx % len(strategies)]

            constraints_text = _format_constraints(constraints or {})
            data = self.llm.json(
                system=(
                    "You are the Evolution Agent. Create a child hypothesis that fixes flaws while preserving novelty. "
                    "Do not overwrite parent hypotheses; only generate new ones."
                ),
                prompt=(
                    f"Evolution strategy: {strategy}\n\n"
                    f"Constraints:\n{constraints_text}\n\n"
                    f"Parent hypothesis:\n{parent.title}\n{parent.description}\n{parent.proposal}\n\n"
                    f"Secondary inspiration hypothesis:\n{partner.title}\n{partner.description}\n{partner.proposal}\n\n"
                    f"Critique:\n{critique}\n\n"
                    "Return JSON {title, description, rationale, proposal, citations, novelty_score, testability_score, feasibility_score}. "
                    "Respect all constraints."
                ),
                schema_hint={
                    "title": "string",
                    "description": "string",
                    "rationale": "string",
                    "proposal": "string",
                    "citations": ["string"],
                    "novelty_score": 0.0,
                    "testability_score": 0.0,
                    "feasibility_score": 0.0,
                },
            )

            children.append(
                Hypothesis(
                    title=str(data.get("title", parent.title + " Child")),
                    description=str(data.get("description", "")),
                    rationale=str(data.get("rationale", "")),
                    proposal=str(data.get("proposal", "")),
                    citations=[str(c) for c in data.get("citations", [])],
                    parent_id=parent.id,
                    created_iteration=iteration,
                    novelty_score=float(data.get("novelty_score", parent.novelty_score)),
                    testability_score=float(data.get("testability_score", parent.testability_score)),
                    feasibility_score=float(data.get("feasibility_score", parent.feasibility_score)),
                )
            )
        return children
