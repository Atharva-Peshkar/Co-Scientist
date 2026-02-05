from __future__ import annotations

from math import ceil
from typing import Dict, List

from co_scientist.llm.client import CodexClient
from co_scientist.models import Hypothesis, ReviewBundle


class EvolutionAgent:
    def __init__(self, llm: CodexClient) -> None:
        self.llm = llm

    def run(self, hypotheses: List[Hypothesis], reviews: List[ReviewBundle], max_children: int = 4) -> List[Hypothesis]:
        if not hypotheses:
            return []

        top_n = max(1, ceil(len(hypotheses) * 0.2))
        top = sorted(hypotheses, key=lambda h: h.elo_score, reverse=True)[:top_n]
        review_map: Dict[str, ReviewBundle] = {r.hypothesis_id: r for r in reviews}

        children: List[Hypothesis] = []
        for parent in top[:max_children]:
            critique = ""
            if parent.id in review_map:
                rb = review_map[parent.id]
                critique = f"Full: {rb.full_review.summary}\nDeep issues: {', '.join(rb.deep_verification.issues)}"

            data = self.llm.json(
                system="You are the Evolution Agent. Create a child hypothesis that fixes flaws while preserving novelty.",
                prompt=(
                    f"Parent hypothesis:\n{parent.title}\n{parent.description}\n{parent.proposal}\n\n"
                    f"Critique:\n{critique}\n\n"
                    "Return JSON {title, description, rationale, proposal, citations}."
                ),
                schema_hint={
                    "title": "string",
                    "description": "string",
                    "rationale": "string",
                    "proposal": "string",
                    "citations": ["string"],
                },
            )

            children.append(
                Hypothesis(
                    title=str(data.get("title", parent.title + " Child")),
                    description=str(data.get("description", "")),
                    rationale=str(data.get("rationale", "")),
                    proposal=str(data.get("proposal", "")),
                    citations=[str(c) for c in data.get("citations", [])],
                )
            )
        return children
