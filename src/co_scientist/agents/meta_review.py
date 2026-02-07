from __future__ import annotations

from typing import Any, Dict, List, Optional

from co_scientist.llm.client import ClaudeClient
from co_scientist.models import Hypothesis, MetaReview, ReviewBundle, TournamentMatch


def _format_constraints(constraints: Dict[str, Any]) -> str:
    if not constraints:
        return "None"
    if "text" in constraints and len(constraints) == 1:
        return str(constraints["text"])
    return "\n".join(f"- {k}: {v}" for k, v in constraints.items()) or "None"


class MetaReviewAgent:
    def __init__(self, llm: ClaudeClient) -> None:
        self.llm = llm

    def run(self, hypotheses: List[Hypothesis], reviews: List[ReviewBundle], matches: List[TournamentMatch], constraints: Optional[Dict[str, Any]] = None) -> MetaReview:
        hyp_text = "\n".join(f"- {h.title} (Elo={h.elo_score:.1f})" for h in sorted(hypotheses, key=lambda x: x.elo_score, reverse=True)[:10])
        review_text = "\n".join(f"- {r.hypothesis_id}: {r.full_review.summary}" for r in reviews[-20:])
        match_text = "\n".join(
            f"- {m.hypothesis_a} vs {m.hypothesis_b}, winner={m.winner}, depth={m.debate_depth}" for m in matches[-30:]
        )

        constraints_text = _format_constraints(constraints or {})
        data = self.llm.json(
            system="You are the Meta-review Agent. Summarize recurring issues and generate actionable feedback.",
            prompt=(
                f"Constraints:\n{constraints_text}\n\n"
                f"Top hypotheses:\n{hyp_text}\n\n"
                f"Recent reviews:\n{review_text}\n\n"
                f"Recent matches:\n{match_text}\n\n"
                "Return JSON with summary, recurring_issues[], prompt_feedback, research_overview. "
                "Note any constraint violations observed across hypotheses."
            ),
            schema_hint={
                "summary": "string",
                "recurring_issues": ["string"],
                "prompt_feedback": "string",
                "research_overview": "string",
            },
        )

        return MetaReview(
            summary=str(data.get("summary", "")),
            recurring_issues=[str(i) for i in data.get("recurring_issues", [])],
            prompt_feedback=str(data.get("prompt_feedback", "")),
            research_overview=str(data.get("research_overview", "")),
        )
