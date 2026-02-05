from __future__ import annotations

from typing import List

from co_scientist.llm.client import CodexClient
from co_scientist.models import Hypothesis, MetaReview, ReviewBundle, TournamentMatch


class MetaReviewAgent:
    def __init__(self, llm: CodexClient) -> None:
        self.llm = llm

    def run(self, hypotheses: List[Hypothesis], reviews: List[ReviewBundle], matches: List[TournamentMatch]) -> MetaReview:
        hyp_text = "\n".join(f"- {h.title} (Elo={h.elo_score:.1f})" for h in sorted(hypotheses, key=lambda x: x.elo_score, reverse=True)[:10])
        review_text = "\n".join(f"- {r.hypothesis_id}: {r.full_review.summary}" for r in reviews[-20:])
        match_text = "\n".join(
            f"- {m.hypothesis_a} vs {m.hypothesis_b}, winner={m.winner}, depth={m.debate_depth}" for m in matches[-30:]
        )

        data = self.llm.json(
            system="You are the Meta-review Agent. Summarize recurring issues and generate actionable feedback.",
            prompt=(
                f"Top hypotheses:\n{hyp_text}\n\n"
                f"Recent reviews:\n{review_text}\n\n"
                f"Recent matches:\n{match_text}\n\n"
                "Return JSON with summary, recurring_issues[], prompt_feedback, research_overview."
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
