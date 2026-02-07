from __future__ import annotations

from typing import List

from co_scientist.llm.client import ClaudeClient
from co_scientist.models import GapItem, PaperRecord


class GapMiningService:
    def __init__(self, llm: ClaudeClient) -> None:
        self.llm = llm

    def identify_gaps(self, goal: str, papers: List[PaperRecord], limit: int = 8) -> List[GapItem]:
        summarized = "\n".join(
            f"- {p.title} ({p.venue or 'unknown'}, {p.published_date or 'n/a'}): {p.abstract[:500]}"
            for p in papers[:80]
        )
        data = self.llm.json(
            system="You mine scientific gaps and rank them by impact and testability.",
            prompt=(
                f"Research goal: {goal}\n\n"
                "Given the papers below, identify unresolved research gaps.\n"
                f"Papers:\n{summarized}\n\n"
                f"Return up to {limit} gaps."
            ),
            schema_hint={
                "gaps": [
                    {
                        "title": "string",
                        "description": "string",
                        "impact_score": 0.0,
                        "testability_score": 0.0,
                    }
                ]
            },
        )
        gaps = []
        if isinstance(data, dict):
            gaps = data.get("gaps", [])
        elif isinstance(data, list):
            gaps = data
        out: List[GapItem] = []
        for item in gaps[:limit]:
            out.append(
                GapItem(
                    title=str(item.get("title", "Untitled gap")),
                    description=str(item.get("description", "")),
                    impact_score=float(item.get("impact_score", 0.0)),
                    testability_score=float(item.get("testability_score", 0.0)),
                )
            )
        return out
