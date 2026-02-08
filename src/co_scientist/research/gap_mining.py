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
            system=(
                "You are a **Senior Research Strategist** specializing in identifying high-impact research gaps.\n\n"
                "A 'research gap' is NOT just 'something nobody has studied.' It is a specific, actionable opening where:\n"
                "1. Existing methods have a demonstrated LIMITATION (not just haven't been tried)\n"
                "2. There is sufficient FOUNDATION to build upon (not a random frontier)\n"
                "3. The potential IMPACT justifies the effort (clinical relevance, efficiency gain, safety improvement)\n\n"
                "CLASSIFICATION (tag each gap):\n"
                "- METHODOLOGICAL: A better method is needed for an existing problem\n"
                "- EMPIRICAL: Key experiments or measurements are missing\n"
                "- THEORETICAL: A phenomenon is observed but not explained\n"
                "- TRANSLATIONAL: Lab results exist but haven't been applied to practice\n"
                "- INTERDISCIPLINARY: Two fields could benefit from cross-pollination but haven't connected\n\n"
                "QUALITY CRITERIA:\n"
                "- Each gap must be SPECIFIC (not 'better algorithms needed' but 'no method handles X under Y conditions')\n"
                "- Each gap must be TESTABLE (there must be a concrete experiment that could address it)\n"
                "- Each gap must cite EVIDENCE from the provided papers that demonstrates the limitation\n\n"
                "ANTI-HALLUCINATION: Only identify gaps that are directly supported by evidence in the provided papers. "
                "Do NOT invent limitations that are not mentioned or implied. If a paper claims a limitation, cite it. "
                "If you infer a gap, explicitly state your reasoning chain.\n\n"
                "Return JSON with gaps ranked by impact x testability (highest first)."
            ),
            prompt=(
                f"Research goal: {goal}\n\n"
                "Given the papers below, identify unresolved research gaps that represent the most promising "
                "opportunities for novel contributions.\n\n"
                f"Papers:\n{summarized}\n\n"
                f"For each gap, provide:\n"
                "- title: A specific, descriptive title (not vague)\n"
                "- description: 2-4 sentences explaining the gap, citing specific papers as evidence\n"
                "- gap_type: One of METHODOLOGICAL, EMPIRICAL, THEORETICAL, TRANSLATIONAL, INTERDISCIPLINARY\n"
                "- impact_score: 0.0-1.0 (how significant would closing this gap be?)\n"
                "- testability_score: 0.0-1.0 (how feasible is it to design an experiment addressing this gap?)\n"
                "- evidence_papers: List of paper titles from above that support this gap's existence\n\n"
                f"Return up to {limit} gaps, ranked by impact_score * testability_score descending."
            ),
            schema_hint={
                "gaps": [
                    {
                        "title": "string",
                        "description": "string",
                        "gap_type": "string",
                        "impact_score": 0.0,
                        "testability_score": 0.0,
                        "evidence_papers": ["string"],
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
