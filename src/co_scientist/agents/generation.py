from __future__ import annotations

from typing import List

from co_scientist.llm.client import CodexClient
from co_scientist.models import EvidenceItem, GapItem, Hypothesis, PaperRecord


class GenerationAgent:
    def __init__(self, llm: CodexClient) -> None:
        self.llm = llm

    def run(self, goal: str, gaps: List[GapItem], papers: List[PaperRecord], count: int = 5) -> List[Hypothesis]:
        gap_text = "\n".join(f"- {g.title}: {g.description}" for g in gaps[:10])
        paper_text = "\n".join(
            f"- [{p.source.value}] {p.title} ({p.published_date or 'n/a'}) :: {p.abstract[:280]}"
            for p in papers[:40]
        )
        data = self.llm.json(
            system=(
                "You are the Generation Agent in an AI co-scientist system. "
                "Generate novel, testable hypotheses and experiment proposals."
            ),
            prompt=(
                f"Research goal:\n{goal}\n\n"
                f"Known gaps:\n{gap_text}\n\n"
                f"Paper context:\n{paper_text}\n\n"
                f"Generate {count} high-quality hypotheses."
            ),
            schema_hint={
                "hypotheses": [
                    {
                        "title": "string",
                        "description": "string",
                        "rationale": "string",
                        "proposal": "string",
                        "citations": ["string"],
                        "evidence": [
                            {
                                "claim": "string",
                                "source_id": "string",
                                "source_url": "string",
                                "source_date": "string",
                                "confidence": 0.0,
                            }
                        ],
                    }
                ]
            },
        )

        output: List[Hypothesis] = []
        for item in data.get("hypotheses", [])[:count]:
            evidence = [
                EvidenceItem(
                    claim=str(e.get("claim", "")),
                    source_id=str(e.get("source_id", "")),
                    source_url=str(e.get("source_url", "")),
                    source_date=str(e.get("source_date", "")) if e.get("source_date") is not None else None,
                    confidence=float(e.get("confidence", 0.0)),
                )
                for e in item.get("evidence", [])
            ]
            output.append(
                Hypothesis(
                    title=str(item.get("title", "Untitled hypothesis")),
                    description=str(item.get("description", "")),
                    rationale=str(item.get("rationale", "")),
                    proposal=str(item.get("proposal", "")),
                    citations=[str(c) for c in item.get("citations", [])],
                    evidence=evidence,
                )
            )
        return output
