from __future__ import annotations

import json
import re
from typing import Any, Dict, List, Optional

from co_scientist.llm.client import ClaudeClient
from co_scientist.models import EvidenceItem, GapItem, Hypothesis, PaperRecord


def _format_constraints(constraints: Dict[str, Any]) -> str:
    if not constraints:
        return "None"
    if "text" in constraints and len(constraints) == 1:
        return str(constraints["text"])
    parts: List[str] = []
    for k, v in constraints.items():
        parts.append(f"- {k}: {v}")
    return "\n".join(parts) if parts else "None"


class GenerationAgent:
    def __init__(self, llm: ClaudeClient) -> None:
        self.llm = llm

    def run(
        self,
        goal: str,
        gaps: List[GapItem],
        papers: List[PaperRecord],
        count: int = 5,
        iteration: int = 0,
        meta_feedback: str = "",
        existing_titles: Optional[List[str]] = None,
        constraints: Optional[Dict[str, Any]] = None,
    ) -> List[Hypothesis]:
        existing_titles = existing_titles or []
        constraints_text = _format_constraints(constraints or {})
        gap_text = "\n".join(f"- {g.title}: {g.description}" for g in gaps[:10])
        paper_text = "\n".join(
            f"- [{p.source.value}] {p.title} ({p.published_date or 'n/a'}) :: {p.abstract[:280]}"
            for p in papers[:40]
        )
        existing_text = "\n".join(f"- {t}" for t in existing_titles[:40])
        data = self.llm.json(
            system=(
                "You are the Generation Agent in an AI co-scientist system. "
                "Generate novel, testable hypotheses and experiment proposals with concrete evidence grounding."
            ),
            prompt=(
                f"Research goal:\n{goal}\n\n"
                f"Constraints:\n{constraints_text}\n\n"
                f"Known gaps:\n{gap_text}\n\n"
                f"Paper context:\n{paper_text}\n\n"
                f"Existing hypotheses to avoid duplicating:\n{existing_text}\n\n"
                f"Meta-review feedback from previous iteration:\n{meta_feedback or 'None'}\n\n"
                f"Generate {count * 2} high-quality hypotheses first, then internally prioritize the best {count}. "
                "Every hypothesis must include at least 2 evidence items and measurable benchmark outcomes. "
                "Respect all constraints listed above when designing proposals."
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
                        "novelty_score": 0.0,
                        "testability_score": 0.0,
                        "feasibility_score": 0.0,
                    }
                ]
            },
        )

        output: List[Hypothesis] = []
        seen_titles = {self._normalize_title(t) for t in existing_titles}
        hypotheses = []
        if isinstance(data, dict):
            hypotheses = data.get("hypotheses", [])
        elif isinstance(data, list):
            hypotheses = data

        for item in hypotheses:
            title = str(item.get("title", "Untitled hypothesis")).strip()
            if not title:
                continue
            normalized = self._normalize_title(title)
            if normalized in seen_titles:
                continue
            evidence = [
                EvidenceItem(
                    claim=str(e.get("claim", "")),
                    source_id=str(e.get("source_id", "")),
                    source_url=str(e.get("source_url", "")),
                    source_date=str(e.get("source_date", "")) if e.get("source_date") is not None else None,
                    confidence=float(e.get("confidence", 0.0)),
                )
                for e in item.get("evidence", [])
                if str(e.get("claim", "")).strip()
            ]

            output.append(
                Hypothesis(
                    title=title,
                    description=str(item.get("description", "")),
                    rationale=str(item.get("rationale", "")),
                    proposal=str(item.get("proposal", "")),
                    citations=[str(c) for c in item.get("citations", [])],
                    created_iteration=iteration,
                    evidence=evidence,
                    novelty_score=float(item.get("novelty_score", 0.0)),
                    testability_score=float(item.get("testability_score", 0.0)),
                    feasibility_score=float(item.get("feasibility_score", 0.0)),
                )
            )
            seen_titles.add(normalized)
            if len(output) >= count:
                break
        return output

    @staticmethod
    def _normalize_title(title: str) -> str:
        return re.sub(r"[^a-z0-9]+", " ", title.lower()).strip()
