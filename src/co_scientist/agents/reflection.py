from __future__ import annotations

from typing import Any, Dict, List, Optional

from co_scientist.llm.client import ClaudeClient
from co_scientist.models import Hypothesis, PaperRecord, ReviewBundle, ReviewPass


def _format_constraints(constraints: Dict[str, Any]) -> str:
    if not constraints:
        return "None"
    if "text" in constraints and len(constraints) == 1:
        return str(constraints["text"])
    return "\n".join(f"- {k}: {v}" for k, v in constraints.items()) or "None"


class ReflectionAgent:
    def __init__(self, llm: ClaudeClient) -> None:
        self.llm = llm

    def run(self, hypothesis: Hypothesis, papers: List[PaperRecord], constraints: Optional[Dict[str, Any]] = None) -> ReviewBundle:
        constraints_text = _format_constraints(constraints or {})
        paper_text = "\n".join(
            f"- {p.title} ({p.venue or 'n/a'}, {p.published_date or 'n/a'}): {p.abstract[:300]}"
            for p in papers[:40]
        )
        data = self.llm.json(
            system=(
                "You are the Reflection Agent. Run six review passes: initial, full, deep verification, "
                "observation, simulation, recurrent/tournament."
            ),
            prompt=(
                f"Hypothesis title: {hypothesis.title}\n"
                f"Description: {hypothesis.description}\n"
                f"Rationale: {hypothesis.rationale}\n"
                f"Proposal: {hypothesis.proposal}\n\n"
                f"Constraints:\n{constraints_text}\n\n"
                "Paper context:\n"
                f"{paper_text}\n\n"
                "Return six structured reviews. Flag any constraint violations."
            ),
            schema_hint={
                "initial_review": {
                    "verdict": "string",
                    "summary": "string",
                    "issues": ["string"],
                    "strengths": ["string"],
                    "risk_flags": ["string"],
                    "confidence": 0.0,
                },
                "full_review": {
                    "verdict": "string",
                    "summary": "string",
                    "issues": ["string"],
                    "strengths": ["string"],
                    "risk_flags": ["string"],
                    "confidence": 0.0,
                },
                "deep_verification": {
                    "verdict": "string",
                    "summary": "string",
                    "issues": ["string"],
                    "strengths": ["string"],
                    "risk_flags": ["string"],
                    "confidence": 0.0,
                },
                "observation_review": {
                    "verdict": "string",
                    "summary": "string",
                    "issues": ["string"],
                    "strengths": ["string"],
                    "risk_flags": ["string"],
                    "confidence": 0.0,
                },
                "simulation_review": {
                    "verdict": "string",
                    "summary": "string",
                    "issues": ["string"],
                    "strengths": ["string"],
                    "risk_flags": ["string"],
                    "confidence": 0.0,
                },
                "recurrent_review": {
                    "verdict": "string",
                    "summary": "string",
                    "issues": ["string"],
                    "strengths": ["string"],
                    "risk_flags": ["string"],
                    "confidence": 0.0,
                },
            },
        )

        def parse_pass(key: str) -> ReviewPass:
            p = data.get(key, {})
            return ReviewPass(
                verdict=str(p.get("verdict", "UNKNOWN")),
                summary=str(p.get("summary", "")),
                issues=[str(i) for i in p.get("issues", [])],
                strengths=[str(i) for i in p.get("strengths", [])],
                risk_flags=[str(i) for i in p.get("risk_flags", [])],
                confidence=max(0.0, min(1.0, float(p.get("confidence", 0.0)))),
            )

        bundle = ReviewBundle(
            hypothesis_id=hypothesis.id,
            initial_review=parse_pass("initial_review"),
            full_review=parse_pass("full_review"),
            deep_verification=parse_pass("deep_verification"),
            observation_review=parse_pass("observation_review"),
            simulation_review=parse_pass("simulation_review"),
            recurrent_review=parse_pass("recurrent_review"),
        )
        if not hypothesis.evidence:
            bundle.full_review.risk_flags.append("no_evidence_items")
            bundle.full_review.confidence = min(bundle.full_review.confidence, 0.45)
        if hypothesis.novelty_score < 0.35:
            bundle.initial_review.risk_flags.append("low_novelty_signal")

        hypothesis.critique = (
            f"Full review: {bundle.full_review.summary}\n"
            f"Deep verification issues: {', '.join(bundle.deep_verification.issues)}\n"
            f"Safety/risk flags: {', '.join(bundle.full_review.risk_flags)}"
        )
        return bundle
