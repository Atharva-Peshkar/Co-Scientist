from __future__ import annotations

from typing import List

from co_scientist.llm.client import CodexClient
from co_scientist.models import ExperimentRun, Hypothesis, HypothesisVerdict


class VerdictEngine:
    def __init__(self, llm: CodexClient) -> None:
        self.llm = llm

    def evaluate(self, hypotheses: List[Hypothesis], runs: List[ExperimentRun]) -> List[HypothesisVerdict]:
        runs_by_h = {r.hypothesis_id: r for r in runs}
        verdicts: List[HypothesisVerdict] = []
        for h in hypotheses:
            run = runs_by_h.get(h.id)
            if not run:
                verdicts.append(
                    HypothesisVerdict(
                        hypothesis_id=h.id,
                        verdict="INSUFFICIENT_EVIDENCE",
                        confidence=0.0,
                        reasoning="No experiment run found for hypothesis.",
                    )
                )
                continue

            data = self.llm.json(
                system="You evaluate whether empirical results support or refute a hypothesis.",
                prompt=(
                    f"Hypothesis:\n{h.title}\n{h.description}\n\n"
                    f"Metrics:\n{run.metrics}\n"
                    f"Status: {run.status}\n"
                    f"Stdout excerpt:\n{run.stdout[-2000:]}\n\n"
                    "Return JSON {verdict, confidence, reasoning}. Verdict in {SUPPORTED, REFUTED, INCONCLUSIVE}."
                ),
                schema_hint={"verdict": "SUPPORTED|REFUTED|INCONCLUSIVE", "confidence": 0.0, "reasoning": "string"},
            )
            verdicts.append(
                HypothesisVerdict(
                    hypothesis_id=h.id,
                    verdict=str(data.get("verdict", "INCONCLUSIVE")),
                    confidence=float(data.get("confidence", 0.0)),
                    reasoning=str(data.get("reasoning", "")),
                )
            )
        return verdicts
