from __future__ import annotations

import math
from typing import List

from co_scientist.llm.client import ClaudeClient
from co_scientist.models import ExperimentRun, Hypothesis, HypothesisVerdict


class VerdictEngine:
    def __init__(self, llm: ClaudeClient) -> None:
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
                        raw_model_confidence=0.0,
                        calibration_notes=["missing_run"],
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
                    f"Stderr excerpt:\n{run.stderr[-1200:]}\n"
                    f"Stdout excerpt:\n{run.stdout[-2000:]}\n\n"
                    "Return JSON {verdict, confidence, reasoning}. Verdict in {SUPPORTED, REFUTED, INCONCLUSIVE}."
                ),
                schema_hint={"verdict": "SUPPORTED|REFUTED|INCONCLUSIVE", "confidence": 0.0, "reasoning": "string"},
            )
            raw_verdict = str(data.get("verdict", "INCONCLUSIVE")).upper()
            raw_conf = max(0.0, min(1.0, float(data.get("confidence", 0.0))))
            reasoning = str(data.get("reasoning", ""))
            calibrated_conf, notes = self._calibrate_confidence(run, raw_conf)

            final_verdict = raw_verdict
            if "status_not_completed" in notes and final_verdict == "SUPPORTED":
                final_verdict = "INCONCLUSIVE"
            if "invalid_metric_value_present" in notes and final_verdict == "SUPPORTED":
                final_verdict = "INCONCLUSIVE"
            if "stderr_contains_error_signal" in notes and final_verdict == "SUPPORTED":
                final_verdict = "INCONCLUSIVE"

            verdicts.append(
                HypothesisVerdict(
                    hypothesis_id=h.id,
                    verdict=final_verdict,
                    confidence=calibrated_conf,
                    raw_model_confidence=raw_conf,
                    calibration_notes=notes,
                    reasoning=reasoning,
                )
            )
        return verdicts

    def _calibrate_confidence(self, run: ExperimentRun, raw_conf: float) -> tuple[float, List[str]]:
        notes: List[str] = []
        health_score = 1.0

        if str(run.status).upper() != "COMPLETED":
            health_score *= 0.25
            notes.append("status_not_completed")

        metric_values = self._extract_numeric_values(run.metrics)
        if not metric_values:
            health_score *= 0.45
            notes.append("no_numeric_metrics")
        else:
            finite_values = [v for v in metric_values if math.isfinite(v)]
            if len(finite_values) < len(metric_values):
                health_score *= 0.35
                notes.append("invalid_metric_value_present")

        stderr_lower = (run.stderr or "").lower()
        if any(token in stderr_lower for token in ("traceback", "exception", "runtimeerror", "nan", "cuda error")):
            health_score *= 0.5
            notes.append("stderr_contains_error_signal")

        if not (run.stdout or "").strip():
            health_score *= 0.6
            notes.append("empty_stdout")

        # Blend model confidence with deterministic run-health confidence.
        calibrated = 0.7 * raw_conf + 0.3 * max(0.0, min(1.0, health_score))
        calibrated = max(0.0, min(1.0, calibrated))
        return calibrated, notes

    @staticmethod
    def _extract_numeric_values(obj) -> List[float]:
        out: List[float] = []
        if isinstance(obj, dict):
            for value in obj.values():
                out.extend(VerdictEngine._extract_numeric_values(value))
            return out
        if isinstance(obj, list):
            for value in obj:
                out.extend(VerdictEngine._extract_numeric_values(value))
            return out
        if isinstance(obj, (int, float)):
            out.append(float(obj))
        return out
