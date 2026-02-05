from co_scientist.analysis.verdicts import VerdictEngine
from co_scientist.models import ExperimentRun, Hypothesis


class DummyLLM:
    def json(self, system: str, prompt: str, schema_hint: dict):
        _ = (system, prompt, schema_hint)
        return {
            "verdict": "SUPPORTED",
            "confidence": 0.92,
            "reasoning": "Metrics improved versus baseline.",
        }


def test_verdict_calibration_downgrades_failed_runs():
    engine = VerdictEngine(DummyLLM())

    h = Hypothesis(title="h", description="d", rationale="r", proposal="p")
    run = ExperimentRun(
        hypothesis_id=h.id,
        status="FAILED",
        stdout='{"accuracy": 0.88}',
        stderr="RuntimeError: CUDA out of memory",
        metrics={"accuracy": 0.88},
    )

    verdicts = engine.evaluate([h], [run])
    v = verdicts[0]

    assert v.verdict == "INCONCLUSIVE"
    assert v.confidence < v.raw_model_confidence
    assert "status_not_completed" in v.calibration_notes


def test_verdict_keeps_supported_for_healthy_run():
    engine = VerdictEngine(DummyLLM())

    h = Hypothesis(title="h", description="d", rationale="r", proposal="p")
    run = ExperimentRun(
        hypothesis_id=h.id,
        status="COMPLETED",
        stdout='{"accuracy": 0.91, "f1": 0.89}',
        stderr="",
        metrics={"accuracy": 0.91, "f1": 0.89},
    )

    verdicts = engine.evaluate([h], [run])
    v = verdicts[0]

    assert v.verdict == "SUPPORTED"
    assert v.confidence > 0.7
