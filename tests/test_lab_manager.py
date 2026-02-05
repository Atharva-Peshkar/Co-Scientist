import json

from co_scientist.agents.lab_manager import LabManagerAgent
from co_scientist.config import Settings
from co_scientist.models import ExperimentRun


def test_parse_last_json_tolerates_noisy_stdout():
    stdout = "\n".join(
        [
            "starting benchmark run",
            "seed=1 done",
            "metrics=> {\"accuracy\": 0.81, \"f1\": 0.79}",
            "cleanup complete",
        ]
    )
    parsed = LabManagerAgent._parse_last_json(stdout)

    assert parsed["accuracy"] == 0.81
    assert parsed["f1"] == 0.79


def test_write_run_results_contract_and_aggregation(tmp_path):
    agent = LabManagerAgent(Settings())
    run_root = tmp_path / "run_20260205_120000"
    run_root.mkdir(parents=True, exist_ok=True)

    run_a = ExperimentRun(
        hypothesis_id="h1",
        instance_id="i-1",
        instance_ip="1.2.3.4",
        status="COMPLETED",
        metrics={"accuracy": 0.8},
        duration_sec=11.2,
    )
    run_b = ExperimentRun(
        hypothesis_id="h2",
        instance_id="i-2",
        instance_ip="1.2.3.5",
        status="FAILED",
        metrics={"accuracy": 0.6},
        duration_sec=15.0,
    )

    agent._write_run_results(run_root, run_root / "h_1", run_a, exit_code=0, stderr_summary="", command_summary={})
    agent._write_run_results(run_root, run_root / "h_2", run_b, exit_code=1, stderr_summary="OOM", command_summary={})

    payload = json.loads((run_root / "run_results.json").read_text(encoding="utf-8"))
    assert payload["run_id"] == run_root.name
    assert payload["result_count"] == 2
    assert payload["aggregated_metrics"]["accuracy"] == 0.7

    first = payload["results"][0]
    assert "instance" in first
    assert "command_status" in first
    assert "stderr_summary" in first
