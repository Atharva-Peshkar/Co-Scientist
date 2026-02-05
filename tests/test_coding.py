import json
import subprocess
import sys

from co_scientist.agents.coding import CodingAgent
from co_scientist.models import ExperimentPlan, Hypothesis


class DummyLLM:
    def json(self, system: str, prompt: str, schema_hint: dict):
        _ = (system, prompt, schema_hint)
        return {
            "benchmark_tasks": ["synthetic"],
            "baselines": ["candidate", "small_cnn"],
            "seeds": [1, 2],
            "metrics": ["accuracy"],
            "command_matrix": ["python experiment.py"],
        }

    def text(self, system: str, prompt: str):
        _ = (system, prompt)
        return (
            "import argparse\n"
            "import json\n"
            "p = argparse.ArgumentParser()\n"
            "p.add_argument('--seed', type=int, default=0)\n"
            "p.add_argument('--task', type=str, default='synthetic')\n"
            "p.add_argument('--baseline', type=str, default='candidate')\n"
            "args = p.parse_args()\n"
            "print('running')\n"
            "print(json.dumps({'accuracy': 0.4 + 0.1 * args.seed}))\n"
        )


def test_write_workspace_generates_runner_and_aggregates(tmp_path):
    coding = CodingAgent(DummyLLM())
    h = Hypothesis(title="h", description="d", rationale="r", proposal="p")
    plan = ExperimentPlan(
        hypothesis_id=h.id,
        benchmark_tasks=["toy"],
        baselines=["base"],
        seeds=[1, 2],
        metrics=["accuracy"],
        command_matrix=["python experiment.py"],
    )

    workspace = coding.write_workspace(plan=plan, hypothesis=h, run_dir=tmp_path)
    assert (workspace / "run_benchmarks.py").exists()
    assert "PyYAML" in (workspace / "requirements.txt").read_text(encoding="utf-8")

    proc = subprocess.run(
        [sys.executable, "run_benchmarks.py"],
        cwd=str(workspace),
        check=False,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0

    summary = json.loads((workspace / "benchmark_results.json").read_text(encoding="utf-8"))
    assert summary["total_commands"] == 2
    assert summary["successful_commands"] == 2
    assert summary["aggregate_metrics"]["accuracy"] == 0.55
