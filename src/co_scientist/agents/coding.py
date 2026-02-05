from __future__ import annotations

from pathlib import Path
from typing import List

import yaml

from co_scientist.llm.client import CodexClient
from co_scientist.models import ExperimentPlan, Hypothesis


class CodingAgent:
    def __init__(self, llm: CodexClient) -> None:
        self.llm = llm

    def build_experiment_plan(self, hypothesis: Hypothesis) -> ExperimentPlan:
        data = self.llm.json(
            system="You design benchmark experiment plans.",
            prompt=(
                f"Hypothesis:\n{hypothesis.title}\n{hypothesis.description}\n{hypothesis.proposal}\n\n"
                "Return benchmark_tasks, baselines, seeds, metrics, command_matrix as JSON."
            ),
            schema_hint={
                "benchmark_tasks": ["string"],
                "baselines": ["string"],
                "seeds": [1, 2, 3],
                "metrics": ["string"],
                "command_matrix": ["python train.py --seed 1"],
            },
        )
        return ExperimentPlan(
            hypothesis_id=hypothesis.id,
            benchmark_tasks=[str(x) for x in data.get("benchmark_tasks", [])],
            baselines=[str(x) for x in data.get("baselines", [])],
            seeds=[int(x) for x in data.get("seeds", [1, 2, 3])],
            metrics=[str(x) for x in data.get("metrics", [])],
            command_matrix=[str(x) for x in data.get("command_matrix", [])],
        )

    def write_workspace(self, plan: ExperimentPlan, hypothesis: Hypothesis, run_dir: Path) -> Path:
        work = run_dir / "workspace"
        work.mkdir(parents=True, exist_ok=True)

        experiment_code = self.llm.text(
            system=(
                "You are a senior ML engineer. Write a self-contained experiment.py script. "
                "The last stdout line must be JSON metrics."
            ),
            prompt=(
                f"Hypothesis title: {hypothesis.title}\n"
                f"Hypothesis description: {hypothesis.description}\n"
                f"Proposal: {hypothesis.proposal}\n"
                f"Benchmark tasks: {plan.benchmark_tasks}\n"
                f"Baselines: {plan.baselines}\n"
                f"Metrics: {plan.metrics}\n"
                "Use PyTorch or sklearn and synthetic data fallback when dataset is unavailable."
            ),
        )

        (work / "experiment.py").write_text(experiment_code, encoding="utf-8")
        (work / "requirements.txt").write_text("torch\nscikit-learn\nnumpy\n", encoding="utf-8")
        (work / "experiment_plan.yaml").write_text(yaml.safe_dump(plan.model_dump(), sort_keys=False), encoding="utf-8")
        return work
