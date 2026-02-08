"""Reproducibility Package Agent.

Generates a complete reproducibility package:
- Dockerfile
- Pinned requirements.txt
- run_all.sh
- expected_results.json (with conformal bounds)
- hardware_specs.json
- random_seeds.json
- README.md
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional

from co_scientist.llm.providers import LLMProvider, ToolDef
from co_scientist.memory import ContextMemory
from co_scientist.models import (
    ExperimentPlan,
    ExperimentRun,
    Hypothesis,
    StatisticalAnalysis,
)

logger = logging.getLogger(__name__)


class ReproducibilityAgent:
    """Generates a complete reproducibility package for the experiments."""

    def __init__(
        self,
        llm: LLMProvider,
        tools: Optional[List[ToolDef]] = None,
        memory: Optional[ContextMemory] = None,
    ) -> None:
        self.llm = llm
        self.tools = tools or []
        self.memory = memory

    def generate(
        self,
        hypotheses: List[Hypothesis],
        plans: List[ExperimentPlan],
        runs: List[ExperimentRun],
        analyses: List[StatisticalAnalysis],
        run_dir: Path,
    ) -> Path:
        """Generate the full reproducibility package."""
        repro_dir = run_dir / "reproducibility"
        repro_dir.mkdir(parents=True, exist_ok=True)

        self._write_dockerfile(repro_dir)
        self._write_requirements(repro_dir)
        self._write_run_all(repro_dir, plans)
        self._write_expected_results(repro_dir, runs, analyses)
        self._write_hardware_specs(repro_dir)
        self._write_random_seeds(repro_dir, plans)
        self._write_readme(repro_dir, hypotheses, plans)

        logger.info("Reproducibility package generated at %s", repro_dir)
        return repro_dir

    @staticmethod
    def _write_dockerfile(repro_dir: Path) -> None:
        content = """\
FROM pytorch/pytorch:2.1.0-cuda12.1-cudnn8-runtime

WORKDIR /experiment

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

ENTRYPOINT ["bash", "run_all.sh"]
"""
        (repro_dir / "Dockerfile").write_text(content, encoding="utf-8")

    @staticmethod
    def _write_requirements(repro_dir: Path) -> None:
        content = """\
torch==2.1.0
torchvision==0.16.0
scikit-learn==1.3.2
numpy==1.26.2
scipy==1.11.4
matplotlib==3.8.2
seaborn==0.13.0
PyYAML==6.0.1
"""
        (repro_dir / "requirements.txt").write_text(content, encoding="utf-8")

    @staticmethod
    def _write_run_all(repro_dir: Path, plans: List[ExperimentPlan]) -> None:
        lines = [
            "#!/bin/bash",
            "set -eu",
            "",
            'echo "=== Reproducibility Run ==="',
            'echo "Started at: $(date -u)"',
            "",
        ]
        for i, plan in enumerate(plans):
            lines.append(f'echo "--- Hypothesis {i+1}: {plan.hypothesis_id[:8]} ---"')
            for task in plan.benchmark_tasks:
                for baseline in plan.baselines:
                    for seed in plan.seeds:
                        cmd = f"python experiment.py --task {task} --baseline {baseline} --seed {seed}"
                        lines.append(f'echo "Running: {cmd}"')
                        lines.append(cmd)
            lines.append("")

        lines.append('echo "=== All experiments complete ==="')
        lines.append('echo "Finished at: $(date -u)"')

        (repro_dir / "run_all.sh").write_text("\n".join(lines) + "\n", encoding="utf-8")

    @staticmethod
    def _write_expected_results(
        repro_dir: Path,
        runs: List[ExperimentRun],
        analyses: List[StatisticalAnalysis],
    ) -> None:
        results: Dict[str, Any] = {}
        analyses_by_h = {a.hypothesis_id: a for a in analyses}

        for run in runs:
            entry: Dict[str, Any] = {
                "status": run.status,
                "metrics": run.metrics,
            }
            analysis = analyses_by_h.get(run.hypothesis_id)
            if analysis:
                entry["conformal_bounds"] = {
                    "lower": analysis.conformal_lower,
                    "upper": analysis.conformal_upper,
                    "coverage": analysis.conformal_coverage,
                }
                entry["significant"] = analysis.overall_significant
            results[run.hypothesis_id] = entry

        (repro_dir / "expected_results.json").write_text(
            json.dumps(results, indent=2), encoding="utf-8"
        )

    @staticmethod
    def _write_hardware_specs(repro_dir: Path) -> None:
        specs = {
            "recommended": {
                "gpu": "NVIDIA A100 80GB or H100 80GB",
                "cpu": "8+ cores",
                "ram_gb": 64,
                "disk_gb": 100,
            },
            "minimum": {
                "gpu": "NVIDIA GPU with 16GB+ VRAM",
                "cpu": "4+ cores",
                "ram_gb": 32,
                "disk_gb": 50,
            },
            "software": {
                "cuda": "12.1+",
                "python": "3.10+",
                "os": "Ubuntu 22.04+",
            },
        }
        (repro_dir / "hardware_specs.json").write_text(
            json.dumps(specs, indent=2), encoding="utf-8"
        )

    @staticmethod
    def _write_random_seeds(repro_dir: Path, plans: List[ExperimentPlan]) -> None:
        seeds_info: Dict[str, Any] = {}
        for plan in plans:
            seeds_info[plan.hypothesis_id] = {
                "seeds": plan.seeds,
                "note": "Each seed controls all RNG sources (torch, numpy, random, CUDA).",
            }
        (repro_dir / "random_seeds.json").write_text(
            json.dumps(seeds_info, indent=2), encoding="utf-8"
        )

    @staticmethod
    def _write_readme(repro_dir: Path, hypotheses: List[Hypothesis], plans: List[ExperimentPlan]) -> None:
        lines = [
            "# Reproducibility Package",
            "",
            "## Overview",
            "This package contains everything needed to reproduce the experiments.",
            "",
            "## Contents",
            "- `Dockerfile` - Container definition with all dependencies",
            "- `requirements.txt` - Pinned Python dependencies",
            "- `run_all.sh` - Script to run all experiments",
            "- `expected_results.json` - Expected results with conformal bounds",
            "- `hardware_specs.json` - Recommended hardware specifications",
            "- `random_seeds.json` - Random seeds used for each experiment",
            "",
            "## Quick Start",
            "```bash",
            "docker build -t co-scientist-repro .",
            "docker run --gpus all co-scientist-repro",
            "```",
            "",
            "## Hypotheses Tested",
        ]
        for i, h in enumerate(hypotheses[:10], 1):
            lines.append(f"{i}. **{h.title}**")
            lines.append(f"   {h.description[:150]}...")
            lines.append("")

        lines.extend([
            "## Experiment Configuration",
        ])
        for plan in plans[:10]:
            lines.append(f"- Hypothesis `{plan.hypothesis_id[:8]}`: "
                        f"tasks={plan.benchmark_tasks}, baselines={plan.baselines}, seeds={plan.seeds}")

        (repro_dir / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
