from __future__ import annotations

import re
import textwrap
from pathlib import Path

import yaml

from co_scientist.llm.client import CodexClient
from co_scientist.models import ExperimentPlan, Hypothesis


class CodingAgent:
    def __init__(self, llm: CodexClient) -> None:
        self.llm = llm

    def build_experiment_plan(self, hypothesis: Hypothesis) -> ExperimentPlan:
        # Keep the plan compatible with the built-in benchmark runner contract:
        # `run_benchmarks.py` will run one command for every (task, baseline, seed) combination.
        allowed_tasks = ["cifar10", "synthetic"]
        allowed_baselines = ["candidate", "small_cnn"]
        data = self.llm.json(
            system="You design benchmark experiment plans.",
            prompt=(
                f"Hypothesis:\n{hypothesis.title}\n{hypothesis.description}\n{hypothesis.proposal}\n\n"
                "Return benchmark_tasks, baselines, seeds, metrics, command_matrix as JSON.\n"
                "IMPORTANT:\n"
                "- command_matrix must only run experiment.py (no other files).\n"
                "- Choose benchmark_tasks ONLY from: " + ", ".join(allowed_tasks) + "\n"
                "- Choose baselines ONLY from: " + ", ".join(allowed_baselines) + "\n"
                "- Include at least one baseline (candidate) and at least one comparator baseline."
            ),
            schema_hint={
                "benchmark_tasks": allowed_tasks,
                "baselines": allowed_baselines,
                "seeds": [1, 2, 3],
                "metrics": ["string"],
                "command_matrix": ["python experiment.py"],
            },
        )
        # Enforce runner contract: the workspace contains experiment.py + run_benchmarks.py.
        # For reliability, ignore any extra flags the LLM invents and always run the canonical command.
        commands = ["python experiment.py"]
        tasks = [str(x).strip().lower() for x in data.get("benchmark_tasks", []) if str(x).strip()]
        tasks = [t for t in tasks if t in allowed_tasks]
        if not tasks:
            tasks = ["synthetic"]
        baselines = [str(x).strip().lower() for x in data.get("baselines", []) if str(x).strip()]
        baselines = [b for b in baselines if b in allowed_baselines]
        if "candidate" not in baselines:
            baselines.insert(0, "candidate")
        # Ensure at least one non-candidate baseline for comparison.
        if len(set(baselines)) < 2:
            baselines.append("small_cnn")
        return ExperimentPlan(
            hypothesis_id=hypothesis.id,
            benchmark_tasks=tasks,
            baselines=baselines,
            seeds=[int(x) for x in data.get("seeds", [1, 2, 3])],
            metrics=[str(x) for x in data.get("metrics", [])],
            command_matrix=commands,
        )

    def write_workspace(self, plan: ExperimentPlan, hypothesis: Hypothesis, run_dir: Path) -> Path:
        work = run_dir / "workspace"
        work.mkdir(parents=True, exist_ok=True)

        prompt = (
            f"Hypothesis title: {hypothesis.title}\n"
            f"Hypothesis description: {hypothesis.description}\n"
            f"Proposal: {hypothesis.proposal}\n"
            f"Benchmark tasks: {plan.benchmark_tasks}\n"
            f"Baselines: {plan.baselines}\n"
            f"Metrics: {plan.metrics}\n\n"
            "Write a single, self-contained Python script named experiment.py.\n"
            "Hard requirements:\n"
            "- Output ONLY valid Python code. No markdown. No backticks. No explanation text.\n"
            "- Must run in a clean virtualenv with only packages from requirements.txt.\n"
            "- Use GPU if available.\n"
            "- Must accept a --seed integer arg (default 0) and use it to seed RNGs.\n"
            "- Must accept --task and --baseline string args.\n"
            "- FORBIDDEN: simulated / fabricated metrics. Every reported metric must be computed from real model outputs.\n"
            "- The final stdout line MUST be a single JSON object with numeric metrics.\n"
            "- Keep runtime short (target < 2 minutes per run); if using CIFAR-10, use a small epoch count.\n"
        )
        experiment_code = self._generate_compliant_experiment(prompt, plan)

        (work / "experiment.py").write_text(experiment_code, encoding="utf-8")
        # Keep dependencies minimal but include torchvision for standard vision benchmarks.
        (work / "requirements.txt").write_text(
            "torch\ntorchvision\nscikit-learn\nnumpy\nPyYAML\n", encoding="utf-8"
        )
        (work / "experiment_plan.yaml").write_text(
            yaml.safe_dump(plan.model_dump(), sort_keys=False), encoding="utf-8"
        )
        (work / "run_benchmarks.py").write_text(self._benchmark_runner_script(), encoding="utf-8")
        return work

    @staticmethod
    def _validate_experiment_code(code: str, plan: ExperimentPlan) -> list[str]:
        issues: list[str] = []
        lowered = (code or "").lower()
        if re.search(r"\\bsimulat(?:e|ed|ion)\\b", lowered):
            issues.append("Contains 'simulate'/'simulated' wording (looks like fabricated metrics).")
        if any(token in lowered for token in ("fake metric", "fabricated", "placeholder metrics")):
            issues.append("Contains wording that suggests fabricated/placeholder metrics.")
        for flag in ("--seed", "--task", "--baseline"):
            if flag not in code:
                issues.append(f"Missing required CLI flag {flag}.")
        if "json.dumps" not in code:
            issues.append("Must print metrics via json.dumps(...) on the final stdout line.")
        tasks = [str(t).strip().lower() for t in (plan.benchmark_tasks or [])]
        if any("cifar10" == t for t in tasks):
            # Heuristic: require concrete CIFAR-10 usage if the plan claims it.
            if "cifar10" not in lowered or "torchvision" not in lowered:
                issues.append("Plan includes task=cifar10, but script does not reference torchvision/CIFAR10.")
        return issues

    def _generate_compliant_experiment(self, prompt: str, plan: ExperimentPlan) -> str:
        system = "You are a senior ML engineer. Return only valid Python code."
        raw = self.llm.text(system=system, prompt=prompt)
        code = self._extract_python(raw)
        last_issues: list[str] = []
        for attempt in range(3):
            try:
                compile(code, "experiment.py", "exec")
            except SyntaxError as exc:
                fix_prompt = (
                    "The following experiment.py content has a SyntaxError. "
                    "Return a corrected full script. Output ONLY valid Python code.\n\n"
                    f"SyntaxError: {exc}\n\n"
                    "Broken script:\n"
                    f"{code}\n"
                )
                raw = self.llm.text(system=system, prompt=fix_prompt)
                code = self._extract_python(raw)
                continue

            issues = self._validate_experiment_code(code, plan)
            if not issues:
                return code
            last_issues = issues
            fix_prompt = (
                "Your previous experiment.py violated hard requirements and will be rejected.\n\n"
                "Violations:\n- "
                + "\n- ".join(issues)
                + "\n\nReturn a fully corrected experiment.py. Output ONLY valid Python code.\n\n"
                "Previous script:\n"
                f"{code}\n"
            )
            raw = self.llm.text(system=system, prompt=fix_prompt)
            code = self._extract_python(raw)

        raise RuntimeError(f"Failed to generate a compliant experiment.py after 3 attempts: {last_issues}")

    @staticmethod
    def _benchmark_runner_script() -> str:
        return textwrap.dedent(
            '''\
            from __future__ import annotations

            import json
            import os
            import shlex
            import subprocess
            import sys
            import time
            from pathlib import Path
            from typing import Any

            import yaml

            PYTHON = shlex.quote(sys.executable)


            def _rewrite_python_interpreter(command: str) -> str:
                stripped = (command or "").lstrip()
                for prefix in ("python3 ", "python "):
                    if stripped.startswith(prefix):
                        return PYTHON + " " + stripped[len(prefix) :]
                if stripped in ("python", "python3"):
                    return PYTHON
                return command


            def _parse_last_json(stdout: str) -> dict[str, Any]:
                lines = [line.strip() for line in stdout.splitlines() if line.strip()]
                for line in reversed(lines):
                    try:
                        parsed = json.loads(line)
                    except Exception:
                        left = line.find("{")
                        right = line.rfind("}")
                        if left == -1 or right == -1 or right <= left:
                            continue
                        try:
                            parsed = json.loads(line[left : right + 1])
                        except Exception:
                            continue
                    if isinstance(parsed, dict):
                        return parsed
                return {}


            def _normalize_matrix(plan: dict[str, Any]) -> list[dict[str, Any]]:
                raw_commands = [str(x).strip() for x in plan.get("command_matrix", []) if str(x).strip()]
                raw_commands = [cmd for cmd in raw_commands if "experiment.py" in cmd]
                if not raw_commands:
                    raw_commands = ["python experiment.py"]

                tasks = [str(x).strip() for x in plan.get("benchmark_tasks", []) if str(x).strip()]
                if not tasks:
                    tasks = ["synthetic"]
                baselines = [str(x).strip() for x in plan.get("baselines", []) if str(x).strip()]
                if not baselines:
                    baselines = ["candidate"]

                raw_seeds = plan.get("seeds", [1])
                seeds: list[int] = []
                for value in raw_seeds:
                    try:
                        seeds.append(int(value))
                    except Exception:
                        continue
                if not seeds:
                    seeds = [1]

                items: list[dict[str, Any]] = []
                for command in raw_commands:
                    for task in tasks:
                        for baseline in baselines:
                            for seed in seeds:
                                resolved = command
                                if "{task}" in resolved:
                                    resolved = resolved.replace("{task}", str(task))
                                elif "--task" not in resolved:
                                    resolved = f"{resolved} --task {task}"

                                if "{baseline}" in resolved:
                                    resolved = resolved.replace("{baseline}", str(baseline))
                                elif "--baseline" not in resolved:
                                    resolved = f"{resolved} --baseline {baseline}"

                                if "{seed}" in resolved:
                                    resolved = resolved.replace("{seed}", str(seed))
                                elif "--seed" not in resolved:
                                    resolved = f"{resolved} --seed {seed}"

                                resolved = _rewrite_python_interpreter(resolved)
                                items.append(
                                    {
                                        "base_command": command,
                                        "resolved_command": resolved,
                                        "seed": seed,
                                        "task": str(task),
                                        "baseline": str(baseline),
                                    }
                                )
                return items


            def _aggregate_metrics(command_runs: list[dict[str, Any]]) -> dict[str, float]:
                sums: dict[str, float] = {}
                counts: dict[str, int] = {}
                for run in command_runs:
                    metrics = run.get("metrics") or {}
                    if not isinstance(metrics, dict):
                        continue
                    for key, value in metrics.items():
                        if isinstance(value, (int, float)):
                            sums[key] = sums.get(key, 0.0) + float(value)
                            counts[key] = counts.get(key, 0) + 1
                return {key: (sums[key] / counts[key]) for key in sums if counts.get(key, 0) > 0}

            def _aggregate_by_config(command_runs: list[dict[str, Any]]) -> dict[str, dict[str, float]]:
                grouped: dict[str, list[dict[str, Any]]] = {}
                for run in command_runs:
                    task = str(run.get("task") or "unknown")
                    baseline = str(run.get("baseline") or "unknown")
                    key = f"task={task}|baseline={baseline}"
                    grouped.setdefault(key, []).append(run)
                return {k: _aggregate_metrics(v) for k, v in grouped.items()}


            def main() -> int:
                plan_path = Path("experiment_plan.yaml")
                plan: dict[str, Any] = {}
                if plan_path.exists():
                    loaded = yaml.safe_load(plan_path.read_text(encoding="utf-8"))
                    if isinstance(loaded, dict):
                        plan = loaded

                matrix = _normalize_matrix(plan)
                logs_dir = Path("logs")
                logs_dir.mkdir(parents=True, exist_ok=True)

                command_runs: list[dict[str, Any]] = []
                for idx, item in enumerate(matrix, start=1):
                    cmd = str(item["resolved_command"])
                    seed = int(item["seed"])
                    task = str(item.get("task") or "")
                    baseline = str(item.get("baseline") or "")

                    env = os.environ.copy()
                    env["CO_SCI_SEED"] = str(seed)

                    started = time.time()
                    proc = subprocess.run(cmd, shell=True, text=True, capture_output=True, env=env)
                    duration = time.time() - started
                    status = "COMPLETED" if proc.returncode == 0 else "FAILED"
                    metrics = _parse_last_json(proc.stdout)

                    out_path = logs_dir / f"command_{idx:02d}_seed_{seed}.out.log"
                    err_path = logs_dir / f"command_{idx:02d}_seed_{seed}.err.log"
                    out_path.write_text(proc.stdout, encoding="utf-8")
                    err_path.write_text(proc.stderr, encoding="utf-8")

                    command_runs.append(
                        {
                            "index": idx,
                            "seed": seed,
                            "task": task,
                            "baseline": baseline,
                            "base_command": item["base_command"],
                            "resolved_command": cmd,
                            "status": status,
                            "exit_code": proc.returncode,
                            "duration_sec": duration,
                            "metrics": metrics,
                            "stdout_log": str(out_path),
                            "stderr_log": str(err_path),
                        }
                    )

                aggregate_metrics = _aggregate_metrics(command_runs)
                by_config = _aggregate_by_config(command_runs)
                failed = [x for x in command_runs if x.get("status") != "COMPLETED"]
                summary = {
                    "aggregate_metrics": aggregate_metrics,
                    "by_config": by_config,
                    "total_commands": len(command_runs),
                    "successful_commands": len(command_runs) - len(failed),
                    "failed_commands": len(failed),
                    "command_runs": command_runs,
                }
                Path("benchmark_results.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

                print(json.dumps({"aggregate_metrics": aggregate_metrics}))
                print(
                    json.dumps(
                        {
                            "aggregate_metrics": aggregate_metrics,
                            "by_config": by_config,
                            "total_commands": len(command_runs),
                            "successful_commands": len(command_runs) - len(failed),
                            "failed_commands": len(failed),
                        }
                    )
                )
                return 0 if not failed else 1


            if __name__ == "__main__":
                raise SystemExit(main())
            '''
        )

    def _generate_valid_python(self, prompt: str) -> str:
        system = "You are a senior ML engineer. Return only valid Python code."
        raw = self.llm.text(system=system, prompt=prompt)
        code = self._extract_python(raw)
        try:
            compile(code, "experiment.py", "exec")
            return code
        except SyntaxError as exc:
            fix_prompt = (
                "The following experiment.py content has a SyntaxError. "
                "Return a corrected full script. Output ONLY valid Python code.\n\n"
                f"SyntaxError: {exc}\n\n"
                "Broken script:\n"
                f"{code}\n"
            )
            fixed_raw = self.llm.text(system=system, prompt=fix_prompt)
            fixed = self._extract_python(fixed_raw)
            compile(fixed, "experiment.py", "exec")
            return fixed

    @staticmethod
    def _extract_python(text: str) -> str:
        text = (text or "").strip()
        if not text:
            return ""
        # Prefer fenced code content if present.
        m = re.search(r"```(?:python)?\\s*\\n([\\s\\S]*?)\\n```", text, flags=re.IGNORECASE)
        if m:
            return m.group(1).strip()
        # Otherwise, drop leading non-code lines commonly emitted by LLMs.
        lines = text.splitlines()
        starters = ("#!/", "#", "import ", "from ", "def ", "class ", "if ", "try:", "for ", "while ", '"""', "'''")
        start_idx = 0
        for i, ln in enumerate(lines):
            s = ln.lstrip()
            if s.startswith(starters) or re.match(r"[A-Za-z_][A-Za-z0-9_]*\\s*=", s):
                start_idx = i
                break
        return "\n".join(lines[start_idx:]).strip()
