from __future__ import annotations

import json
import logging
import re
import subprocess
import textwrap
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml

from co_scientist.llm.providers import LLMProvider, ToolDef
from co_scientist.memory import ContextMemory
from co_scientist.models import ExperimentDesign, ExperimentPlan, Hypothesis

logger = logging.getLogger(__name__)

ALLOWED_TASKS = ["cifar10", "cifar100", "svhn", "stl10", "fashion_mnist", "synthetic"]
ALLOWED_BASELINES = ["candidate", "small_cnn", "resnet18_small", "mobilenetv2_tiny"]


def _format_constraints(constraints: Dict[str, Any]) -> str:
    if not constraints:
        return "None"
    if "text" in constraints and len(constraints) == 1:
        return str(constraints["text"])
    return "\n".join(f"- {k}: {v}" for k, v in constraints.items()) or "None"


class CodingAgent:
    def __init__(
        self,
        llm: LLMProvider,
        tools: Optional[List[ToolDef]] = None,
        memory: Optional[ContextMemory] = None,
    ) -> None:
        self.llm = llm
        self.tools = tools or []
        self.memory = memory

    def build_experiment_plan(self, hypothesis: Hypothesis, constraints: Optional[Dict[str, Any]] = None) -> ExperimentPlan:
        constraints_text = _format_constraints(constraints or {})
        data = self.llm.json(
            system="You design benchmark experiment plans.",
            prompt=(
                f"Hypothesis:\n{hypothesis.title}\n{hypothesis.description}\n{hypothesis.proposal}\n\n"
                f"Constraints:\n{constraints_text}\n\n"
                "Return benchmark_tasks, baselines, seeds, metrics, command_matrix as JSON.\n"
                "IMPORTANT:\n"
                "- command_matrix must only run experiment.py (no other files).\n"
                "- Choose benchmark_tasks ONLY from: " + ", ".join(ALLOWED_TASKS) + "\n"
                "- Choose baselines ONLY from: " + ", ".join(ALLOWED_BASELINES) + "\n"
                "- Include at least one baseline (candidate) and at least one comparator baseline.\n"
                "- Respect all constraints above (e.g. parameter budget, dataset restrictions)."
            ),
            tools=self.tools if self.tools else None,
            schema_hint={
                "benchmark_tasks": ALLOWED_TASKS,
                "baselines": ALLOWED_BASELINES,
                "seeds": [1, 2, 3],
                "metrics": ["string"],
                "command_matrix": ["python experiment.py"],
            },
        )
        commands = ["python experiment.py"]
        tasks = [str(x).strip().lower() for x in data.get("benchmark_tasks", []) if str(x).strip()]
        tasks = [t for t in tasks if t in ALLOWED_TASKS]
        if not tasks:
            tasks = ["cifar10"]
        baselines = [str(x).strip().lower() for x in data.get("baselines", []) if str(x).strip()]
        baselines = [b for b in baselines if b in ALLOWED_BASELINES]
        if "candidate" not in baselines:
            baselines.insert(0, "candidate")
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

    def build_from_design(
        self,
        design: ExperimentDesign,
        hypothesis: Hypothesis,
        constraints: Optional[Dict[str, Any]] = None,
    ) -> ExperimentPlan:
        """Build an ExperimentPlan from an ExperimentDesign (from experiment_designer)."""
        # Normalize baselines against ALLOWED_BASELINES with fuzzy matching
        baselines = []
        for b in design.baselines:
            normalized = _normalize_baseline_name(b)
            if normalized and normalized not in baselines:
                baselines.append(normalized)
        if "candidate" not in baselines:
            baselines.insert(0, "candidate")
        if len(set(baselines)) < 2:
            baselines.append("small_cnn")

        tasks = [t for t in design.datasets if t in ALLOWED_TASKS]
        if not tasks:
            tasks = ["cifar10"]

        return ExperimentPlan(
            hypothesis_id=hypothesis.id,
            benchmark_tasks=tasks,
            baselines=baselines,
            seeds=design.seeds or [1, 2, 3],
            metrics=design.metrics or ["top1", "params", "macs", "latency_cpu"],
            command_matrix=["python experiment.py"],
        )

    def pilot_run(self, workspace: Path, seed: int = 1) -> Dict[str, Any]:
        """Run a quick pilot on synthetic data to validate the experiment code compiles and runs."""
        experiment_py = workspace / "experiment.py"
        if not experiment_py.exists():
            return {"status": "FAILED", "error": "experiment.py not found"}

        try:
            proc = subprocess.run(
                ["python", str(experiment_py), "--task", "synthetic", "--baseline", "candidate", "--seed", str(seed)],
                capture_output=True,
                text=True,
                timeout=120,
                cwd=str(workspace),
            )
            metrics = {}
            for line in reversed(proc.stdout.splitlines()):
                line = line.strip()
                if line:
                    try:
                        metrics = json.loads(line)
                        break
                    except Exception:
                        pass

            return {
                "status": "COMPLETED" if proc.returncode == 0 else "FAILED",
                "exit_code": proc.returncode,
                "metrics": metrics,
                "stdout": proc.stdout[-2000:],
                "stderr": proc.stderr[-2000:],
            }
        except subprocess.TimeoutExpired:
            return {"status": "FAILED", "error": "Pilot run timed out (120s)"}
        except Exception as exc:
            return {"status": "FAILED", "error": str(exc)}

    def write_workspace(self, plan: ExperimentPlan, hypothesis: Hypothesis, run_dir: Path, constraints: Optional[Dict[str, Any]] = None) -> Path:
        work = run_dir / "workspace"
        work.mkdir(parents=True, exist_ok=True)

        constraints_text = _format_constraints(constraints or {})
        prompt = (
            f"Hypothesis title: {hypothesis.title}\n"
            f"Hypothesis description: {hypothesis.description}\n"
            f"Proposal: {hypothesis.proposal}\n"
            f"Constraints: {constraints_text}\n"
            f"Benchmark tasks: {plan.benchmark_tasks}\n"
            f"Baselines: {plan.baselines}\n"
            f"Metrics: {plan.metrics}\n\n"
            "Write a single, self-contained Python script named experiment.py.\n"
            "Hard requirements:\n"
            "- Output ONLY valid Python code. No markdown. No backticks. No explanation text.\n"
            "- Must run in a clean virtualenv with only packages from requirements.txt.\n"
            "- Must accept a --seed integer arg (default 0) and use it to seed RNGs.\n"
            "- Must accept --task string arg. Supported tasks: " + ", ".join(ALLOWED_TASKS) + ".\n"
            "- Must accept --baseline string arg.\n"
            "\n"
            "CRITICAL: The script MUST implement ALL of these baselines: " + ", ".join(plan.baselines) + ".\n"
            "The get_model() function MUST handle EVERY baseline from the list above. Do NOT raise ValueError for any of them.\n"
            "Baseline definitions:\n"
            "  - candidate: the novel architecture proposed in the hypothesis (implement the actual model from the proposal).\n"
            "  - small_cnn: a simple 3-layer Conv2d+ReLU+MaxPool network ending in AdaptiveAvgPool2d+Linear.\n"
            "  - resnet18_small: a ResNet-18 with reduced channel widths [16,32,64,128] (build from scratch with BasicBlock).\n"
            "  - mobilenetv2_tiny: use torchvision.models.mobilenet_v2(num_classes=N, width_mult=0.25).\n"
            "\n"
            "CRITICAL GPU/DEVICE HANDLING:\n"
            "- Set device = torch.device('cuda' if torch.cuda.is_available() else 'cpu').\n"
            "- Move model to device: model = model.to(device).\n"
            "- Move EVERY batch of data to device: inputs, targets = inputs.to(device), targets.to(device).\n"
            "- This applies to BOTH training AND evaluation loops.\n"
            "- For latency measurement, explicitly move model to CPU first: model_cpu = model.to('cpu').\n"
            "\n"
            "- For each --task, download the corresponding torchvision dataset. Map task names:\n"
            "  cifar10->CIFAR10, cifar100->CIFAR100, svhn->SVHN, stl10->STL10, fashion_mnist->FashionMNIST, synthetic->random tensors.\n"
            "- Adjust num_classes per dataset (cifar10/svhn/stl10/fashion_mnist=10, cifar100=100, synthetic=10).\n"
            "- FORBIDDEN: simulated / fabricated metrics. Every reported metric must be computed from real model outputs.\n"
            "- CRITICAL OUTPUT FORMAT: The VERY LAST line printed to stdout MUST be a SINGLE JSON object containing ALL metrics.\n"
            "  Use EXACTLY these keys: top1 (float, test accuracy 0-1), params (int, total parameters), macs (int, multiply-accumulate ops), latency_cpu (float, seconds).\n"
            "  Example last line: print(json.dumps({'top1': 0.72, 'params': 150000, 'macs': 45000000, 'latency_cpu': 0.003}))\n"
            "  Do NOT print intermediate JSON objects during training. Only print the final metrics JSON at the very end.\n"
            "- Compute params as sum(p.numel() for p in model.parameters()).\n"
            "- Compute latency_cpu: move model to CPU, run 10 forward passes with a (1,C,H,W) tensor, average the time.\n"
            "- Keep runtime short (target < 2 minutes per run); use a small epoch count (3-5) and data subset if needed.\n"
            "- Respect all constraints listed above.\n"
            "- MUST include 'if __name__ == \"__main__\": main()' at the bottom of the script.\n"
        )
        experiment_code = self._generate_compliant_experiment(prompt, plan)

        (work / "experiment.py").write_text(experiment_code, encoding="utf-8")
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

        # Check for simulated/fabricated metrics (fixed regex — was double-escaped)
        if re.search(r"\bsimulat(?:e|ed|ion)\b", lowered):
            if "torch.cuda" not in lowered:  # Allow "simulate" only if it's not about fake metrics
                issues.append("Contains 'simulate'/'simulated' wording (looks like fabricated metrics).")
        if any(token in lowered for token in ("fake metric", "fabricated", "placeholder metrics")):
            issues.append("Contains wording that suggests fabricated/placeholder metrics.")

        # Check for required CLI flags
        for flag in ("--seed", "--task", "--baseline"):
            if flag not in code:
                issues.append(f"Missing required CLI flag {flag}.")

        # Check argparse adds all three arguments
        if "add_argument" in code:
            for arg in ("seed", "task", "baseline"):
                pattern = rf"add_argument\s*\(\s*['\"]--{arg}['\"]"
                if not re.search(pattern, code):
                    issues.append(f"argparse must add '--{arg}' argument via add_argument('--{arg}', ...).")

        # Check JSON output
        if "json.dumps" not in code and "json.dump" not in code:
            issues.append("Must print metrics via json.dumps(...) on the final stdout line.")

        # Check torchvision usage for relevant tasks
        tasks = [str(t).strip().lower() for t in (plan.benchmark_tasks or [])]
        if any("cifar10" == t for t in tasks):
            if "cifar10" not in lowered or "torchvision" not in lowered:
                issues.append("Plan includes task=cifar10, but script does not reference torchvision/CIFAR10.")

        # Check all baselines are referenced
        for bl in (plan.baselines or []):
            bl_lower = bl.strip().lower()
            if bl_lower not in lowered:
                issues.append(f"Baseline '{bl}' from the experiment plan is not referenced in the script.")
            reject_pattern = rf'raise\s+\w*error\s*\([^)]*{re.escape(bl_lower)}[^)]*not\s+supported'
            if re.search(reject_pattern, lowered):
                issues.append(f"Script appears to reject baseline '{bl}' with a raised error.")

        # Check for overly restrictive baseline handling
        if re.search(r"if\s+baseline\s*!=\s*[\"']\w+[\"']\s*:\s*\n\s*raise", code):
            issues.append(
                "Script uses 'if baseline != ...: raise' which rejects other baselines. "
                "Use if/elif branches for each baseline instead."
            )

        # Check top1 metric output
        if "top1" not in lowered:
            issues.append(
                "Script must output a 'top1' key in the final JSON metrics. "
                "Use: print(json.dumps({'top1': test_acc, 'params': ..., 'macs': ..., 'latency_cpu': ...}))"
            )

        # Check __main__ guard
        if not re.search(r'__name__.*__main__', code):
            issues.append(
                "Missing 'if __name__ == \"__main__\":' guard. "
                "The script must call main() at the bottom with: if __name__ == \"__main__\": main()"
            )

        # CRITICAL: Check device handling to prevent CPU/GPU mismatch
        if "torch" in lowered:
            has_device_def = bool(re.search(r"device\s*=\s*torch\.device", code))
            has_to_device_data = bool(re.search(r"\.to\s*\(\s*device\s*\)", code))
            has_model_to = bool(re.search(r"model.*\.to\s*\(\s*device\s*\)|\.to\s*\(\s*device\s*\).*model", code, re.IGNORECASE))

            if not has_device_def:
                issues.append(
                    "DEVICE BUG: Must define device = torch.device('cuda' if torch.cuda.is_available() else 'cpu'). "
                    "Without this, model and data will be on different devices and crash on GPU."
                )
            elif not has_to_device_data:
                issues.append(
                    "DEVICE BUG: Must move data to device with .to(device) in training/eval loops. "
                    "E.g.: inputs, targets = inputs.to(device), targets.to(device)"
                )

        return issues

    def _generate_compliant_experiment(self, prompt: str, plan: ExperimentPlan) -> str:
        system = (
            "You are a senior ML engineer who writes production-quality PyTorch experiment scripts. "
            "Return only valid Python code. No markdown fences. No explanations."
        )
        # IMPORTANT: Do NOT pass tools here — code generation should be pure text,
        # not agentic search. Tools cause the LLM to waste rounds on web searches.
        # Use a large token budget because experiment scripts are typically 200-400 lines.
        raw = self.llm.text(system=system, prompt=prompt, max_tokens=8192)
        code = self._extract_python(raw)
        last_issues: list[str] = []
        last_syntax_error: str = ""
        for attempt in range(8):
            try:
                compile(code, "experiment.py", "exec")
            except SyntaxError as exc:
                last_syntax_error = str(exc)
                logger.warning("Attempt %d: SyntaxError: %s", attempt + 1, exc)
                fix_prompt = (
                    "The following experiment.py content has a SyntaxError. "
                    "Return a corrected full script. Output ONLY valid Python code. "
                    "No markdown fences, no backticks, no explanation.\n\n"
                    f"SyntaxError: {exc}\n\n"
                    "Broken script:\n"
                    f"{code}\n"
                )
                raw = self.llm.text(system=system, prompt=fix_prompt, max_tokens=8192)
                code = self._extract_python(raw)
                continue

            issues = self._validate_experiment_code(code, plan)
            if not issues:
                logger.info("Experiment code passed validation on attempt %d", attempt + 1)
                return code
            last_issues = issues
            logger.warning("Attempt %d: %d validation issues: %s", attempt + 1, len(issues), issues)
            fix_prompt = (
                "Your previous experiment.py was TRUNCATED or violated hard requirements.\n\n"
                "Violations:\n- "
                + "\n- ".join(issues)
                + "\n\nReturn the COMPLETE corrected experiment.py. Make sure the script is NOT cut off.\n"
                "The script MUST end with:\n"
                "    print(json.dumps({'top1': ..., 'params': ..., 'macs': ..., 'latency_cpu': ...}))\n\n"
                "if __name__ == '__main__':\n"
                "    main()\n\n"
                "Output ONLY valid Python code. No markdown, no backticks, no explanation.\n\n"
                "REMINDER - Critical patterns that MUST appear:\n"
                "1. device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')\n"
                "2. model = model.to(device)\n"
                "3. inputs, targets = inputs.to(device), targets.to(device)  # in EVERY loop\n"
                "4. parser.add_argument('--seed', ...), parser.add_argument('--task', ...), parser.add_argument('--baseline', ...)\n"
                "5. print(json.dumps({'top1': ..., 'params': ..., 'macs': ..., 'latency_cpu': ...}))  # LAST line of output\n"
                "6. if __name__ == '__main__': main()  # MUST be the last line\n\n"
                "Previous script (may be truncated):\n"
                f"{code}\n"
            )
            raw = self.llm.text(system=system, prompt=fix_prompt, max_tokens=8192)
            code = self._extract_python(raw)

        reason = last_issues if last_issues else [f"SyntaxError: {last_syntax_error}"]
        raise RuntimeError(f"Failed to generate a compliant experiment.py after 8 attempts: {reason}")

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
        m = re.search(r"```(?:python)?\s*\n([\s\S]*?)\n```", text, flags=re.IGNORECASE)
        if m:
            return m.group(1).strip()
        lines = text.splitlines()
        starters = ("#!/", "#", "import ", "from ", "def ", "class ", "if ", "try:", "for ", "while ", '"""', "'''")
        start_idx = 0
        for i, ln in enumerate(lines):
            s = ln.lstrip()
            if s.startswith(starters) or re.match(r"[A-Za-z_][A-Za-z0-9_]*\s*=", s):
                start_idx = i
                break
        return "\n".join(lines[start_idx:]).strip()


def _normalize_baseline_name(name: str) -> str | None:
    """Fuzzy-match an LLM-returned baseline name to ALLOWED_BASELINES."""
    name = name.strip().lower()
    if name in ALLOWED_BASELINES:
        return name
    # Common LLM variants
    mappings = {
        "small_cnn_baseline": "small_cnn",
        "smallcnn": "small_cnn",
        "cnn_small": "small_cnn",
        "resnet18": "resnet18_small",
        "resnet_18_small": "resnet18_small",
        "mobilenetv2": "mobilenetv2_tiny",
        "mobilenet_v2_tiny": "mobilenetv2_tiny",
        "mobilenet": "mobilenetv2_tiny",
    }
    if name in mappings:
        return mappings[name]
    # Substring match
    for allowed in ALLOWED_BASELINES:
        if allowed in name or name in allowed:
            return allowed
    return None
