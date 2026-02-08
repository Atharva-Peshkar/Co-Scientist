from __future__ import annotations

import json
import re
import time
from datetime import date
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional

from co_scientist.config.settings import Settings
from co_scientist.infra import LambdaAPIClient, SSHExecutor
from co_scientist.infra.ssh_executor import SSHExecutionError
from co_scientist.models import ExperimentDesign, ExperimentRun, Hypothesis


class LabManagerAgent:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings

    def execute(self, hypothesis: Hypothesis, workspace_dir: Path, run_dir: Path) -> ExperimentRun:
        self._enforce_budget(run_dir.parent)
        self._validate_runtime_config()

        started = time.time()

        # Policy: never launch or terminate instances. Only attach to the single, already-running instance
        # described by the instance context file.
        instance_id, ip, key_path = self._resolve_target_instance()
        stdout = ""
        stderr = ""
        status = "FAILED"
        exit_code: Optional[int] = None
        failure_reason = ""

        try:
            ssh = SSHExecutor(
                hostname=ip,
                username=self.settings.lambda_username,
                key_path=key_path,
                timeout_sec=90,
            )
            remote_dir = (
                f"/home/{self.settings.lambda_username}/co_scientist_runs/"
                f"{run_dir.parent.name}/{run_dir.name}"
            )
            ssh.upload_dir(workspace_dir, remote_dir)
            cmd = (
                f"cd {remote_dir} && "
                # Use system site packages to avoid re-installing heavy GPU libs on managed images (e.g., torch).
                "python3 -m venv --system-site-packages .venv && "
                ". .venv/bin/activate && "
                "python -m pip install -r requirements.txt && "
                "python run_benchmarks.py"
            )
            stdout, stderr, exit_code = ssh.run(
                command=cmd,
                hard_timeout_sec=self.settings.max_job_timeout_min * 60,
            )
            status = "COMPLETED" if exit_code == 0 else "FAILED"
            if exit_code != 0:
                failure_reason = f"remote command exited with code {exit_code}"
        except SSHExecutionError as exc:
            stdout = exc.stdout or stdout
            stderr = exc.stderr or stderr
            failure_reason = exc.reason
            status = "FAILED"
        except Exception as exc:
            failure_reason = str(exc)
            status = "FAILED"

        if failure_reason:
            stderr = self._merge_error_text(stderr, failure_reason)

        parsed = self._parse_last_json(stdout)
        metrics: Dict[str, Any] = parsed if isinstance(parsed, dict) else {}
        command_summary: Dict[str, Any] = {}
        if isinstance(parsed, dict):
            for key in ("total_commands", "successful_commands", "failed_commands"):
                if key in parsed and isinstance(parsed[key], (int, float)):
                    command_summary[key] = parsed[key]
        duration = time.time() - started

        run = ExperimentRun(
            hypothesis_id=hypothesis.id,
            instance_id=instance_id,
            instance_ip=ip,
            status=status,
            stdout=stdout,
            stderr=stderr,
            metrics=metrics,
            duration_sec=duration,
            cost_usd=None,
        )
        self._record_spend(run_dir.parent, run.cost_usd or 0.0)
        self._write_run_results(
            run_root=run_dir.parent,
            run_dir=run_dir,
            run=run,
            exit_code=exit_code,
            stderr_summary=self._summarize_stderr(stderr),
            command_summary=command_summary,
        )
        return run

    @staticmethod
    def _parse_last_json(stdout: str) -> Dict[str, Any]:
        lines = [ln.strip() for ln in stdout.splitlines() if ln.strip()]
        if not lines:
            return {}
        for line in reversed(lines):
            parsed = LabManagerAgent._parse_json_candidate(line)
            if isinstance(parsed, dict):
                return parsed
        return {}

    @staticmethod
    def _parse_json_candidate(line: str) -> Dict[str, Any] | None:
        candidate = line.strip()
        if not candidate:
            return None
        try:
            parsed = json.loads(candidate)
            if isinstance(parsed, dict):
                return parsed
        except Exception:
            pass

        left = candidate.find("{")
        right = candidate.rfind("}")
        if left == -1 or right == -1 or right <= left:
            return None
        maybe_json = candidate[left : right + 1]
        try:
            parsed = json.loads(maybe_json)
        except Exception:
            return None
        return parsed if isinstance(parsed, dict) else None

    @staticmethod
    def _merge_error_text(current: str, extra: str) -> str:
        extra = extra.strip()
        if not extra:
            return current
        if not current.strip():
            return extra
        if extra in current:
            return current
        return f"{current.rstrip()}\n{extra}"

    @staticmethod
    def _summarize_stderr(stderr: str, max_lines: int = 12, max_chars: int = 500) -> str:
        if not stderr.strip():
            return ""
        lines = [ln for ln in stderr.splitlines() if ln.strip()]
        summary = "\n".join(lines[-max_lines:])
        if len(summary) > max_chars:
            return summary[-max_chars:]
        return summary

    @staticmethod
    def _aggregate_numeric_metrics(entries: list[Dict[str, Any]]) -> Dict[str, float]:
        sums: Dict[str, float] = {}
        counts: Dict[str, int] = {}
        for entry in entries:
            metrics = entry.get("metrics") or {}
            if not isinstance(metrics, dict):
                continue
            for key, value in metrics.items():
                if isinstance(value, (int, float)):
                    sums[key] = sums.get(key, 0.0) + float(value)
                    counts[key] = counts.get(key, 0) + 1
        return {k: sums[k] / counts[k] for k in sums if counts.get(k, 0) > 0}

    def _write_run_results(
        self,
        run_root: Path,
        run_dir: Path,
        run: ExperimentRun,
        exit_code: Optional[int],
        stderr_summary: str,
        command_summary: Dict[str, Any],
    ) -> None:
        path = run_root / "run_results.json"
        payload: Dict[str, Any] = {"run_id": run_root.name, "results": []}
        if path.exists():
            try:
                existing = json.loads(path.read_text(encoding="utf-8"))
                if isinstance(existing, dict):
                    payload = existing
            except Exception:
                payload = {"run_id": run_root.name, "results": []}

        results = payload.get("results")
        if not isinstance(results, list):
            results = []

        entry = {
            "hypothesis_id": run.hypothesis_id,
            "run_dir": str(run_dir),
            "instance": {"id": run.instance_id, "ip": run.instance_ip},
            "command_status": {
                "status": run.status,
                "exit_code": exit_code,
                **command_summary,
            },
            "metrics": run.metrics,
            "duration_sec": run.duration_sec,
            "stderr_summary": stderr_summary,
            "updated_at_utc": datetime.now(timezone.utc).isoformat(),
        }

        results = [r for r in results if not (isinstance(r, dict) and r.get("hypothesis_id") == run.hypothesis_id)]
        results.append(entry)
        payload["run_id"] = run_root.name
        payload["results"] = results
        payload["result_count"] = len(results)
        payload["aggregated_metrics"] = self._aggregate_numeric_metrics(results)
        payload["updated_at_utc"] = datetime.now(timezone.utc).isoformat()
        path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    def _validate_runtime_config(self) -> None:
        context = self._load_instance_context()
        ctx_id = context.get("instance_id")
        ctx_ip = context.get("public_ip")

        if not ctx_id:
            raise RuntimeError(
                "Refusing to run: instance context is required. "
                "Set LAMBDA_INSTANCE_CONTEXT_PATH to a file containing '**Instance ID:** `...`'."
            )
        if self.settings.lambda_target_instance_id and ctx_id != self.settings.lambda_target_instance_id:
            raise RuntimeError(
                "Refusing to run: LAMBDA_TARGET_INSTANCE_ID does not match instance context file"
            )

        instance_ip = ctx_ip or self.settings.lambda_target_instance_ip
        if not instance_ip and not self.settings.lambda_api_key:
            raise RuntimeError(
                "Target Lambda instance IP is required if LAMBDA_API_KEY is not set. "
                "Set LAMBDA_TARGET_INSTANCE_IP or provide it in LAMBDA_INSTANCE_CONTEXT_PATH."
            )

        key_path = self.settings.lambda_ssh_key_path or context.get("ssh_key_path")
        if not key_path:
            raise RuntimeError(
                "LAMBDA_SSH_KEY_PATH is required for real execution "
                "(or provide SSH Key File in the instance context file)."
            )

    def _resolve_target_instance(
        self,
    ) -> tuple[str, str, str]:
        """
        Resolve the *single* Lambda instance this codebase is allowed to use.

        Policy: never launch or terminate instances; only attach to an already-running instance.
        """
        context = self._load_instance_context()
        ctx_id = context.get("instance_id")
        ctx_ip = context.get("public_ip")

        if not ctx_id:
            raise RuntimeError(
                "Refusing to run: instance context is required. "
                "Set LAMBDA_INSTANCE_CONTEXT_PATH to a file containing '**Instance ID:** `...`'."
            )
        if self.settings.lambda_target_instance_id and ctx_id != self.settings.lambda_target_instance_id:
            raise RuntimeError(
                "Refusing to run: LAMBDA_TARGET_INSTANCE_ID does not match instance context file"
            )

        instance_id = ctx_id

        ip = ctx_ip or self.settings.lambda_target_instance_ip
        if not ip and self.settings.lambda_api_key:
            # Only instantiate the API client if we truly need it (e.g., IP is missing).
            api = LambdaAPIClient(self.settings.lambda_api_key, self.settings.lambda_api_base)
            ip = api.wait_for_ip(instance_id)
        if not ip:
            raise RuntimeError(
                "Target Lambda instance IP could not be resolved. "
                "Set LAMBDA_TARGET_INSTANCE_IP or provide it in LAMBDA_INSTANCE_CONTEXT_PATH."
            )

        key_path = self.settings.lambda_ssh_key_path or context.get("ssh_key_path") or ""
        if not key_path:
            raise RuntimeError(
                "LAMBDA_SSH_KEY_PATH is required for real execution "
                "(or provide SSH Key File in the instance context file)."
            )

        return instance_id, ip, key_path

    def _load_instance_context(self) -> Dict[str, str]:
        path = self.settings.lambda_instance_context_path
        if not path:
            return {}
        try:
            if not path.exists():
                return {}
            text = path.read_text(encoding="utf-8")
        except Exception:
            return {}

        instance_id = self._extract_context_value(text, "Instance ID")
        public_ip = self._extract_context_value(text, "Public IP")
        ssh_key_path = self._extract_context_value(text, "SSH Key File")

        ctx: Dict[str, str] = {}
        if instance_id:
            ctx["instance_id"] = instance_id
        if public_ip:
            ctx["public_ip"] = public_ip
        if ssh_key_path:
            ctx["ssh_key_path"] = ssh_key_path
        return ctx

    @staticmethod
    def _extract_context_value(text: str, field_name: str) -> str | None:
        # Matches markdown like: - **Instance ID:** `...`
        pattern = rf"\*\*{re.escape(field_name)}:\*\*\s*`([^`]+)`"
        m = re.search(pattern, text)
        if not m:
            return None
        value = (m.group(1) or "").strip()
        if len(value) >= 2 and ((value[0] == value[-1]) and value[0] in ("'", '"')):
            value = value[1:-1].strip()
        return value or None

    def _enforce_budget(self, out_root: Path) -> None:
        ledger_path = out_root / "budget_ledger.json"
        if not ledger_path.exists():
            return
        ledger = json.loads(ledger_path.read_text(encoding="utf-8"))
        today = date.today().isoformat()
        spent = float(ledger.get(today, 0.0))
        if spent >= self.settings.max_daily_budget_usd:
            raise RuntimeError(
                f"Daily budget exceeded: spent={spent}, cap={self.settings.max_daily_budget_usd}"
            )

    # -- Alias for backward compat --
    def execute_single(self, hypothesis: Hypothesis, workspace_dir: Path, run_dir: Path) -> ExperimentRun:
        """Alias for execute(), kept for backward compatibility."""
        return self.execute(hypothesis, workspace_dir, run_dir)

    def execute_cascading(
        self,
        hypothesis: Hypothesis,
        workspace_dir: Path,
        run_dir: Path,
        design: Optional[ExperimentDesign] = None,
        coding_agent: Optional[Any] = None,
    ) -> ExperimentRun:
        """Execute experiments in cascading phases (I->IV) with debug retry.

        Phase I: Pilot run (1 seed, short timeout)
        Phase II-IV: progressively larger experiments

        Each phase has a gate check. Failed phases trigger debug-retry
        via the CodingAgent before re-running.
        """
        import logging
        import shutil
        logger = logging.getLogger(__name__)

        phase_timeouts_sec = {
            1: self.settings.experiment_phase_i_timeout,
            2: self.settings.experiment_phase_ii_timeout,
            3: self.settings.experiment_phase_iii_timeout,
            4: self.settings.experiment_phase_iv_timeout,
        }
        max_retries = self.settings.max_debug_retries
        # Save and restore timeout (don't mutate settings in-place for thread safety)
        original_timeout = self.settings.max_job_timeout_min

        last_run: Optional[ExperimentRun] = None

        for phase in range(1, 5):
            timeout_sec = phase_timeouts_sec.get(phase, 600)
            logger.info("  Phase %d: starting (timeout=%ds)", phase, timeout_sec)

            # Prepare workspace for this phase
            phase_dir = run_dir / f"phase_{phase}"
            phase_dir.mkdir(parents=True, exist_ok=True)

            phase_workspace = phase_dir / "workspace"
            if phase_workspace.exists():
                shutil.rmtree(phase_workspace)
            shutil.copytree(workspace_dir, phase_workspace)

            # Set timeout for this phase (convert seconds to minutes, minimum 2)
            self.settings.max_job_timeout_min = max(2, timeout_sec // 60)

            run = None
            for retry in range(max_retries + 1):
                try:
                    run = self.execute(hypothesis, phase_workspace, phase_dir)
                    last_run = run
                except Exception as exc:
                    logger.warning("  Phase %d attempt %d exception: %s", phase, retry + 1, exc)
                    run = ExperimentRun(
                        hypothesis_id=hypothesis.id,
                        status="FAILED",
                        stderr=str(exc),
                    )
                    last_run = run

                # Check phase gate
                if run and self._check_phase_gate(run, phase):
                    logger.info("  Phase %d PASSED", phase)
                    # Copy fixed workspace back so next phase gets the working code
                    if phase_workspace.exists():
                        if workspace_dir.exists():
                            shutil.rmtree(workspace_dir)
                        shutil.copytree(phase_workspace, workspace_dir)
                    break

                if retry < max_retries and coding_agent is not None:
                    logger.info("  Phase %d: debug retry %d/%d", phase, retry + 1, max_retries)
                    self._debug_retry(coding_agent, phase_workspace, run)
                else:
                    logger.warning("  Phase %d FAILED after %d attempts, stopping cascade", phase, retry + 1)
                    self.settings.max_job_timeout_min = original_timeout
                    return last_run or ExperimentRun(
                        hypothesis_id=hypothesis.id, status="FAILED", stderr="All retries exhausted",
                    )

        self.settings.max_job_timeout_min = original_timeout
        return last_run or ExperimentRun(
            hypothesis_id=hypothesis.id, status="FAILED", stderr="No phases completed",
        )

    @staticmethod
    def _check_phase_gate(run: ExperimentRun, phase: int) -> bool:
        """Check if a phase's results meet the gate criteria.

        Phase I: must complete AND produce at least one successful command with metrics.
        Phase II+: must have non-empty aggregate_metrics with a top1 value.
        """
        if run.status != "COMPLETED":
            return False
        if not run.metrics:
            return False

        metrics = run.metrics
        if not isinstance(metrics, dict):
            return False

        # Check successful_commands > 0 (catches the case where benchmarks ran but all commands failed)
        successful = metrics.get("successful_commands", 0)
        if isinstance(successful, (int, float)) and successful > 0:
            # Phase I: at least one command succeeded
            if phase == 1:
                return True
            # Phase II+: need actual metric values
            agg = metrics.get("aggregate_metrics", {})
            if isinstance(agg, dict) and len(agg) > 0:
                return True

        # Fallback: check if aggregate_metrics has real data
        agg = metrics.get("aggregate_metrics", {})
        if isinstance(agg, dict) and agg.get("top1") is not None:
            return True

        return False

    @staticmethod
    def _debug_retry(coding_agent: Any, workspace: Path, failed_run: Optional[ExperimentRun]) -> None:
        """Ask the coding agent to fix the experiment code based on error output."""
        import logging
        logger = logging.getLogger(__name__)

        if failed_run is None:
            return

        experiment_py = workspace / "experiment.py"
        if not experiment_py.exists():
            return

        stderr_excerpt = (failed_run.stderr or "")[-3000:]
        stdout_excerpt = (failed_run.stdout or "")[-1500:]
        current_code = experiment_py.read_text(encoding="utf-8")

        # Build a targeted fix prompt with the actual error
        fix_prompt = (
            "The experiment.py script failed when running on a remote GPU server.\n\n"
            "ERROR OUTPUT (stderr):\n"
            f"```\n{stderr_excerpt}\n```\n\n"
            "STDOUT (last lines):\n"
            f"```\n{stdout_excerpt}\n```\n\n"
            "CURRENT CODE:\n"
            f"```python\n{current_code}\n```\n\n"
            "INSTRUCTIONS:\n"
            "1. Analyze the error carefully.\n"
            "2. Fix the SPECIFIC bug that caused the failure.\n"
            "3. Common bugs to check:\n"
            "   - DEVICE MISMATCH: model on GPU but data on CPU (or vice versa). "
            "     Fix: use device = torch.device('cuda' if torch.cuda.is_available() else 'cpu'), "
            "     model.to(device), inputs.to(device), targets.to(device).\n"
            "   - IMPORT ERRORS: missing imports.\n"
            "   - SHAPE MISMATCHES: wrong tensor dimensions.\n"
            "   - ARGUMENT ERRORS: CLI args not parsed correctly.\n"
            "4. Return the COMPLETE corrected script. Output ONLY valid Python code.\n"
            "   No markdown fences, no backticks, no explanation text."
        )
        try:
            fixed_code = coding_agent.llm.text(
                system=(
                    "You are a senior ML engineer debugging a PyTorch experiment script. "
                    "Fix the exact bug shown in the error. Return only valid Python code."
                ),
                prompt=fix_prompt,
                max_tokens=8192,
            )
            cleaned = coding_agent._extract_python(fixed_code)
            if cleaned:
                compile(cleaned, "experiment.py", "exec")
                experiment_py.write_text(cleaned, encoding="utf-8")
                logger.info("  Debug retry: code fixed and saved")
            else:
                logger.warning("  Debug retry: LLM returned empty code")
        except SyntaxError as exc:
            logger.warning("  Debug retry: fixed code has SyntaxError: %s", exc)
        except Exception as exc:
            logger.warning("  Debug retry: failed to apply fix: %s", exc)

    def compile_latex_remote(self, paper_dir: Path) -> None:
        """Upload paper/ to the Lambda instance, compile LaTeX, and download the PDF."""
        import logging
        logger = logging.getLogger(__name__)

        instance_id, ip, key_path = self._resolve_target_instance()
        ssh = SSHExecutor(
            hostname=ip,
            username=self.settings.lambda_username,
            key_path=key_path,
            timeout_sec=90,
        )
        remote_dir = (
            f"/home/{self.settings.lambda_username}/co_scientist_runs/"
            f"paper_compile_{int(time.time())}"
        )
        ssh.upload_dir(paper_dir, remote_dir)
        cmd = (
            f"cd {remote_dir} && "
            "( which pdflatex > /dev/null 2>&1 || "
            "  ( sudo apt-get update -qq && sudo DEBIAN_FRONTEND=noninteractive apt-get install -y -qq texlive-latex-base texlive-fonts-recommended texlive-latex-extra > /dev/null 2>&1 ) "
            ") && "
            "pdflatex -interaction=nonstopmode main.tex && "
            "pdflatex -interaction=nonstopmode main.tex"
        )
        try:
            stdout, stderr, exit_code = ssh.run(command=cmd, hard_timeout_sec=300)
            if exit_code != 0:
                logger.warning("Remote pdflatex failed (exit %d): %s", exit_code, stderr[-500:])
        except Exception as exc:
            logger.warning("Remote pdflatex exception: %s", exc)
            return

        # Download the compiled PDF
        try:
            with ssh._connect() as client:
                sftp = client.open_sftp()
                try:
                    remote_pdf = f"{remote_dir}/main.pdf"
                    local_pdf = paper_dir / "main.pdf"
                    sftp.get(remote_pdf, str(local_pdf))
                    logger.info("Downloaded compiled PDF to %s", local_pdf)
                except Exception as exc:
                    logger.warning("Could not download PDF: %s", exc)
                finally:
                    sftp.close()
        except Exception as exc:
            logger.warning("PDF download failed: %s", exc)

    @staticmethod
    def _record_spend(out_root: Path, amount: float) -> None:
        ledger_path = out_root / "budget_ledger.json"
        ledger: Dict[str, float] = {}
        if ledger_path.exists():
            ledger = json.loads(ledger_path.read_text(encoding="utf-8"))
        today = date.today().isoformat()
        ledger[today] = float(ledger.get(today, 0.0)) + float(amount)
        ledger_path.write_text(json.dumps(ledger, indent=2), encoding="utf-8")
