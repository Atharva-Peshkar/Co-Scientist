from __future__ import annotations

import json
import time
from datetime import date
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional

from co_scientist.config.settings import Settings
from co_scientist.infra import LambdaAPIClient, SSHExecutor
from co_scientist.infra.ssh_executor import SSHExecutionError
from co_scientist.models import ExperimentRun, Hypothesis


class LabManagerAgent:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings

    def execute(self, hypothesis: Hypothesis, workspace_dir: Path, run_dir: Path) -> ExperimentRun:
        self._enforce_budget(run_dir.parent)
        self._validate_runtime_config()

        started = time.time()
        api: Optional[LambdaAPIClient] = None

        instance_id: Optional[str] = None
        ip: Optional[str] = None
        stdout = ""
        stderr = ""
        status = "FAILED"
        exit_code: Optional[int] = None
        failure_reason = ""
        launched_instance = False

        try:
            if self.settings.lambda_host:
                ip = self.settings.lambda_host
                instance_id = self.settings.lambda_existing_instance_id
            elif self.settings.lambda_existing_instance_id:
                api = LambdaAPIClient(self.settings.lambda_api_key or "", self.settings.lambda_api_base)
                instance_id = self.settings.lambda_existing_instance_id
                info = api.get_instance(instance_id)
                ip = str(info.get("ip") or "").strip() or None
                if not ip:
                    raise RuntimeError(f"Existing instance has no public IP: {instance_id}")
            else:
                api = LambdaAPIClient(self.settings.lambda_api_key or "", self.settings.lambda_api_base)
                launch = api.launch_instance(
                    instance_type=self.settings.lambda_instance_type,
                    region=self.settings.lambda_region,
                    ssh_key_names=[self.settings.lambda_ssh_key_name or ""],
                )
                instance_id = str(launch["instance_id"])
                launched_instance = True
                ip = api.wait_for_ip(instance_id)

            ssh = SSHExecutor(
                hostname=ip or "",
                username=self.settings.lambda_username,
                key_path=self.settings.lambda_ssh_key_path or "",
                timeout_sec=90,
            )
            remote_dir = (
                f"/home/{self.settings.lambda_username}/co_scientist_runs/"
                f"{run_dir.parent.name}/{hypothesis.id}"
            )
            ssh.upload_dir(workspace_dir, remote_dir)
            cmd = (
                f"cd {remote_dir} && "
                "python3 -m venv .venv && "
                "source .venv/bin/activate && "
                "pip install -r requirements.txt && "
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
        finally:
            should_terminate = launched_instance or bool(self.settings.lambda_terminate_existing_instance)
            if should_terminate and instance_id and api is not None:
                terminated = api.safe_terminate_instance(instance_id)
                if not terminated:
                    stderr = self._merge_error_text(stderr, "Instance termination failed")

        if failure_reason:
            stderr = self._merge_error_text(stderr, failure_reason)

        parsed = self._parse_last_json(stdout)
        metrics = parsed
        command_summary: Dict[str, Any] = {}
        if isinstance(parsed, dict):
            aggregate_metrics = parsed.get("aggregate_metrics")
            if isinstance(aggregate_metrics, dict):
                metrics = aggregate_metrics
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
        if not self.settings.lambda_ssh_key_path:
            raise RuntimeError("LAMBDA_SSH_KEY_PATH is required")
        # Existing host mode: SSH directly, optional instance termination requires API key + instance id.
        if self.settings.lambda_host:
            if self.settings.lambda_terminate_existing_instance:
                if not self.settings.lambda_api_key:
                    raise RuntimeError("LAMBDA_API_KEY is required to terminate an existing instance")
                if not self.settings.lambda_existing_instance_id:
                    raise RuntimeError("LAMBDA_EXISTING_INSTANCE_ID is required to terminate an existing instance")
            return

        # Existing instance mode (API lookup for IP).
        if self.settings.lambda_existing_instance_id:
            if not self.settings.lambda_api_key:
                raise RuntimeError("LAMBDA_API_KEY is required to look up an existing instance")
            return

        # Launch mode (default): requires API and SSH key registration.
        if not self.settings.lambda_api_key:
            raise RuntimeError("LAMBDA_API_KEY is required for real execution")
        if not self.settings.lambda_ssh_key_name:
            raise RuntimeError("LAMBDA_SSH_KEY_NAME is required")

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

    @staticmethod
    def _record_spend(out_root: Path, amount: float) -> None:
        ledger_path = out_root / "budget_ledger.json"
        ledger: Dict[str, float] = {}
        if ledger_path.exists():
            ledger = json.loads(ledger_path.read_text(encoding="utf-8"))
        today = date.today().isoformat()
        ledger[today] = float(ledger.get(today, 0.0)) + float(amount)
        ledger_path.write_text(json.dumps(ledger, indent=2), encoding="utf-8")
