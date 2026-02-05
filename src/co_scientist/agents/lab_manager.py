from __future__ import annotations

import json
import time
from datetime import date
from pathlib import Path
from typing import Dict

from co_scientist.config.settings import Settings
from co_scientist.infra import LambdaAPIClient, SSHExecutor
from co_scientist.models import ExperimentRun, Hypothesis


class LabManagerAgent:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings

    def execute(self, hypothesis: Hypothesis, workspace_dir: Path, run_dir: Path) -> ExperimentRun:
        self._enforce_budget(run_dir.parent)

        if not self.settings.lambda_api_key:
            raise RuntimeError("LAMBDA_API_KEY is required for real execution")
        if not self.settings.lambda_ssh_key_name:
            raise RuntimeError("LAMBDA_SSH_KEY_NAME is required")
        if not self.settings.lambda_ssh_key_path:
            raise RuntimeError("LAMBDA_SSH_KEY_PATH is required")

        api = LambdaAPIClient(self.settings.lambda_api_key, self.settings.lambda_api_base)
        launch = api.launch_instance(
            instance_type=self.settings.lambda_instance_type,
            region=self.settings.lambda_region,
            ssh_key_names=[self.settings.lambda_ssh_key_name],
        )
        instance_id = str(launch["instance_id"])

        started = time.time()
        ip = None
        stdout = ""
        stderr = ""
        status = "FAILED"

        try:
            ip = api.wait_for_ip(instance_id)
            ssh = SSHExecutor(
                hostname=ip,
                username=self.settings.lambda_username,
                key_path=self.settings.lambda_ssh_key_path,
                timeout_sec=90,
            )
            remote_dir = f"/home/{self.settings.lambda_username}/co_scientist_run"
            ssh.upload_dir(workspace_dir, remote_dir)
            cmd = (
                f"cd {remote_dir} && "
                "python3 -m venv .venv && "
                "source .venv/bin/activate && "
                "pip install -r requirements.txt && "
                "python experiment.py"
            )
            stdout, stderr, code = ssh.run(
                command=cmd,
                hard_timeout_sec=self.settings.max_job_timeout_min * 60,
            )
            status = "COMPLETED" if code == 0 else "FAILED"
        finally:
            api.terminate_instance(instance_id)

        metrics = self._parse_last_json(stdout)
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
        return run

    @staticmethod
    def _parse_last_json(stdout: str) -> Dict[str, float]:
        lines = [ln.strip() for ln in stdout.splitlines() if ln.strip()]
        if not lines:
            return {}
        try:
            obj = json.loads(lines[-1])
            if isinstance(obj, dict):
                return obj
        except Exception:
            return {}
        return {}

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
