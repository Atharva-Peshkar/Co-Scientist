from pathlib import Path

from co_scientist.agents.lab_manager import LabManagerAgent
from co_scientist.config import Settings
from co_scientist.models import Hypothesis


def test_lab_manager_uses_existing_host_without_launch(monkeypatch, tmp_path: Path):
    calls: dict[str, object] = {"upload": 0, "run": 0}

    class DummyAPI:
        def __init__(self, *args, **kwargs) -> None:
            _ = (args, kwargs)

        def launch_instance(self, *args, **kwargs):
            raise AssertionError("launch_instance must not be called when LAMBDA_HOST is set")

        def wait_for_ip(self, *args, **kwargs):
            raise AssertionError("wait_for_ip must not be called when LAMBDA_HOST is set")

        def safe_terminate_instance(self, *args, **kwargs):
            raise AssertionError("terminate must not be called for an existing host by default")

        def get_instance(self, *args, **kwargs):
            raise AssertionError("get_instance must not be called when LAMBDA_HOST is set")

    class DummySSH:
        def __init__(self, hostname: str, username: str, key_path: str, timeout_sec: int = 60) -> None:
            _ = (username, key_path, timeout_sec)
            calls["hostname"] = hostname

        def upload_dir(self, local_dir: Path, remote_dir: str) -> None:
            _ = (local_dir, remote_dir)
            calls["upload"] = int(calls["upload"]) + 1

        def run(self, command: str, hard_timeout_sec: int):
            _ = (command, hard_timeout_sec)
            calls["run"] = int(calls["run"]) + 1
            stdout = (
                "starting benchmarks\n"
                '{"aggregate_metrics": {"acc": 0.5}, "total_commands": 1, "successful_commands": 1, "failed_commands": 0}\n'
            )
            return stdout, "", 0

    monkeypatch.setattr("co_scientist.agents.lab_manager.LambdaAPIClient", DummyAPI)
    monkeypatch.setattr("co_scientist.agents.lab_manager.SSHExecutor", DummySSH)

    settings = Settings(LAMBDA_HOST="1.2.3.4", LAMBDA_SSH_KEY_PATH="/tmp/fake.pem")
    agent = LabManagerAgent(settings)

    run_root = tmp_path / "run_20260205_120000"
    run_root.mkdir(parents=True, exist_ok=True)
    run_dir = run_root / "h_1"
    run_dir.mkdir(parents=True, exist_ok=True)

    workspace = tmp_path / "workspace"
    workspace.mkdir(parents=True, exist_ok=True)

    h = Hypothesis(title="h", description="d", rationale="r", proposal="p")
    result = agent.execute(hypothesis=h, workspace_dir=workspace, run_dir=run_dir)

    assert result.status == "COMPLETED"
    assert result.instance_ip == "1.2.3.4"
    assert result.metrics["acc"] == 0.5
    assert calls["upload"] == 1
    assert calls["run"] == 1
