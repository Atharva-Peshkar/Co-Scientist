from pathlib import Path

from co_scientist.agents.lab_manager import LabManagerAgent
from co_scientist.config import Settings
from co_scientist.models import Hypothesis


def test_lab_manager_uses_instance_context_without_launch_or_terminate(monkeypatch, tmp_path: Path):
    calls: dict[str, object] = {"upload": 0, "run": 0}

    class DummyAPI:
        def __init__(self, *args, **kwargs) -> None:
            raise AssertionError("LambdaAPIClient must not be constructed when LAMBDA_API_KEY is not set")

        def __getattr__(self, name: str):
            raise AssertionError(f"Unexpected API call: {name}")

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

    ctx_path = tmp_path / "instance.md"
    ctx_path.write_text(
        "\n".join(
            [
                "# Instance",
                "- **Instance ID:** `i-123`",
                "- **Public IP:** `1.2.3.4`",
                "- **SSH Key File:** `/tmp/fake.pem`",
                "",
            ]
        ),
        encoding="utf-8",
    )

    settings = Settings(LAMBDA_INSTANCE_CONTEXT_PATH=str(ctx_path), LAMBDA_SSH_KEY_PATH="/tmp/fake.pem")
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
    assert result.instance_id == "i-123"
    assert result.instance_ip == "1.2.3.4"
    assert result.metrics["aggregate_metrics"]["acc"] == 0.5
    assert calls["upload"] == 1
    assert calls["run"] == 1
