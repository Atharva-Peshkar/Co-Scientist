from co_scientist.infra.ssh_executor import SSHExecutionError, SSHExecutor


class DummyClient:
    def __enter__(self):
        return object()

    def __exit__(self, exc_type, exc, tb):
        _ = (exc_type, exc, tb)
        return False


def test_run_retries_then_succeeds(monkeypatch):
    attempts = {"count": 0}

    def fake_run_once(self, client, command, hard_timeout_sec):
        _ = (self, client, command, hard_timeout_sec)
        attempts["count"] += 1
        if attempts["count"] == 1:
            raise SSHExecutionError("temporary failure", stdout="partial", stderr="boom")
        return "ok", "", 0

    monkeypatch.setattr(SSHExecutor, "_connect", lambda self: DummyClient())
    monkeypatch.setattr(SSHExecutor, "_run_once", fake_run_once)

    executor = SSHExecutor("127.0.0.1", "ubuntu", "/tmp/key", max_command_attempts=2)
    stdout, stderr, code = executor.run("echo ok", hard_timeout_sec=20)

    assert stdout == "ok"
    assert stderr == ""
    assert code == 0
    assert attempts["count"] == 2


def test_run_raises_with_reason_after_retry_exhaustion(monkeypatch):
    def fake_run_once(self, client, command, hard_timeout_sec):
        _ = (self, client, command, hard_timeout_sec)
        raise SSHExecutionError("still failing", stdout="partial-out", stderr="partial-err")

    monkeypatch.setattr(SSHExecutor, "_connect", lambda self: DummyClient())
    monkeypatch.setattr(SSHExecutor, "_run_once", fake_run_once)

    executor = SSHExecutor("127.0.0.1", "ubuntu", "/tmp/key", max_command_attempts=2)

    try:
        executor.run("echo no", hard_timeout_sec=20)
    except SSHExecutionError as exc:
        assert "2 attempts" in exc.reason
        assert exc.stdout == "partial-out"
        assert exc.stderr == "partial-err"
    else:
        raise AssertionError("Expected SSHExecutionError")
