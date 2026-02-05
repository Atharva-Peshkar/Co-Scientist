from __future__ import annotations

import posixpath
import socket
import stat
import time
from pathlib import Path
from typing import Tuple

import paramiko


class SSHExecutionError(RuntimeError):
    def __init__(self, reason: str, stdout: str = "", stderr: str = "", exit_code: int | None = None) -> None:
        super().__init__(reason)
        self.reason = reason
        self.stdout = stdout
        self.stderr = stderr
        self.exit_code = exit_code


class SSHExecutor:
    def __init__(
        self,
        hostname: str,
        username: str,
        key_path: str,
        timeout_sec: int = 60,
        max_connect_attempts: int = 6,
        max_command_attempts: int = 3,
    ) -> None:
        self.hostname = hostname
        self.username = username
        self.key_path = key_path
        self.timeout_sec = timeout_sec
        self.max_connect_attempts = max_connect_attempts
        self.max_command_attempts = max_command_attempts

    def _connect(self) -> paramiko.SSHClient:
        try:
            key = paramiko.RSAKey.from_private_key_file(self.key_path)
        except Exception as exc:
            raise SSHExecutionError(f"Failed to load SSH key {self.key_path}: {exc}") from exc

        last_error: Exception | None = None
        for attempt in range(1, self.max_connect_attempts + 1):
            client = paramiko.SSHClient()
            client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
            try:
                client.connect(
                    hostname=self.hostname,
                    username=self.username,
                    pkey=key,
                    look_for_keys=False,
                    allow_agent=False,
                    timeout=self.timeout_sec,
                )
                return client
            except Exception as exc:
                last_error = exc
                client.close()
                if attempt >= self.max_connect_attempts:
                    break
                time.sleep(min(5 * attempt, 12))
        raise SSHExecutionError(
            f"SSH connection failed after {self.max_connect_attempts} attempts: {last_error or 'unknown error'}"
        ) from last_error

    def run(self, command: str, hard_timeout_sec: int) -> Tuple[str, str, int]:
        last_error: Exception | None = None
        last_stdout = ""
        last_stderr = ""

        for attempt in range(1, self.max_command_attempts + 1):
            try:
                with self._connect() as client:
                    out, err, code = self._run_once(client, command, hard_timeout_sec)
                    return out, err, code
            except SSHExecutionError as exc:
                last_error = exc
                last_stdout = exc.stdout
                last_stderr = exc.stderr
                if attempt >= self.max_command_attempts:
                    break
                time.sleep(min(4 * attempt, 10))
            except (paramiko.SSHException, OSError, TimeoutError) as exc:
                last_error = exc
                if attempt >= self.max_command_attempts:
                    break
                time.sleep(min(4 * attempt, 10))

        reason = f"Command failed after {self.max_command_attempts} attempts"
        if last_error is not None:
            reason = f"{reason}: {last_error}"
        raise SSHExecutionError(reason=reason, stdout=last_stdout, stderr=last_stderr) from last_error

    def _run_once(self, client: paramiko.SSHClient, command: str, hard_timeout_sec: int) -> Tuple[str, str, int]:
        try:
            stdin, stdout, stderr = client.exec_command(command, timeout=self.timeout_sec)
            _ = stdin
        except Exception as exc:
            raise SSHExecutionError(f"exec_command failed: {exc}") from exc

        channel = stdout.channel
        out_chunks: list[str] = []
        err_chunks: list[str] = []
        started = time.monotonic()

        while True:
            try:
                while channel.recv_ready():
                    out_chunks.append(channel.recv(8192).decode("utf-8", errors="replace"))
                while channel.recv_stderr_ready():
                    err_chunks.append(channel.recv_stderr(8192).decode("utf-8", errors="replace"))
            except (socket.timeout, paramiko.SSHException, OSError) as exc:
                raise SSHExecutionError(
                    reason=f"stream read failed: {exc}",
                    stdout="".join(out_chunks),
                    stderr="".join(err_chunks),
                ) from exc

            if channel.exit_status_ready():
                while channel.recv_ready():
                    out_chunks.append(channel.recv(8192).decode("utf-8", errors="replace"))
                while channel.recv_stderr_ready():
                    err_chunks.append(channel.recv_stderr(8192).decode("utf-8", errors="replace"))
                break

            if time.monotonic() - started > hard_timeout_sec:
                channel.close()
                raise SSHExecutionError(
                    reason=f"command timed out after {hard_timeout_sec}s",
                    stdout="".join(out_chunks),
                    stderr="".join(err_chunks),
                )
            time.sleep(0.1)

        code = channel.recv_exit_status()
        return "".join(out_chunks), "".join(err_chunks), int(code)

    def upload_dir(self, local_dir: Path, remote_dir: str) -> None:
        with self._connect() as client:
            sftp = client.open_sftp()
            try:
                self._mkdir_p(sftp, remote_dir)
                for path in local_dir.rglob("*"):
                    rel = path.relative_to(local_dir).as_posix()
                    remote_path = posixpath.join(remote_dir, rel)
                    if path.is_dir():
                        self._mkdir_p(sftp, remote_path)
                    else:
                        self._mkdir_p(sftp, posixpath.dirname(remote_path))
                        sftp.put(str(path), remote_path)
            finally:
                sftp.close()

    def _mkdir_p(self, sftp: paramiko.SFTPClient, remote_directory: str) -> None:
        if remote_directory in ("", "/"):
            return
        dirs = remote_directory.split("/")
        path = ""
        for d in dirs:
            if not d:
                continue
            path += "/" + d
            try:
                st = sftp.stat(path)
                if not stat.S_ISDIR(st.st_mode):
                    raise RuntimeError(f"Remote path exists and is not dir: {path}")
            except OSError:
                sftp.mkdir(path)
