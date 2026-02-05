from __future__ import annotations

import posixpath
import stat
import time
from pathlib import Path
from typing import Tuple

import paramiko


class SSHExecutor:
    def __init__(self, hostname: str, username: str, key_path: str, timeout_sec: int = 60) -> None:
        self.hostname = hostname
        self.username = username
        self.key_path = key_path
        self.timeout_sec = timeout_sec

    def _connect(self) -> paramiko.SSHClient:
        key = paramiko.RSAKey.from_private_key_file(self.key_path)
        client = paramiko.SSHClient()
        client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
        start = time.time()
        while True:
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
                if time.time() - start > self.timeout_sec * 4:
                    raise TimeoutError(f"SSH connection failed: {exc}") from exc
                time.sleep(5)

    def run(self, command: str, hard_timeout_sec: int) -> Tuple[str, str, int]:
        with self._connect() as client:
            stdin, stdout, stderr = client.exec_command(command, timeout=hard_timeout_sec)
            _ = stdin
            out = stdout.read().decode("utf-8", errors="replace")
            err = stderr.read().decode("utf-8", errors="replace")
            code = stdout.channel.recv_exit_status()
            return out, err, code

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
