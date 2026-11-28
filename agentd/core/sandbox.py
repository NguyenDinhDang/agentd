"""Network-isolated Docker sandbox runner for risky shell tools (`--network none`)."""

from __future__ import annotations

import asyncio
import uuid
from pathlib import Path
from typing import Protocol

from pydantic import BaseModel


class SandboxResult(BaseModel):
    exit_code: int
    stdout: str
    stderr: str
    timed_out: bool = False
    container_name: str


class SandboxRunner(Protocol):
    async def run_shell(
        self,
        task_id: str,
        workspace_dir: Path,
        command: str,
    ) -> SandboxResult: ...

    async def kill_all_for_task(self, task_id: str) -> None: ...


class DockerSandboxRunner:
    """Executes shell commands inside an ephemeral Docker container with `--network none`."""

    def __init__(
        self,
        image: str = "alpine:3.20",
        timeout_seconds: float = 30.0,
        docker_binary: str = "docker",
    ) -> None:
        self.image = image
        self.timeout_seconds = timeout_seconds
        self.docker_binary = docker_binary
        self._active_containers: dict[str, set[str]] = {}

    @staticmethod
    def build_docker_args(
        docker_binary: str,
        container_name: str,
        workspace_dir: Path,
        image: str,
        command: str,
    ) -> list[str]:
        ws_host = str(workspace_dir.resolve())
        return [
            docker_binary,
            "run",
            "--rm",
            "--name",
            container_name,
            "--network",
            "none",
            "--cpus",
            "1.0",
            "--memory",
            "256m",
            "--pids-limit",
            "64",
            "--security-opt",
            "no-new-privileges",
            "-v",
            f"{ws_host}:/workspace:rw",
            "-w",
            "/workspace",
            image,
            "sh",
            "-c",
            command,
        ]

    async def run_shell(
        self,
        task_id: str,
        workspace_dir: Path,
        command: str,
    ) -> SandboxResult:
        workspace_dir.mkdir(parents=True, exist_ok=True)
        cname = f"agentd-sbx-{task_id[:8]}-{uuid.uuid4().hex[:8]}"
        self._active_containers.setdefault(task_id, set()).add(cname)

        args = self.build_docker_args(
            docker_binary=self.docker_binary,
            container_name=cname,
            workspace_dir=workspace_dir,
            image=self.image,
            command=command,
        )

        proc = await asyncio.create_subprocess_exec(
            *args,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        try:
            stdout_b, stderr_b = await asyncio.wait_for(
                proc.communicate(),
                timeout=self.timeout_seconds,
            )
            return SandboxResult(
                exit_code=int(proc.returncode or 0),
                stdout=stdout_b.decode("utf-8", errors="replace")[:8000],
                stderr=stderr_b.decode("utf-8", errors="replace")[:8000],
                timed_out=False,
                container_name=cname,
            )
        except TimeoutError:
            await self._force_remove_container(cname)
            proc.kill()
            await proc.communicate()
            return SandboxResult(
                exit_code=124,
                stdout="",
                stderr=f"Sandbox command timed out after {self.timeout_seconds}s.",
                timed_out=True,
                container_name=cname,
            )
        except asyncio.CancelledError:
            await self._force_remove_container(cname)
            proc.kill()
            await proc.communicate()
            raise
        finally:
            bucket = self._active_containers.get(task_id)
            if bucket is not None:
                bucket.discard(cname)

    async def kill_all_for_task(self, task_id: str) -> None:
        containers = list(self._active_containers.pop(task_id, set()))
        for cname in containers:
            await self._force_remove_container(cname)

    async def _force_remove_container(self, container_name: str) -> None:
        try:
            rm_proc = await asyncio.create_subprocess_exec(
                self.docker_binary,
                "rm",
                "-f",
                container_name,
                stdout=asyncio.subprocess.DEVNULL,
                stderr=asyncio.subprocess.DEVNULL,
            )
            await asyncio.wait_for(rm_proc.communicate(), timeout=5.0)
        except Exception:
            pass
