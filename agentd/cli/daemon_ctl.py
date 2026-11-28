"""Daemon process lifecycle helpers (start, stop, status) for local CLI."""

from __future__ import annotations

import os
import signal
import subprocess
import sys
import time
from typing import Any

from agentd.cli.client import DaemonClientError, DaemonHTTPClient
from agentd.config import Settings
from agentd.daemon.server import run_daemon_server


def probe_daemon(settings: Settings) -> dict[str, Any] | None:
    client = DaemonHTTPClient(base_url=settings.base_api_url, timeout=1.5)
    try:
        return client.health()
    except DaemonClientError:
        return None


def start_daemon_process(settings: Settings, foreground: bool = False) -> tuple[bool, str]:
    existing = probe_daemon(settings)
    if existing is not None:
        return True, (
            f"agentd daemon is already running at {settings.base_api_url} "
            f"(PID {existing.get('pid')})."
        )

    if foreground:
        run_daemon_server(settings=settings)
        return True, "agentd daemon stopped."

    env = os.environ.copy()
    env["AGENTD_HOST"] = settings.host
    env["AGENTD_PORT"] = str(settings.port)
    env["AGENTD_DATA_DIR"] = str(settings.data_dir.resolve())
    env["AGENTD_LLM_PROVIDER"] = settings.llm_provider
    env["AGENTD_LLM_MODEL"] = settings.llm_model
    env["AGENTD_BROWSER_HEADLESS"] = str(settings.browser_headless).lower()
    env["AGENTD_BROWSER_HOLD_OPEN_SECONDS"] = str(settings.browser_hold_open_seconds)

    log_handle = settings.daemon_log_file.open("a", encoding="utf-8")
    creationflags = 0
    popen_kwargs: dict[str, Any] = {}
    if os.name == "nt":
        creationflags = (
            subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.DETACHED_PROCESS
        )
        popen_kwargs["creationflags"] = creationflags
    else:
        popen_kwargs["start_new_session"] = True

    proc = subprocess.Popen(
        [sys.executable, "-m", "agentd.daemon.server"],
        stdout=log_handle,
        stderr=subprocess.STDOUT,
        stdin=subprocess.DEVNULL,
        cwd=str(settings.data_dir.parent),
        env=env,
        **popen_kwargs,
    )
    log_handle.close()

    # Bounded readiness polling (max 40 steps * 0.2s = 8.0s timeout)
    max_attempts = 40
    for _ in range(max_attempts):
        time.sleep(0.2)
        info = probe_daemon(settings)
        if info is not None:
            return True, (
                f"Started agentd daemon at {settings.base_api_url} "
                f"(PID {info.get('pid', proc.pid)})."
            )
        if proc.poll() is not None:
            return False, (
                f"agentd daemon exited prematurely with code {proc.returncode}. "
                f"Check {settings.daemon_log_file}."
            )

    return False, (
        f"Timed out waiting for agentd daemon at {settings.base_api_url}. "
        f"Check {settings.daemon_log_file}."
    )


def stop_daemon_process(settings: Settings) -> tuple[bool, str]:
    client = DaemonHTTPClient(base_url=settings.base_api_url, timeout=2.0)
    info = probe_daemon(settings)
    if info is not None:
        try:
            client.shutdown()
        except DaemonClientError:
            pass

        # Bounded shutdown wait (max 25 steps * 0.2s = 5.0s)
        for _ in range(25):
            time.sleep(0.2)
            if probe_daemon(settings) is None:
                settings.pid_file.unlink(missing_ok=True)
                return True, f"Stopped agentd daemon (PID {info.get('pid')})."

    if settings.pid_file.exists():
        try:
            pid = int(settings.pid_file.read_text(encoding="utf-8").strip())
            os.kill(pid, signal.SIGTERM)
            settings.pid_file.unlink(missing_ok=True)
            return True, f"Terminated agentd daemon process (PID {pid})."
        except (ValueError, OSError):
            settings.pid_file.unlink(missing_ok=True)

    if info is None:
        return True, "agentd daemon is not running."
    return False, "Failed to stop agentd daemon cleanly."
