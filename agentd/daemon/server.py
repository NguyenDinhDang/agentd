"""Programmatic Uvicorn entrypoint for the agentd background daemon."""

from __future__ import annotations

import asyncio
import os

import uvicorn

from agentd.config import Settings, get_settings
from agentd.daemon.app import create_app


async def serve_daemon(settings: Settings | None = None) -> None:
    cfg = settings or get_settings()
    app = create_app(settings=cfg)

    config = uvicorn.Config(
        app=app,
        host=cfg.host,
        port=cfg.port,
        log_level="info",
        access_log=False,
    )
    server = uvicorn.Server(config)

    def _trigger_exit() -> None:
        server.should_exit = True

    app.state.runtime.shutdown_callback = _trigger_exit

    pid_path = cfg.pid_file
    pid_path.write_text(str(os.getpid()), encoding="utf-8")
    try:
        await server.serve()
    finally:
        if pid_path.exists():
            try:
                recorded = pid_path.read_text(encoding="utf-8").strip()
                if recorded == str(os.getpid()):
                    pid_path.unlink(missing_ok=True)
            except OSError:
                pass


def run_daemon_server(settings: Settings | None = None) -> None:
    asyncio.run(serve_daemon(settings=settings))


if __name__ == "__main__":
    run_daemon_server()
