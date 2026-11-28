"""CLI entrypoint for `agentd` (daemon lifecycle management: start, stop, status)."""

from __future__ import annotations

import typer
from rich.console import Console

from agentd.cli.daemon_ctl import probe_daemon, start_daemon_process, stop_daemon_process
from agentd.config import get_settings

app = typer.Typer(
    name="agentd",
    help="Background multi-agent daemon manager.",
    no_args_is_help=True,
)
console = Console()


@app.command("start")
def start(
    foreground: bool = typer.Option(
        False,
        "--foreground",
        "-F",
        help="Run daemon in the foreground instead of backgrounding.",
    ),
) -> None:
    """Start the background agentd daemon."""
    settings = get_settings()
    ok, msg = start_daemon_process(settings, foreground=foreground)
    if ok:
        console.print(f"[green][OK][/green] {msg}")
    else:
        console.print(f"[red][ERROR][/red] {msg}")
        raise typer.Exit(code=1)


@app.command("stop")
def stop() -> None:
    """Stop the running agentd daemon."""
    settings = get_settings()
    ok, msg = stop_daemon_process(settings)
    if ok:
        console.print(f"[green][OK][/green] {msg}")
    else:
        console.print(f"[red][ERROR][/red] {msg}")
        raise typer.Exit(code=1)


@app.command("status")
def status() -> None:
    """Check health status of the agentd daemon."""
    settings = get_settings()
    info = probe_daemon(settings)
    if info is None:
        console.print(f"[yellow][OFFLINE][/yellow] Daemon is not running at {settings.base_api_url}.")
        raise typer.Exit(code=1)
    console.print(
        f"[green][ONLINE][/green] agentd v{info.get('version')} running at "
        f"{settings.base_api_url} (PID {info.get('pid')})."
    )


if __name__ == "__main__":
    app()
