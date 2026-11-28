"""CLI entrypoint for `agents` (pure client talking to the agentd daemon API)."""

from __future__ import annotations

import json
import time
from typing import Callable

import typer
from rich.console import Console
from rich.markup import escape
from rich.panel import Panel
from rich.table import Table
from rich.tree import Tree

from agentd.cli.client import DaemonClientError, DaemonHTTPClient
from agentd.cli.daemon_ctl import start_daemon_process, stop_daemon_process
from agentd.config import get_settings
from agentd.schemas.agent import AgentTreeNode
from agentd.schemas.event import EventResponse
from agentd.schemas.task import TaskStatus

app = typer.Typer(
    name="agents",
    help="Client CLI for submitting, inspecting, approving, and controlling agentd tasks.",
    no_args_is_help=True,
)
console = Console()

TERMINAL_TASK_STATUSES = {
    TaskStatus.COMPLETED,
    TaskStatus.FAILED,
    TaskStatus.CANCELLED,
}

STATUS_COLORS: dict[str, str] = {
    "queued": "cyan",
    "running": "yellow",
    "waiting_approval": "magenta",
    "completed": "green",
    "failed": "red",
    "cancelled": "dim",
}

EVENT_COLORS: dict[str, str] = {
    "task_status": "cyan",
    "agent_status": "blue",
    "llm_call": "green",
    "tool_call": "yellow",
    "checkpoint": "dim cyan",
    "recovery": "bold magenta",
    "approval_requested": "bold magenta",
    "approval_granted": "bold green",
    "task_killed": "bold red",
    "budget_exceeded": "bold red",
    "error": "red",
    "system": "white",
}

AGENT_STATUS_COLORS: dict[str, str] = {
    "initializing": "cyan",
    "active": "yellow",
    "completed": "green",
    "failed": "red",
    "cancelled": "dim",
}


def default_client_factory() -> DaemonHTTPClient:
    settings = get_settings()
    return DaemonHTTPClient(base_url=settings.base_api_url)


_client_factory: Callable[[], DaemonHTTPClient] = default_client_factory


def _render_event_line(ev: EventResponse) -> str:
    ts = ev.created_at.strftime("%H:%M:%S")
    color = EVENT_COLORS.get(ev.event_type.value, "white")
    agent_tag = f" agent={ev.agent_id[:8]}" if ev.agent_id else ""
    run_tag = f"run={ev.run_id[:8]}"
    details = json.dumps(ev.payload, ensure_ascii=False)
    return (
        f"[dim]{ts}[/dim] #{ev.id:03d} [{color}]{ev.event_type.value:<18}[/{color}] "
        f"[dim]({run_tag}{agent_tag})[/dim] {escape(details)}"
    )


@app.command("start")
def start_cmd(
    foreground: bool = typer.Option(False, "--foreground", "-F", help="Run daemon in foreground."),
) -> None:
    """Start the background agentd daemon."""
    ok, msg = start_daemon_process(get_settings(), foreground=foreground)
    if ok:
        console.print(f"[green][OK][/green] {msg}")
    else:
        console.print(f"[red][ERROR][/red] {msg}")
        raise typer.Exit(code=1)


@app.command("stop")
def stop_cmd() -> None:
    """Stop the background agentd daemon."""
    ok, msg = stop_daemon_process(get_settings())
    if ok:
        console.print(f"[green][OK][/green] {msg}")
    else:
        console.print(f"[red][ERROR][/red] {msg}")
        raise typer.Exit(code=1)


@app.command("submit")
def submit_cmd(
    goal: str = typer.Argument(..., help="Task goal for the supervisor agent."),
    budget: int | None = typer.Option(
        None,
        "--budget",
        "-b",
        help="Optional token budget override for this task.",
    ),
) -> None:
    """Submit a new task to the agentd daemon."""
    client = _client_factory()
    try:
        task = client.submit_task(goal=goal, token_budget=budget)
    except DaemonClientError as exc:
        console.print(f"[red][ERROR][/red] {exc}")
        raise typer.Exit(code=1) from exc

    console.print(
        Panel.fit(
            f"[bold]Task ID:[/bold] {task.id}\n"
            f"[bold]Run ID:[/bold]  {task.run_id}\n"
            f"[bold]Status:[/bold]  [cyan]{task.status.value}[/cyan]\n"
            f"[bold]Budget:[/bold]  {task.token_budget} tokens\n"
            f"[bold]Goal:[/bold]    {escape(task.goal)}",
            title="Task Submitted",
            border_style="green",
        )
    )


@app.command("ls")
def ls_cmd(
    limit: int = typer.Option(20, "--limit", "-n", min=1, max=200, help="Max tasks to display."),
) -> None:
    """List submitted tasks and their status."""
    client = _client_factory()
    try:
        tasks = client.list_tasks(limit=limit)
    except DaemonClientError as exc:
        console.print(f"[red][ERROR][/red] {exc}")
        raise typer.Exit(code=1) from exc

    if not tasks:
        console.print("[dim]No tasks found.[/dim]")
        return

    table = Table(title="agentd Tasks")
    table.add_column("ID", style="bold", no_wrap=True)
    table.add_column("Status", no_wrap=True)
    table.add_column("Tokens", justify="right", no_wrap=True)
    table.add_column("Created (UTC)", no_wrap=True)
    table.add_column("Goal / Result")

    for t in tasks:
        color = STATUS_COLORS.get(t.status.value, "white")
        goal_short = t.goal if len(t.goal) <= 56 else t.goal[:53] + "..."
        subtext = ""
        if t.result_summary:
            summary_short = (
                t.result_summary
                if len(t.result_summary) <= 56
                else t.result_summary[:53] + "..."
            )
            subtext = f"\n[dim]-> {escape(summary_short)}[/dim]"
        elif t.error_message:
            err_short = (
                t.error_message
                if len(t.error_message) <= 56
                else t.error_message[:53] + "..."
            )
            subtext = f"\n[red]-> {escape(err_short)}[/red]"

        status_cell = f"[{color}]{t.status.value}[/{color}]"
        if t.resume_count > 0:
            status_cell += f" [magenta](r{t.resume_count})[/magenta]"

        table.add_row(
            t.id[:8],
            status_cell,
            f"{t.total_tokens}/{t.token_budget}",
            t.created_at.strftime("%Y-%m-%d %H:%M:%S"),
            f"{escape(goal_short)}{subtext}",
        )

    console.print(table)


def _populate_rich_tree(branch: Tree, node: AgentTreeNode) -> None:
    st_color = AGENT_STATUS_COLORS.get(node.status.value, "white")
    header = (
        f"[bold]\\[{escape(node.role)}][/bold] {escape(node.id[:8])} "
        f"[{st_color}]{escape(node.status.value)}[/{st_color}] "
        f"[dim](depth={node.depth}, steps={node.steps_taken}, tokens={node.tokens_used})[/dim]"
    )
    details: list[str] = [header]
    if node.goal:
        goal_short = node.goal if len(node.goal) <= 90 else node.goal[:87] + "..."
        details.append(f"[dim]goal:[/dim] {escape(goal_short)}")
    if node.summary:
        sum_short = node.summary if len(node.summary) <= 100 else node.summary[:97] + "..."
        details.append(f"[dim]summary:[/dim] {escape(sum_short)}")
    if node.artifacts:
        details.append(f"[dim]artifacts:[/dim] {len(node.artifacts)} file(s)")

    child_branch = branch.add("\n".join(details))
    for child in node.children:
        _populate_rich_tree(child_branch, child)


@app.command("tree")
def tree_cmd(
    task_id: str = typer.Argument(..., help="Full task UUID or unique short prefix."),
) -> None:
    """Display the hierarchical agent execution tree for a task."""
    client = _client_factory()
    try:
        tree_resp = client.get_task_tree(task_id=task_id)
    except DaemonClientError as exc:
        console.print(f"[red][ERROR][/red] {exc}")
        raise typer.Exit(code=1) from exc

    t = tree_resp.task
    t_color = STATUS_COLORS.get(t.status.value, "white")
    root_label = (
        f"[bold]Task {t.id[:8]}[/bold] [{t_color}]{t.status.value}[/{t_color}] "
        f"| tokens={t.total_tokens}/{t.token_budget} "
        f"| agents={tree_resp.total_agents} "
        f"| max_depth={tree_resp.max_depth_reached}"
    )
    rich_tree = Tree(root_label)
    if not tree_resp.roots:
        rich_tree.add("[dim]No agents spawned yet.[/dim]")
    else:
        for root_node in tree_resp.roots:
            _populate_rich_tree(rich_tree, root_node)

    console.print(rich_tree)


@app.command("logs")
def logs_cmd(
    task_id: str = typer.Argument(..., help="Full task UUID or unique short prefix."),
    follow: bool = typer.Option(False, "--follow", "-f", help="Stream events until task finishes."),
    run_id: str | None = typer.Option(
        None,
        "--run-id",
        "-r",
        help="Filter events by specific run_id or prefix.",
    ),
    event_type: str | None = typer.Option(
        None,
        "--type",
        "-t",
        help="Filter events by event_type (e.g. llm_call, tool_call, recovery, approval_requested).",
    ),
    timeout: float = typer.Option(
        30.0,
        "--timeout",
        min=1.0,
        max=300.0,
        help="Max seconds to follow logs when -f is enabled.",
    ),
) -> None:
    """View structured event logs for a task."""
    client = _client_factory()
    after_id = 0
    deadline = time.monotonic() + timeout
    max_polls = max(1, int(timeout / 0.25) + 5)
    printed_header = False
    notified_approval = False

    try:
        for _ in range(max_polls):
            task, events = client.get_task_logs(
                task_id=task_id,
                after_id=after_id,
                run_id=run_id,
                event_type=event_type,
            )
            if not printed_header:
                resume_note = f", resumes={task.resume_count}" if task.resume_count else ""
                console.print(
                    f"[bold]Logs for task[/bold] {task.id} "
                    f"(run={task.run_id[:8]}, status={task.status.value}{resume_note})"
                )
                printed_header = True
            for ev in events:
                console.print(_render_event_line(ev))
                after_id = max(after_id, ev.id)

            if task.status == TaskStatus.WAITING_APPROVAL and not notified_approval:
                console.print(
                    f"[bold magenta][WAITING APPROVAL][/bold magenta] "
                    f"Run `agents approve {task.id[:8]}` to authorize or `agents kill {task.id[:8]}` to cancel."
                )
                notified_approval = True
            elif task.status != TaskStatus.WAITING_APPROVAL:
                notified_approval = False

            if not follow or task.status in TERMINAL_TASK_STATUSES:
                if task.result_summary:
                    console.print(f"[green][RESULT][/green] {escape(task.result_summary)}")
                elif task.error_message:
                    console.print(f"[red][FAILED][/red] {escape(task.error_message)}")
                return

            if time.monotonic() >= deadline:
                console.print("[yellow][TIMEOUT][/yellow] Stopped following logs (task still active).")
                return

            time.sleep(0.25)
    except DaemonClientError as exc:
        console.print(f"[red][ERROR][/red] {exc}")
        raise typer.Exit(code=1) from exc


@app.command("approve")
def approve_cmd(
    task_id: str = typer.Argument(..., help="Full task UUID or unique short prefix to approve."),
) -> None:
    """Approve pending gated action(s) (`waiting_approval`) for a task."""
    client = _client_factory()
    try:
        approvals = client.list_approvals(task_id=task_id)
        pending = [a for a in approvals if a.status.value == "pending"]
        task = client.approve_task(task_id=task_id)
    except DaemonClientError as exc:
        console.print(f"[red][ERROR][/red] {exc}")
        raise typer.Exit(code=1) from exc

    tools_summary = ", ".join(f"{a.tool_name} ({a.reason[:80]})" for a in pending) or "resumed"
    console.print(
        Panel.fit(
            f"[bold]Task ID:[/bold]  {task.id}\n"
            f"[bold]Status:[/bold]   [green]{task.status.value}[/green]\n"
            f"[bold]Approved:[/bold] {escape(tools_summary)}",
            title="Approval Granted",
            border_style="green",
        )
    )


@app.command("kill")
def kill_cmd(
    task_id: str = typer.Argument(..., help="Full task UUID or unique short prefix to kill."),
    reason: str = typer.Option(
        "Killed by operator via CLI",
        "--reason",
        "-m",
        help="Cancellation reason recorded in event log.",
    ),
) -> None:
    """Immediately cancel a task, its entire sub-agent tree, and any active sandboxes/browsers."""
    client = _client_factory()
    try:
        task = client.kill_task(task_id=task_id, reason=reason)
    except DaemonClientError as exc:
        console.print(f"[red][ERROR][/red] {exc}")
        raise typer.Exit(code=1) from exc

    console.print(
        Panel.fit(
            f"[bold]Task ID:[/bold] {task.id}\n"
            f"[bold]Status:[/bold]  [red]{task.status.value}[/red]\n"
            f"[bold]Reason:[/bold]  {escape(reason)}",
            title="Task Killed",
            border_style="red",
        )
    )


@app.command("watch")
def watch_cmd(
    task_id: str | None = typer.Argument(
        None,
        help="Optional task UUID or short prefix (defaults to most recent task).",
    ),
    ascii_mode: bool = typer.Option(
        False,
        "--ascii",
        help="Use 7-bit ASCII characters and disable ANSI colors.",
    ),
    no_color: bool = typer.Option(
        False,
        "--no-color",
        help="Disable ANSI/Rich colors for monochrome terminals.",
    ),
) -> None:
    """Open the real-time read-only Textual dashboard for a running task."""
    from agentd.cli.tui.app import AgentWatchApp
    from agentd.cli.tui.stream_client import DaemonWatchStreamClient

    settings = get_settings()
    stream_client = DaemonWatchStreamClient(
        base_url=settings.base_api_url,
        task_id=task_id,
    )
    explicit_ascii = True if (ascii_mode or no_color) else None
    tui_app = AgentWatchApp(
        stream_client=stream_client,
        ascii_only=explicit_ascii,
    )
    tui_app.run()


if __name__ == "__main__":
    app()
