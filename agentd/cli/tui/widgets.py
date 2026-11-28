"""6 dashboard region renderers and two-step confirmation modal for `agents watch`."""

from __future__ import annotations

import json
from datetime import datetime, timezone

from rich.markup import escape
from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical
from textual.screen import ModalScreen
from textual.widgets import Button, Static

from agentd.cli.tui.state import WatchState
from agentd.schemas.agent import AgentStatus, AgentTreeNode
from agentd.schemas.watch import TaskStage

STAGE_ORDER = [
    TaskStage.PLANNING,
    TaskStage.DELEGATING,
    TaskStage.WORKING,
    TaskStage.REVIEWING,
    TaskStage.DONE,
]


def _progress_bar(current: int, total: int, width: int = 10, ascii_only: bool = False) -> str:
    safe_total = max(1, total)
    clamped = max(0, min(current, safe_total))
    filled = int(round((clamped / safe_total) * width))
    if ascii_only:
        return "[" + ("#" * filled) + ("-" * (width - filled)) + "]"
    return "[" + ("█" * filled) + ("░" * (width - filled)) + "]"


def render_stage_header(state: WatchState, ascii_only: bool = False, narrow: bool = False) -> str:
    active_stage = state.compute_stage()
    task_id_short = state.task.id[:8] if state.task else "--------"
    task_status = state.task.status.value.upper() if state.task else "INIT"

    parts: list[str] = []
    for st in STAGE_ORDER:
        label = st.value[:4] if narrow else st.value
        if st == active_stage:
            if ascii_only:
                parts.append(f"[{label.upper()}*]")
            else:
                parts.append(f"[bold black on cyan] {label.upper()} [/bold black on cyan]")
        else:
            if ascii_only:
                parts.append(label)
            else:
                parts.append(f"[dim]{label}[/dim]")

    sep = " > " if not narrow else ">"
    bar = sep.join(parts)
    if ascii_only:
        return f"TASK {task_id_short} ({task_status}) | {bar}"
    return f"[bold]Task {escape(task_id_short)}[/bold] \\[{escape(task_status)}]  |  {bar}"


def render_agent_tree(state: WatchState, ascii_only: bool = False, narrow: bool = False) -> str:
    if not state.roots:
        return "Waiting for agents..." if ascii_only else "[dim]Waiting for agents...[/dim]"

    lines: list[str] = []
    bar_width = 6 if narrow else 10

    def _visit(node: AgentTreeNode, prefix: str, is_last: bool, is_root: bool) -> None:
        if is_root:
            connector = ""
            child_prefix = ""
        else:
            if ascii_only:
                connector = "\\-- " if is_last else "+-- "
                child_prefix = prefix + ("    " if is_last else "|   ")
            else:
                connector = "└── " if is_last else "├── "
                child_prefix = prefix + ("    " if is_last else "│   ")

        model_short = node.model or "default"
        if narrow and len(model_short) > 14:
            model_short = model_short[-14:]

        pbar = _progress_bar(node.steps_taken, node.max_steps, width=bar_width, ascii_only=ascii_only)
        tok_str = f"{node.tokens_used:,}"

        if ascii_only:
            card_line = (
                f"{prefix}{connector}[{node.role}] ({model_short}) "
                f"{node.status.value.upper()} | {tok_str} tok | "
                f"{pbar} {node.steps_taken}/{node.max_steps}"
            )
            lines.append(card_line)
        else:
            color = state.agent_color(node.id)
            st_style = {
                AgentStatus.ACTIVE: "bold yellow",
                AgentStatus.COMPLETED: "bold green",
                AgentStatus.FAILED: "bold red",
                AgentStatus.CANCELLED: "dim",
                AgentStatus.INITIALIZING: "cyan",
            }.get(node.status, "white")
            card_line = (
                f"{prefix}{connector}[bold {color}]\\[{escape(node.role)}][/bold {color}] "
                f"[dim]({escape(model_short)})[/dim] "
                f"[{st_style}]{escape(node.status.value.upper())}[/{st_style}] "
                f"| {tok_str} tok | {escape(pbar)} {node.steps_taken}/{node.max_steps}"
            )
            lines.append(card_line)

        for idx, child in enumerate(node.children):
            _visit(child, child_prefix, idx == len(node.children) - 1, False)

    for r_idx, root in enumerate(state.roots):
        _visit(root, "", r_idx == len(state.roots) - 1, True)

    return "\n".join(lines)


def render_log_tail(state: WatchState, ascii_only: bool = False, narrow: bool = False) -> str:
    filt = state.selected_agent_filter
    filter_label = f"agent={filt[:8]}" if filt else "ALL"
    events = state.filtered_events()[-120:]

    header = (
        f"--- LOG TAIL (Filter: {filter_label}) ---"
        if ascii_only
        else f"[bold]Log Tail[/bold] [dim](Filter: {escape(filter_label)} | press 'f' to cycle)[/dim]"
    )
    if not events:
        empty = "No events matching filter." if ascii_only else "[dim]No events matching filter.[/dim]"
        return f"{header}\n{empty}"

    max_detail = 42 if narrow else 95
    rows: list[str] = [header]
    for ev in events:
        ts = ev.created_at.strftime("%H:%M:%S")
        ag_node = state.agents_by_id.get(ev.agent_id or "")
        ag_tag = f"{ag_node.role[:4]}:{ev.agent_id[:4]}" if (ag_node and ev.agent_id) else (ev.agent_id[:6] if ev.agent_id else "sys")
        raw_detail = json.dumps(ev.payload, ensure_ascii=False)
        if len(raw_detail) > max_detail:
            raw_detail = raw_detail[: max_detail - 3] + "..."

        if ascii_only:
            rows.append(f"{ts} [{ag_tag:<9}] {ev.event_type.value:<16} {raw_detail}")
        else:
            col = state.agent_color(ev.agent_id)
            rows.append(
                f"[dim]{ts}[/dim] [{col}]\\[{escape(ag_tag):<9}][/{col}] "
                f"[bold]{escape(ev.event_type.value):<16}[/bold] {escape(raw_detail)}"
            )
    return "\n".join(rows)


def render_swimlanes(state: WatchState, ascii_only: bool = False, lane_width: int = 28) -> str:
    title = (
        "--- TIMELINE SWIMLANES ---"
        if ascii_only
        else "[bold]Timeline Swimlanes[/bold]"
    )
    if not state.agent_order:
        return f"{title}\n" + ("No agent activity yet." if ascii_only else "[dim]No agent activity yet.[/dim]")

    t0, t1 = state.timeline_bounds()
    span = max(0.001, (t1 - t0).total_seconds())
    now = datetime.now(timezone.utc)

    lines: list[str] = [f"{title} (0.0s -> +{span:.1f}s)"]
    for aid in state.agent_order[:25]:
        node = state.agents_by_id.get(aid)
        if node is None:
            continue
        start_dt = node.created_at or t0
        end_dt = node.finished_at or (t1 if state.compute_stage() == TaskStage.DONE else now)
        s_ratio = max(0.0, min(1.0, (start_dt - t0).total_seconds() / span))
        e_ratio = max(s_ratio, min(1.0, (end_dt - t0).total_seconds() / span))

        s_col = min(lane_width - 1, int(s_ratio * lane_width))
        e_col = max(s_col + 1, min(lane_width, int(round(e_ratio * lane_width))))

        fill_ch = "=" if ascii_only else "═"
        head_ch = ">" if node.finished_at is None else "|"
        track = (" " * s_col) + (fill_ch * max(0, e_col - s_col - 1)) + head_ch
        track = track.ljust(lane_width)
        label = f"{node.role[:8]:<8} {node.id[:4]}"

        if ascii_only:
            lines.append(f"{label} |{track}|")
        else:
            col = state.agent_color(aid)
            lines.append(f"[{col}]{escape(label)}[/{col}] │[{col}]{escape(track)}[/{col}]│")

    if len(state.agent_order) > 25:
        extra = len(state.agent_order) - 25
        lines.append(f"... +{extra} more agents")
    return "\n".join(lines)


def render_reviewer_panel(state: WatchState, ascii_only: bool = False) -> str:
    stats = state.compute_reviewer_stats()
    title = "--- REVIEWER PANEL ---" if ascii_only else "[bold]Reviewer Panel[/bold]"
    lines: list[str] = [
        title,
        f"Calls: {stats.invocations}  |  Tokens: {stats.total_tokens:,}",
    ]
    if not stats.conclusions:
        lines.append("No reviewer verdicts recorded." if ascii_only else "[dim]No reviewer verdicts recorded.[/dim]")
    else:
        lines.append("Recent Conclusions:")
        for item in stats.conclusions:
            short = item if len(item) <= 110 else item[:107] + "..."
            lines.append(f"- {short}" if ascii_only else f"• {escape(short)}")
    return "\n".join(lines)


def render_watch_footer(state: WatchState, ascii_only: bool = False, narrow: bool = False) -> str:
    used_tok = state.task.total_tokens if state.task else 0
    budget_tok = state.task.token_budget if state.task else 0
    pct = int((used_tok / budget_tok) * 100) if budget_tok > 0 else 0
    active_cnt = state.active_agents_count()
    total_cnt = len(state.agents_by_id)
    conn = state.connection_state

    if narrow:
        plain = (
            f"Tok:{used_tok}/{budget_tok}({pct}%) | "
            f"Agt:{active_cnt}/{state.max_total_agents} | "
            f"{conn} | [a]Appr [k]Kill [f]Flt [q]Quit"
        )
        if ascii_only:
            return plain
        conn_col = {"ONLINE": "green", "RECONNECTING": "yellow", "OFFLINE": "red"}.get(conn, "cyan")
        return (
            f"Tok:{used_tok:,}/{budget_tok:,}({pct}%) | "
            f"Agt:{active_cnt}/{state.max_total_agents} | "
            f"[{conn_col}]{conn}[/{conn_col}] | [bold]\\[a][/bold]Appr [bold]\\[k][/bold]Kill [bold]\\[f][/bold]Flt [bold]\\[q][/bold]Quit"
        )

    if ascii_only:
        return (
            f"Tokens: {used_tok:,}/{budget_tok:,} ({pct}%) | "
            f"Active Agents: {active_cnt}/{state.max_total_agents} (spawned={total_cnt}) | "
            f"Daemon: {conn} | [a]Approve [k]Kill [f]Filter [q]Quit"
        )

    conn_col = {"ONLINE": "bold green", "RECONNECTING": "bold yellow", "OFFLINE": "bold red"}.get(
        conn, "cyan"
    )
    return (
        f"[bold]Budget:[/bold] {used_tok:,}/{budget_tok:,} ({pct}%)  |  "
        f"[bold]Agents:[/bold] {active_cnt}/{state.max_total_agents} active (total={total_cnt})  |  "
        f"[bold]Daemon:[/bold] [{conn_col}]{conn}[/{conn_col}]  |  "
        f"[bold cyan]\\[a][/bold cyan] Approve  [bold red]\\[k][/bold red] Kill  "
        f"[bold]\\[f][/bold] Filter  [bold]\\[q][/bold] Quit"
    )


class ConfirmActionModal(ModalScreen[bool]):
    """Mandatory two-step confirmation dialog before invoking Approve or Kill APIs."""

    BINDINGS = [
        Binding("y", "confirm_yes", "Confirm"),
        Binding("n", "confirm_no", "Cancel"),
        Binding("escape", "confirm_no", "Cancel"),
    ]

    CSS = """
    ConfirmActionModal {
        align: center middle;
    }
    #confirm-dialog {
        width: 60;
        max-width: 90%;
        height: auto;
        border: heavy yellow;
        padding: 1 2;
        background: $surface;
    }
    #confirm-buttons {
        margin-top: 1;
        height: 3;
        align: center middle;
    }
    Button {
        margin: 0 1;
    }
    """

    def __init__(self, action_name: str, task_id: str, ascii_only: bool = False) -> None:
        super().__init__()
        self.action_name = action_name
        self.task_id = task_id
        self.ascii_only = ascii_only

    def compose(self) -> ComposeResult:
        verb = self.action_name.upper()
        msg = (
            f"Confirm {verb} on task {self.task_id[:8]}?\n"
            "Press [Y] to execute via daemon API, or [N]/[Esc] to cancel."
        )
        with Vertical(id="confirm-dialog"):
            yield Static(msg, id="confirm-prompt", markup=not self.ascii_only)
            with Horizontal(id="confirm-buttons"):
                yield Button("Confirm (Y)", id="btn-confirm-yes", variant="warning")
                yield Button("Cancel (N)", id="btn-confirm-no", variant="default")

    def on_button_pressed(self, event: Button.Pressed) -> None:
        if event.button.id == "btn-confirm-yes":
            self.dismiss(True)
        else:
            self.dismiss(False)

    def action_confirm_yes(self) -> None:
        self.dismiss(True)

    def action_confirm_no(self) -> None:
        self.dismiss(False)
