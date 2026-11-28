"""6 dashboard region renderers built with `textual.content.Content` (immune to MarkupError)."""

from __future__ import annotations

import json
from datetime import datetime, timezone

from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical
from textual.content import Content
from textual.screen import ModalScreen
from textual.widgets import Button, Static

from agentd.cli.tui.state import WatchState, ensure_utc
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


def render_stage_header(
    state: WatchState,
    ascii_only: bool = False,
    narrow: bool = False,
) -> Content | str:
    active_stage = state.compute_stage()
    task_id_short = state.task.id[:8] if state.task else "--------"
    task_status = state.task.status.value.upper() if state.task else "INIT"
    sep = " > " if not narrow else ">"

    if ascii_only:
        parts = [
            f"[{(st.value[:4] if narrow else st.value).upper()}*]"
            if st == active_stage
            else (st.value[:4] if narrow else st.value)
            for st in STAGE_ORDER
        ]
        return f"TASK {task_id_short} ({task_status}) | {sep.join(parts)}"

    pieces: list[str | tuple[str, str]] = [
        (f"Task {task_id_short}", "bold"),
        f" [{task_status}]  |  ",
    ]
    for idx, st in enumerate(STAGE_ORDER):
        if idx > 0:
            pieces.append((sep, "dim"))
        label = st.value[:4] if narrow else st.value
        if st == active_stage:
            pieces.append((f" {label.upper()} ", "bold black on cyan"))
        else:
            pieces.append((label, "dim"))
    return Content.assemble(*pieces)


def render_agent_tree(
    state: WatchState,
    ascii_only: bool = False,
    narrow: bool = False,
) -> Content | str:
    if not state.roots:
        return "Waiting for agents..." if ascii_only else Content.styled("Waiting for agents...", "dim")

    bar_width = 6 if narrow else 10
    ascii_lines: list[str] = []
    rich_lines: list[Content] = []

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
            ascii_lines.append(
                f"{prefix}{connector}[{node.role}] ({model_short}) "
                f"{node.status.value.upper()} | {tok_str} tok | "
                f"{pbar} {node.steps_taken}/{node.max_steps}"
            )
        else:
            color = state.agent_color(node.id)
            st_style = {
                AgentStatus.ACTIVE: "bold yellow",
                AgentStatus.COMPLETED: "bold green",
                AgentStatus.FAILED: "bold red",
                AgentStatus.CANCELLED: "dim",
                AgentStatus.INITIALIZING: "cyan",
            }.get(node.status, "white")
            rich_lines.append(
                Content.assemble(
                    f"{prefix}{connector}",
                    (f"[{node.role}]", f"bold {color}"),
                    " ",
                    (f"({model_short})", "dim"),
                    " ",
                    (node.status.value.upper(), st_style),
                    f" | {tok_str} tok | {pbar} {node.steps_taken}/{node.max_steps}",
                )
            )

        for idx, child in enumerate(node.children):
            _visit(child, child_prefix, idx == len(node.children) - 1, False)

    for r_idx, root in enumerate(state.roots):
        _visit(root, "", r_idx == len(state.roots) - 1, True)

    # Show final task output & generated artifact file paths clearly in both wide & 80-col layouts
    if state.task is not None:
        all_artifacts: list[str] = []
        for ag in state.agents_by_id.values():
            for art in ag.artifacts:
                if art not in all_artifacts:
                    all_artifacts.append(art)

        if state.task.result_summary:
            summary_txt = state.task.result_summary.strip()
            if ascii_only:
                ascii_lines.append("")
                ascii_lines.append("--- OUTPUT ---")
                ascii_lines.append(summary_txt)
            else:
                rich_lines.append(Content(""))
                rich_lines.append(Content.styled("OUTPUT:", "bold green"))
                rich_lines.append(Content(summary_txt))
        elif state.task.error_message:
            err_txt = state.task.error_message.strip()
            if ascii_only:
                ascii_lines.append("")
                ascii_lines.append("--- ERROR ---")
                ascii_lines.append(err_txt)
            else:
                rich_lines.append(Content(""))
                rich_lines.append(Content.styled("ERROR:", "bold red"))
                rich_lines.append(Content.styled(err_txt, "red"))

        if all_artifacts:
            if ascii_only:
                ascii_lines.append("ARTIFACTS:")
                for art in all_artifacts:
                    ascii_lines.append(f"  - {art}")
            else:
                rich_lines.append(Content.styled("ARTIFACTS:", "bold cyan"))
                for art in all_artifacts:
                    rich_lines.append(Content(f"  • {art}"))

    if ascii_only:
        return "\n".join(ascii_lines)
    return Content("\n").join(rich_lines)


def render_log_tail(
    state: WatchState,
    ascii_only: bool = False,
    narrow: bool = False,
) -> Content | str:
    filt = state.selected_agent_filter
    filter_label = f"agent={filt[:8]}" if filt else "ALL"
    events = state.filtered_events()[-120:]
    max_detail = 42 if narrow else 95

    if ascii_only:
        header_str = f"--- LOG TAIL (Filter: {filter_label}) ---"
        if not events:
            return f"{header_str}\nNo events matching filter."
        rows_str = [header_str]
        for ev in events:
            ts = ev.created_at.strftime("%H:%M:%S")
            ag_node = state.agents_by_id.get(ev.agent_id or "")
            ag_tag = (
                f"{ag_node.role[:4]}:{ev.agent_id[:4]}"
                if (ag_node and ev.agent_id)
                else (ev.agent_id[:6] if ev.agent_id else "sys")
            )
            raw_detail = json.dumps(ev.payload, ensure_ascii=False)
            if len(raw_detail) > max_detail:
                raw_detail = raw_detail[: max_detail - 3] + "..."
            rows_str.append(f"{ts} [{ag_tag:<9}] {ev.event_type.value:<16} {raw_detail}")
        return "\n".join(rows_str)

    header_content = Content.assemble(
        ("Log Tail", "bold"),
        " ",
        (f"(Filter: {filter_label} | press 'f' to cycle)", "dim"),
    )
    if not events:
        return Content("\n").join([header_content, Content.styled("No events matching filter.", "dim")])

    rich_rows: list[Content] = [header_content]
    for ev in events:
        ts = ev.created_at.strftime("%H:%M:%S")
        ag_node = state.agents_by_id.get(ev.agent_id or "")
        ag_tag = (
            f"{ag_node.role[:4]}:{ev.agent_id[:4]}"
            if (ag_node and ev.agent_id)
            else (ev.agent_id[:6] if ev.agent_id else "sys")
        )
        raw_detail = json.dumps(ev.payload, ensure_ascii=False)
        if len(raw_detail) > max_detail:
            raw_detail = raw_detail[: max_detail - 3] + "..."
        col = state.agent_color(ev.agent_id)
        rich_rows.append(
            Content.assemble(
                (ts, "dim"),
                " ",
                (f"[{ag_tag:<9}]", col),
                " ",
                (f"{ev.event_type.value:<16}", "bold"),
                " ",
                raw_detail,
            )
        )
    return Content("\n").join(rich_rows)


def render_swimlanes(
    state: WatchState,
    ascii_only: bool = False,
    lane_width: int = 28,
) -> Content | str:
    if not state.agent_order:
        if ascii_only:
            return "--- TIMELINE SWIMLANES ---\nNo agent activity yet."
        return Content("\n").join(
            [Content.styled("Timeline Swimlanes", "bold"), Content.styled("No agent activity yet.", "dim")]
        )

    t0, t1 = state.timeline_bounds()
    span = max(0.001, (t1 - t0).total_seconds())
    now = datetime.now(timezone.utc)

    ascii_lines = [f"--- TIMELINE SWIMLANES --- (0.0s -> +{span:.1f}s)"]
    rich_lines: list[Content] = [
        Content.assemble(("Timeline Swimlanes", "bold"), f" (0.0s -> +{span:.1f}s)")
    ]

    for aid in state.agent_order[:25]:
        node = state.agents_by_id.get(aid)
        if node is None:
            continue
        start_dt = ensure_utc(node.created_at) if node.created_at else t0
        end_dt = (
            ensure_utc(node.finished_at)
            if node.finished_at
            else (t1 if state.compute_stage() == TaskStage.DONE else now)
        )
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
            ascii_lines.append(f"{label} |{track}|")
        else:
            col = state.agent_color(aid)
            rich_lines.append(
                Content.assemble(
                    (label, col),
                    " │",
                    (track, col),
                    "│",
                )
            )

    if len(state.agent_order) > 25:
        extra = f"... +{len(state.agent_order) - 25} more agents"
        ascii_lines.append(extra)
        rich_lines.append(Content.styled(extra, "dim"))

    if ascii_only:
        return "\n".join(ascii_lines)
    return Content("\n").join(rich_lines)


def render_reviewer_panel(state: WatchState, ascii_only: bool = False) -> Content | str:
    stats = state.compute_reviewer_stats()
    if ascii_only:
        lines = [
            "--- REVIEWER PANEL ---",
            f"Calls: {stats.invocations}  |  Tokens: {stats.total_tokens:,}",
        ]
        if not stats.conclusions:
            lines.append("No reviewer verdicts recorded.")
        else:
            lines.append("Recent Conclusions:")
            for item in stats.conclusions:
                short = item if len(item) <= 110 else item[:107] + "..."
                lines.append(f"- {short}")
        return "\n".join(lines)

    rich_lines: list[Content] = [
        Content.styled("Reviewer Panel", "bold"),
        Content(f"Calls: {stats.invocations}  |  Tokens: {stats.total_tokens:,}"),
    ]
    if not stats.conclusions:
        rich_lines.append(Content.styled("No reviewer verdicts recorded.", "dim"))
    else:
        rich_lines.append(Content.styled("Recent Conclusions:", "bold"))
        for item in stats.conclusions:
            short = item if len(item) <= 110 else item[:107] + "..."
            rich_lines.append(Content(f"• {short}"))
    return Content("\n").join(rich_lines)


def render_watch_footer(
    state: WatchState,
    ascii_only: bool = False,
    narrow: bool = False,
) -> Content | str:
    used_tok = state.task.total_tokens if state.task else 0
    budget_tok = state.task.token_budget if state.task else 0
    pct = int((used_tok / budget_tok) * 100) if budget_tok > 0 else 0
    active_cnt = state.active_agents_count()
    total_cnt = len(state.agents_by_id)
    conn = state.connection_state

    if narrow:
        if ascii_only:
            return (
                f"Tok:{used_tok}/{budget_tok}({pct}%) | "
                f"Agt:{active_cnt}/{state.max_total_agents} | "
                f"{conn} | [i]Ask [a]Appr [k]Kill [q]Quit"
            )
        conn_col = {"ONLINE": "green", "RECONNECTING": "yellow", "OFFLINE": "red"}.get(conn, "cyan")
        return Content.assemble(
            f"Tok:{used_tok:,}/{budget_tok:,}({pct}%) | Agt:{active_cnt}/{state.max_total_agents} | ",
            (conn, conn_col),
            " | ",
            ("[i]", "bold"),
            "Ask ",
            ("[a]", "bold"),
            "Appr ",
            ("[k]", "bold"),
            "Kill ",
            ("[q]", "bold"),
            "Quit",
        )

    if ascii_only:
        return (
            f"Tokens: {used_tok:,}/{budget_tok:,} ({pct}%) | "
            f"Active Agents: {active_cnt}/{state.max_total_agents} (spawned={total_cnt}) | "
            f"Daemon: {conn} | [i]Prompt [a]Approve [k]Kill [f]Filter [q]Quit"
        )

    conn_col = {"ONLINE": "bold green", "RECONNECTING": "bold yellow", "OFFLINE": "bold red"}.get(
        conn, "cyan"
    )
    return Content.assemble(
        ("Budget:", "bold"),
        f" {used_tok:,}/{budget_tok:,} ({pct}%)  |  ",
        ("Agents:", "bold"),
        f" {active_cnt}/{state.max_total_agents} active (total={total_cnt})  |  ",
        ("Daemon:", "bold"),
        " ",
        (conn, conn_col),
        "  |  ",
        ("[i]", "bold"),
        " Prompt  ",
        ("[a]", "bold cyan"),
        " Approve  ",
        ("[k]", "bold red"),
        " Kill  ",
        ("[f]", "bold"),
        " Filter  ",
        ("[q]", "bold"),
        " Quit",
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
            yield Static(Content(msg), id="confirm-prompt", markup=False)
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
