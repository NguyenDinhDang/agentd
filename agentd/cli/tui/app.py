"""Real-time read-only Textual dashboard (`agents watch`) capped at <=10 redraws/second."""

from __future__ import annotations

import asyncio
import os
import time
from collections import deque

from textual import events
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, VerticalScroll
from textual.widgets import Input, Static

from agentd.cli.tui.state import WatchState
from agentd.cli.tui.stream_client import DaemonWatchStreamClient, WatchFrame
from agentd.cli.tui.widgets import (
    ConfirmActionModal,
    render_agent_tree,
    render_log_tail,
    render_reviewer_panel,
    render_stage_header,
    render_swimlanes,
    render_watch_footer,
)


class AgentWatchApp(App[None]):
    """Read-only Textual client displaying live multi-agent execution via daemon SSE."""

    BINDINGS = [
        Binding("q", "quit", "Quit"),
        Binding("i", "focus_prompt", "New Prompt"),
        Binding("slash", "focus_prompt", "New Prompt"),
        Binding("escape", "blur_prompt", "Dashboard Mode"),
        Binding("f", "cycle_filter", "Filter Agent"),
        Binding("a", "prompt_approve", "Approve Task"),
        Binding("k", "prompt_kill", "Kill Task"),
    ]

    CSS = """
    Screen {
        layout: vertical;
    }
    #stage-header {
        height: auto;
        min-height: 1;
        padding: 0 1;
        border-bottom: solid $accent;
    }
    #top-row {
        height: 2fr;
        layout: horizontal;
    }
    #agent-tree-scroll {
        width: 1fr;
        height: 1fr;
        border: solid $panel;
        padding: 0 1;
    }
    #log-tail-scroll {
        width: 1fr;
        height: 1fr;
        border: solid $panel;
        padding: 0 1;
    }
    #bottom-row {
        height: 1fr;
        min-height: 6;
        layout: horizontal;
    }
    #swimlane-scroll {
        width: 1fr;
        height: 1fr;
        border: solid $panel;
        padding: 0 1;
    }
    #reviewer-scroll {
        width: 1fr;
        height: 1fr;
        border: solid $panel;
        padding: 0 1;
    }
    #watch-footer {
        height: auto;
        min-height: 1;
        padding: 0 1;
        border-top: solid $accent;
    }
    #prompt-input {
        height: 3;
        margin: 0;
        border: solid $accent;
    }

    /* Responsive 80-column narrow layout: hide lower-priority panels 5 & 6 and stack 2 & 3 */
    Screen.narrow #bottom-row {
        display: none;
    }
    Screen.narrow #top-row {
        layout: vertical;
        height: 1fr;
    }
    Screen.narrow #agent-tree-scroll {
        width: 100%;
        height: 1fr;
    }
    Screen.narrow #log-tail-scroll {
        width: 100%;
        height: 1fr;
    }

    /* ASCII / No-color mode borders */
    Screen.ascii-mode #stage-header,
    Screen.ascii-mode #agent-tree-scroll,
    Screen.ascii-mode #log-tail-scroll,
    Screen.ascii-mode #swimlane-scroll,
    Screen.ascii-mode #reviewer-scroll,
    Screen.ascii-mode #watch-footer {
        border: ascii white;
    }
    """

    def __init__(
        self,
        stream_client: DaemonWatchStreamClient,
        ascii_only: bool | None = None,
        narrow_threshold_cols: int = 95,
    ) -> None:
        if ascii_only is None:
            resolved_ascii = bool(os.environ.get("NO_COLOR")) or os.environ.get("TERM") == "dumb"
        else:
            resolved_ascii = ascii_only
        self.ascii_only = resolved_ascii
        super().__init__(ansi_color=not self.ascii_only)
        self.stream_client = stream_client
        self.narrow_threshold_cols = narrow_threshold_cols

        self.watch_state = WatchState()
        self._pending_frames: deque[WatchFrame] = deque()
        self._stop_stream = asyncio.Event()
        self._stream_task: asyncio.Task[None] | None = None
        self._dirty = True
        self._last_flush_mono = 0.0
        self.render_flush_count = 0
        self._confirm_open = False

    def compose(self) -> ComposeResult:
        yield Static("", id="stage-header", markup=False)
        with Horizontal(id="top-row"):
            with VerticalScroll(id="agent-tree-scroll"):
                yield Static("", id="agent-tree-body", markup=False)
            with VerticalScroll(id="log-tail-scroll"):
                yield Static("", id="log-tail-body", markup=False)
        with Horizontal(id="bottom-row"):
            with VerticalScroll(id="swimlane-scroll"):
                yield Static("", id="swimlane-body", markup=False)
            with VerticalScroll(id="reviewer-scroll"):
                yield Static("", id="reviewer-body", markup=False)
        yield Static("", id="watch-footer", markup=False)
        yield Input(
            placeholder="Nhập prompt giao task mới rồi Enter (nhấn Esc để dùng phím tắt a/k/f/q)...",
            id="prompt-input",
        )

    async def on_mount(self) -> None:
        if self.ascii_only:
            self.screen.add_class("ascii-mode")
        self._update_responsive_mode(self.size.width)
        self._render_all_regions()
        self.set_focus(None)
        # Hard redraw cap: 10 Hz timer (100ms interval -> max 10 redraws/sec)
        self.set_interval(0.10, self._tick_batch_render)
        self._stream_task = asyncio.create_task(self._consume_stream_background())

    async def on_unmount(self) -> None:
        self._stop_stream.set()
        if self._stream_task is not None and not self._stream_task.done():
            self._stream_task.cancel()
            try:
                await self._stream_task
            except asyncio.CancelledError:
                pass

    def on_resize(self, event: events.Resize) -> None:
        self._update_responsive_mode(event.size.width)
        self._dirty = True

    def _update_responsive_mode(self, width: int) -> None:
        if width <= self.narrow_threshold_cols:
            self.screen.add_class("narrow")
        else:
            self.screen.remove_class("narrow")

    def enqueue_frame(self, frame: WatchFrame) -> None:
        """Queues incoming SSE/test frames in memory without triggering immediate redraws."""
        self._pending_frames.append(frame)

    async def _consume_stream_background(self) -> None:
        async for frame in self.stream_client.stream_frames(
            stop_event=self._stop_stream,
            get_cursor=lambda: self.watch_state.last_event_id,
        ):
            self.enqueue_frame(frame)

    def _tick_batch_render(self) -> None:
        if not self._pending_frames and not self._dirty:
            return

        now = time.monotonic()
        if self._last_flush_mono > 0 and (now - self._last_flush_mono) < 0.085:
            return

        while self._pending_frames:
            frame = self._pending_frames.popleft()
            if frame.kind == "connection":
                self.watch_state.connection_state = frame.payload
            elif frame.kind == "snapshot":
                self.watch_state.apply_snapshot(frame.payload)
            elif frame.kind == "event":
                self.watch_state.apply_event(frame.payload)
            elif frame.kind == "tree_sync":
                self.watch_state.apply_tree_sync(frame.payload)

        self._dirty = False
        self._last_flush_mono = now
        self.render_flush_count += 1
        self._render_all_regions()

    def _render_all_regions(self) -> None:
        is_narrow = self.screen.has_class("narrow")
        self.query_one("#stage-header", Static).update(
            render_stage_header(self.watch_state, ascii_only=self.ascii_only, narrow=is_narrow)
        )
        self.query_one("#agent-tree-body", Static).update(
            render_agent_tree(self.watch_state, ascii_only=self.ascii_only, narrow=is_narrow)
        )
        log_widget = self.query_one("#log-tail-body", Static)
        log_widget.update(
            render_log_tail(self.watch_state, ascii_only=self.ascii_only, narrow=is_narrow)
        )
        log_scroll = self.query_one("#log-tail-scroll", VerticalScroll)
        log_scroll.scroll_end(animate=False)

        if not is_narrow:
            self.query_one("#swimlane-body", Static).update(
                render_swimlanes(self.watch_state, ascii_only=self.ascii_only)
            )
            self.query_one("#reviewer-body", Static).update(
                render_reviewer_panel(self.watch_state, ascii_only=self.ascii_only)
            )

        self.query_one("#watch-footer", Static).update(
            render_watch_footer(self.watch_state, ascii_only=self.ascii_only, narrow=is_narrow)
        )

    def action_focus_prompt(self) -> None:
        self.query_one("#prompt-input", Input).focus()

    def action_blur_prompt(self) -> None:
        self.set_focus(None)

    async def on_input_submitted(self, event: Input.Submitted) -> None:
        if event.input.id != "prompt-input":
            return
        goal = event.value.strip()
        if not goal:
            return
        event.input.value = ""
        self.set_focus(None)
        asyncio.create_task(self._submit_and_switch_task(goal))

    async def _submit_and_switch_task(self, goal: str) -> None:
        try:
            new_task = await self.stream_client.submit_task(goal=goal)
        except Exception:
            self.watch_state.connection_state = "OFFLINE"
            self._dirty = True
            return

        # Stop previous SSE stream and switch cleanly to the newly submitted task
        self._stop_stream.set()
        if self._stream_task is not None and not self._stream_task.done():
            self._stream_task.cancel()
            try:
                await self._stream_task
            except asyncio.CancelledError:
                pass

        self._pending_frames.clear()
        self.watch_state.reset_for_new_task(new_task)
        self._dirty = True
        self._stop_stream = asyncio.Event()
        self._stream_task = asyncio.create_task(self._consume_stream_background())

    def action_cycle_filter(self) -> None:
        self.watch_state.cycle_agent_filter()
        self._dirty = True

    def action_prompt_approve(self) -> None:
        if self._confirm_open or self.watch_state.task is None:
            return
        task_id = self.watch_state.task.id
        self._confirm_open = True

        def _after_confirm(confirmed: bool | None) -> None:
            self._confirm_open = False
            if confirmed:
                asyncio.create_task(self._execute_approve(task_id))

        self.push_screen(
            ConfirmActionModal("approve", task_id, ascii_only=self.ascii_only),
            _after_confirm,
        )

    def action_prompt_kill(self) -> None:
        if self._confirm_open or self.watch_state.task is None:
            return
        task_id = self.watch_state.task.id
        self._confirm_open = True

        def _after_confirm(confirmed: bool | None) -> None:
            self._confirm_open = False
            if confirmed:
                asyncio.create_task(self._execute_kill(task_id))

        self.push_screen(
            ConfirmActionModal("kill", task_id, ascii_only=self.ascii_only),
            _after_confirm,
        )

    async def _execute_approve(self, task_id: str) -> None:
        try:
            updated = await self.stream_client.approve_task(task_id)
            self.watch_state.task = updated
            self._dirty = True
        except Exception:
            pass

    async def _execute_kill(self, task_id: str) -> None:
        try:
            updated = await self.stream_client.kill_task(task_id)
            self.watch_state.task = updated
            self._dirty = True
        except Exception:
            pass
