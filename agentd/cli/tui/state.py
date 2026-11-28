"""Pure in-memory view-state reducer for `agents watch` (read-only presentation model)."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Literal

from agentd.cli.tui.redactor import redact_payload, redact_secrets
from agentd.schemas.agent import AgentStatus, AgentTreeNode
from agentd.schemas.event import EventResponse, EventType
from agentd.schemas.task import TaskResponse, TaskStatus
from agentd.schemas.watch import (
    ReviewerStats,
    TaskStage,
    WatchSnapshotResponse,
    WatchTreeSyncPayload,
)

ConnectionState = Literal["CONNECTING", "ONLINE", "RECONNECTING", "OFFLINE"]

AGENT_PALETTE = [
    "cyan",
    "green",
    "yellow",
    "magenta",
    "bright_blue",
    "bright_cyan",
    "bright_green",
    "bright_yellow",
]


def ensure_utc(dt: datetime) -> datetime:
    """Normalizes naive UTC datetimes returned by SQLite into timezone-aware UTC."""
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


class WatchState:
    """Holds redacted, deduplicated UI state assembled strictly from snapshot + SSE stream."""

    def __init__(self, max_events_buffer: int = 1000) -> None:
        self.max_events_buffer = max_events_buffer
        self.task: TaskResponse | None = None
        self.roots: list[AgentTreeNode] = []
        self.agents_by_id: dict[str, AgentTreeNode] = {}
        self.agent_order: list[str] = []
        self.events: list[EventResponse] = []
        self.last_event_id: int = 0
        self.max_total_agents: int = 10
        self.max_depth: int = 2
        self.max_children: int = 4
        self.connection_state: ConnectionState = "CONNECTING"
        self.selected_agent_filter: str | None = None
        self._has_seen_spawn: bool = False

    def agent_color(self, agent_id: str | None) -> str:
        if not agent_id:
            return "white"
        if agent_id not in self.agent_order:
            self.agent_order.append(agent_id)
        idx = self.agent_order.index(agent_id)
        return AGENT_PALETTE[idx % len(AGENT_PALETTE)]

    def reset_for_new_task(self, task: TaskResponse) -> None:
        self.roots = []
        self.agents_by_id = {}
        self.agent_order = []
        self.events = []
        self.last_event_id = 0
        self.selected_agent_filter = None
        self._has_seen_spawn = False
        self._set_task(task)

    def apply_snapshot(self, snapshot: WatchSnapshotResponse) -> None:
        self.max_total_agents = snapshot.max_total_agents
        self.max_depth = snapshot.max_depth
        self.max_children = snapshot.max_children
        self._set_task(snapshot.task)
        self._set_tree(snapshot.tree.roots)
        for ev in snapshot.events:
            self.apply_event(ev)
        self.last_event_id = max(self.last_event_id, snapshot.last_event_id)

    def apply_tree_sync(self, sync: WatchTreeSyncPayload) -> None:
        self._set_task(sync.task)
        self._set_tree(sync.roots)

    def apply_event(self, ev: EventResponse) -> bool:
        """Applies an event idempotently; returns False if already processed (`ev.id <= last_event_id`)."""
        if ev.id <= self.last_event_id:
            return False
        self.last_event_id = ev.id

        redacted_ev = ev.model_copy(update={"payload": redact_payload(ev.payload)})
        self.events.append(redacted_ev)
        if len(self.events) > self.max_events_buffer:
            self.events = self.events[-self.max_events_buffer :]

        if redacted_ev.agent_id and redacted_ev.agent_id not in self.agent_order:
            self.agent_order.append(redacted_ev.agent_id)

        self._apply_incremental_event_mutation(redacted_ev)
        return True

    def _set_task(self, task: TaskResponse) -> None:
        self.task = task.model_copy(
            update={
                "goal": redact_secrets(task.goal),
                "result_summary": redact_secrets(task.result_summary) if task.result_summary else None,
                "error_message": redact_secrets(task.error_message) if task.error_message else None,
            }
        )

    def _set_tree(self, roots: list[AgentTreeNode]) -> None:
        def _scrub_node(node: AgentTreeNode) -> AgentTreeNode:
            cleaned_children = [_scrub_node(c) for c in node.children]
            return node.model_copy(
                update={
                    "goal": redact_secrets(node.goal),
                    "summary": redact_secrets(node.summary) if node.summary else None,
                    "children": cleaned_children,
                }
            )

        self.roots = [_scrub_node(r) for r in roots]
        flat: dict[str, AgentTreeNode] = {}

        def _walk(n: AgentTreeNode) -> None:
            flat[n.id] = n
            if n.id not in self.agent_order:
                self.agent_order.append(n.id)
            if n.depth > 0:
                self._has_seen_spawn = True
            for ch in n.children:
                _walk(ch)

        for r in self.roots:
            _walk(r)
        self.agents_by_id = flat

    def _apply_incremental_event_mutation(self, ev: EventResponse) -> None:
        payload = ev.payload
        etype = ev.event_type

        if etype == EventType.TOOL_CALL and payload.get("tool_name") == "spawn_agent":
            self._has_seen_spawn = True

        if etype in (
            EventType.TASK_STATUS,
            EventType.APPROVAL_REQUESTED,
            EventType.TASK_KILLED,
            EventType.BUDGET_EXCEEDED,
            EventType.ERROR,
        ):
            st_val = payload.get("status")
            if self.task is not None and isinstance(st_val, str):
                try:
                    new_st = TaskStatus(st_val)
                    updates: dict[str, object] = {"status": new_st, "updated_at": ev.created_at}
                    if "total_tokens" in payload and isinstance(payload["total_tokens"], int):
                        updates["total_tokens"] = payload["total_tokens"]
                    if "summary" in payload and isinstance(payload["summary"], str):
                        updates["result_summary"] = payload["summary"]
                    if "error" in payload and isinstance(payload["error"], str):
                        updates["error_message"] = payload["error"]
                    if new_st in (TaskStatus.COMPLETED, TaskStatus.FAILED, TaskStatus.CANCELLED):
                        updates["completed_at"] = ev.created_at
                    self.task = self.task.model_copy(update=updates)
                except ValueError:
                    pass

        if etype == EventType.AGENT_STATUS and ev.agent_id:
            st_str = str(payload.get("status") or "active")
            try:
                ag_status = AgentStatus(st_str)
            except ValueError:
                ag_status = AgentStatus.ACTIVE

            existing = self.agents_by_id.get(ev.agent_id)
            if existing is None:
                parent_id = payload.get("parent_id")
                depth = int(payload.get("depth", 0))
                if depth > 0:
                    self._has_seen_spawn = True
                new_node = AgentTreeNode(
                    id=ev.agent_id,
                    role=str(payload.get("role") or "agent"),
                    model=str(payload.get("model") or ""),
                    goal=str(payload.get("goal") or ""),
                    depth=depth,
                    status=ag_status,
                    tokens_used=int(payload.get("tokens_used", 0)),
                    steps_taken=int(payload.get("steps_taken", 0)),
                    max_steps=int(payload.get("max_steps", 8)),
                    summary=str(payload["summary"]) if payload.get("summary") else None,
                    created_at=ev.created_at,
                    finished_at=(
                        ev.created_at
                        if ag_status in (AgentStatus.COMPLETED, AgentStatus.FAILED, AgentStatus.CANCELLED)
                        else None
                    ),
                    children=[],
                )
                self.agents_by_id[ev.agent_id] = new_node
                if isinstance(parent_id, str) and parent_id in self.agents_by_id:
                    self.agents_by_id[parent_id].children.append(new_node)
                else:
                    self.roots.append(new_node)
            else:
                existing.status = ag_status
                if "tokens_used" in payload:
                    existing.tokens_used = int(payload["tokens_used"])
                if "steps_taken" in payload:
                    existing.steps_taken = int(payload["steps_taken"])
                if payload.get("summary"):
                    existing.summary = str(payload["summary"])
                if ag_status in (AgentStatus.COMPLETED, AgentStatus.FAILED, AgentStatus.CANCELLED):
                    existing.finished_at = ev.created_at

        elif etype == EventType.LLM_CALL and ev.agent_id:
            node = self.agents_by_id.get(ev.agent_id)
            if node is not None:
                if "step" in payload:
                    node.steps_taken = int(payload["step"])
                if "max_steps" in payload:
                    node.max_steps = int(payload["max_steps"])
                if "model" in payload and payload["model"]:
                    node.model = str(payload["model"])
                if "total_tokens" in payload:
                    node.tokens_used += int(payload["total_tokens"])
            if self.task is not None and "task_total_tokens" in payload:
                self.task = self.task.model_copy(
                    update={"total_tokens": int(payload["task_total_tokens"])}
                )

    def compute_stage(self) -> TaskStage:
        if self.task is None:
            return TaskStage.PLANNING
        if self.task.status in (TaskStatus.COMPLETED, TaskStatus.FAILED, TaskStatus.CANCELLED):
            return TaskStage.DONE

        sub_agents = [a for a in self.agents_by_id.values() if a.depth > 0]
        workers = [a for a in sub_agents if a.role != "reviewer"]
        reviewers = [a for a in sub_agents if a.role == "reviewer"]

        if any(w.status in (AgentStatus.INITIALIZING, AgentStatus.ACTIVE) for w in workers):
            return TaskStage.WORKING
        if self.task.status == TaskStatus.WAITING_APPROVAL:
            return TaskStage.WORKING
        if any(r.status in (AgentStatus.INITIALIZING, AgentStatus.ACTIVE) for r in reviewers):
            return TaskStage.REVIEWING
        if sub_agents and all(
            s.status in (AgentStatus.COMPLETED, AgentStatus.FAILED, AgentStatus.CANCELLED)
            for s in sub_agents
        ):
            return TaskStage.REVIEWING
        if self._has_seen_spawn or sub_agents:
            return TaskStage.DELEGATING
        return TaskStage.PLANNING

    def active_agents_count(self) -> int:
        return sum(
            1
            for a in self.agents_by_id.values()
            if a.status in (AgentStatus.INITIALIZING, AgentStatus.ACTIVE)
        )

    def filtered_events(self) -> list[EventResponse]:
        if not self.selected_agent_filter:
            return self.events
        return [e for e in self.events if e.agent_id == self.selected_agent_filter]

    def cycle_agent_filter(self) -> str | None:
        if not self.agent_order:
            self.selected_agent_filter = None
            return None
        if self.selected_agent_filter is None:
            self.selected_agent_filter = self.agent_order[0]
            return self.selected_agent_filter
        try:
            idx = self.agent_order.index(self.selected_agent_filter)
            if idx + 1 < len(self.agent_order):
                self.selected_agent_filter = self.agent_order[idx + 1]
            else:
                self.selected_agent_filter = None
        except ValueError:
            self.selected_agent_filter = None
        return self.selected_agent_filter

    def compute_reviewer_stats(self) -> ReviewerStats:
        reviewers = [a for a in self.agents_by_id.values() if a.role == "reviewer"]
        conclusions = [a.summary for a in reviewers if a.summary]
        return ReviewerStats(
            invocations=len(reviewers),
            total_tokens=sum(a.tokens_used for a in reviewers),
            conclusions=conclusions[-5:],
        )

    def timeline_bounds(self) -> tuple[datetime, datetime]:
        now = datetime.now(timezone.utc)
        starts: list[datetime] = []
        ends: list[datetime] = []
        if self.task is not None:
            starts.append(ensure_utc(self.task.started_at or self.task.created_at))
            if self.task.completed_at:
                ends.append(ensure_utc(self.task.completed_at))
        for ag in self.agents_by_id.values():
            if ag.created_at:
                starts.append(ensure_utc(ag.created_at))
            if ag.finished_at:
                ends.append(ensure_utc(ag.finished_at))
        if self.events:
            ends.append(ensure_utc(self.events[-1].created_at))

        t0 = min(starts) if starts else now
        is_done = self.task is not None and self.task.status in (
            TaskStatus.COMPLETED,
            TaskStatus.FAILED,
            TaskStatus.CANCELLED,
        )
        t1 = max([*starts, *ends]) if (is_done and ends) else max([now, *starts, *ends, t0])
        return t0, t1
