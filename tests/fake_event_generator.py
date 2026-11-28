"""Deterministic fake event & stream generator for testing `agents watch` without calling any LLM."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Callable
from datetime import datetime, timedelta, timezone

from agentd.cli.tui.stream_client import DaemonWatchStreamClient, WatchFrame
from agentd.schemas.agent import AgentStatus, AgentTreeNode, TaskTreeResponse
from agentd.schemas.event import EventResponse, EventType
from agentd.schemas.task import TaskResponse, TaskStatus
from agentd.schemas.watch import WatchSnapshotResponse


class FakeEventGenerator:
    """Synthesizes realistic multi-agent snapshots, 50-agent trees, bursts, and secret leaks."""

    def __init__(
        self,
        task_id: str = "watch001-1111-2222-3333-444444444444",
        run_id: str = "runwatch-aaaa-bbbb-cccc-dddddddddddd",
        goal: str = "Build and audit distributed payment gateway",
        token_budget: int = 200000,
    ) -> None:
        self.task_id = task_id
        self.run_id = run_id
        self.goal = goal
        self.token_budget = token_budget
        # Intentionally use naive UTC datetimes (matching SQLite driver output) to guard against tzinfo mismatches
        self._base_ts = datetime(2026, 11, 28, 17, 0, 0)
        self._elapsed_sec = 0.0
        self._next_event_id = 0
        self.total_tokens = 0
        self.root_agent_id = "sup00000-0000-0000-0000-000000000001"

    def _tick_time(self, delta_seconds: float = 0.2) -> datetime:
        self._elapsed_sec += delta_seconds
        return self._base_ts + timedelta(seconds=self._elapsed_sec)

    def _make_event(
        self,
        event_type: EventType,
        payload: dict[str, object],
        agent_id: str | None = None,
        delta_seconds: float = 0.1,
    ) -> EventResponse:
        self._next_event_id += 1
        return EventResponse(
            id=self._next_event_id,
            task_id=self.task_id,
            run_id=self.run_id,
            agent_id=agent_id,
            event_type=event_type,
            payload=dict(payload),
            created_at=self._tick_time(delta_seconds),
        )

    def make_initial_snapshot(self, max_total_agents: int = 60) -> WatchSnapshotResponse:
        t0 = self._base_ts
        task = TaskResponse(
            id=self.task_id,
            run_id=self.run_id,
            goal=self.goal,
            status=TaskStatus.RUNNING,
            token_budget=self.token_budget,
            total_tokens=0,
            resume_count=0,
            created_at=t0,
            updated_at=t0,
            started_at=t0,
        )
        root_node = AgentTreeNode(
            id=self.root_agent_id,
            role="supervisor",
            model="gemini-3.8-flash-low",
            goal=self.goal,
            depth=0,
            status=AgentStatus.ACTIVE,
            tokens_used=0,
            steps_taken=0,
            max_steps=10,
            created_at=t0,
            children=[],
        )
        ev1 = self._make_event(
            EventType.TASK_STATUS,
            {"status": "running", "resume_count": 0},
            delta_seconds=0.05,
        )
        ev2 = self._make_event(
            EventType.AGENT_STATUS,
            {
                "status": "active",
                "role": "supervisor",
                "model": "gemini-3.8-flash-low",
                "max_steps": 10,
                "depth": 0,
                "parent_id": None,
                "goal": self.goal,
            },
            agent_id=self.root_agent_id,
            delta_seconds=0.05,
        )
        tree = TaskTreeResponse(
            task=task,
            total_agents=1,
            max_depth_reached=0,
            roots=[root_node],
        )
        return WatchSnapshotResponse(
            task=task,
            tree=tree,
            events=[ev1, ev2],
            last_event_id=ev2.id,
            max_total_agents=max_total_agents,
            max_depth=2,
            max_children=60,
        )

    def generate_spawn_wave(self, count: int = 50) -> list[EventResponse]:
        roles = ["researcher", "coder", "tester", "reviewer"]
        events: list[EventResponse] = []
        for i in range(count):
            role = roles[i % len(roles)]
            aid = f"sub{i:05d}-0000-0000-0000-000000000000"
            events.append(
                self._make_event(
                    EventType.TOOL_CALL,
                    {
                        "tool_name": "spawn_agent",
                        "ok": True,
                        "output": {"agent_id": aid, "role": role, "depth": 1},
                    },
                    agent_id=self.root_agent_id,
                    delta_seconds=0.05,
                )
            )
            events.append(
                self._make_event(
                    EventType.AGENT_STATUS,
                    {
                        "status": "active",
                        "role": role,
                        "model": "gemini-3.8-flash-low",
                        "max_steps": 6,
                        "depth": 1,
                        "parent_id": self.root_agent_id,
                        "goal": f"Sub-task #{i} for {role}",
                    },
                    agent_id=aid,
                    delta_seconds=0.05,
                )
            )
        return events

    def generate_burst_llm_events(self, count: int = 500, agent_id: str | None = None) -> list[EventResponse]:
        target_agent = agent_id or self.root_agent_id
        events: list[EventResponse] = []
        for i in range(1, count + 1):
            self.total_tokens += 50
            events.append(
                self._make_event(
                    EventType.LLM_CALL,
                    {
                        "step": min(10, (i % 10) + 1),
                        "max_steps": 10,
                        "model": "gemini-3.8-flash-low",
                        "total_tokens": 50,
                        "task_total_tokens": self.total_tokens,
                        "content_preview": f"Rapid reasoning chunk #{i}",
                    },
                    agent_id=target_agent,
                    delta_seconds=0.002,
                )
            )
        return events

    def generate_reviewer_verdicts(self) -> list[EventResponse]:
        rev_id = "rev99999-0000-0000-0000-000000000099"
        self.total_tokens += 1400
        return [
            self._make_event(
                EventType.AGENT_STATUS,
                {
                    "status": "active",
                    "role": "reviewer",
                    "model": "gemini-3.8-flash-low",
                    "max_steps": 5,
                    "depth": 1,
                    "parent_id": self.root_agent_id,
                    "goal": "Audit security constraints",
                },
                agent_id=rev_id,
                delta_seconds=0.4,
            ),
            self._make_event(
                EventType.LLM_CALL,
                {
                    "step": 2,
                    "max_steps": 5,
                    "model": "gemini-3.8-flash-low",
                    "total_tokens": 1400,
                    "task_total_tokens": self.total_tokens,
                },
                agent_id=rev_id,
                delta_seconds=0.5,
            ),
            self._make_event(
                EventType.AGENT_STATUS,
                {
                    "status": "completed",
                    "role": "reviewer",
                    "tokens_used": 1400,
                    "steps_taken": 2,
                    "summary": "Audit PASSED: CSRF & SQLi checks verified cleanly.",
                },
                agent_id=rev_id,
                delta_seconds=0.2,
            ),
        ]

    def generate_secret_leak_events(self) -> list[EventResponse]:
        return [
            self._make_event(
                EventType.TOOL_CALL,
                {
                    "tool_name": "debug_env",
                    "api_key": "sk-proj-RealLookingSecretKey1234567890",
                    "password": "SuperSecretPassword2026!",
                    "note": (
                        "Leaked inline keys: sk-live-99887766554433221100, "
                        "AIzaSyD9876543210abcdefghijklmnopqr, "
                        "ghp_abcdefghijklmnopqrstuvwxyz123456, "
                        "CSS selector button[type='submit'] [/dim] [bold] C:\\Program Files\\CocCoc\\, "
                        "Authorization: Bearer eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxMjMifQ.SflKxwRJSMeKKF2QT4"
                    ),
                },
                agent_id=self.root_agent_id,
                delta_seconds=0.1,
            )
        ]

    def generate_task_done_events(self, summary: str = "All subtasks completed successfully.") -> list[EventResponse]:
        return [
            self._make_event(
                EventType.AGENT_STATUS,
                {
                    "status": "completed",
                    "role": "supervisor",
                    "tokens_used": 2500,
                    "steps_taken": 10,
                    "summary": summary,
                },
                agent_id=self.root_agent_id,
                delta_seconds=0.3,
            ),
            self._make_event(
                EventType.TASK_STATUS,
                {
                    "status": "completed",
                    "total_tokens": self.total_tokens,
                    "summary": summary,
                },
                delta_seconds=0.1,
            ),
        ]


class ControllableFakeStreamClient(DaemonWatchStreamClient):
    """In-memory controllable stream client for deterministic Textual TUI tests."""

    def __init__(self, initial_snapshot: WatchSnapshotResponse) -> None:
        super().__init__(base_url="http://fake-daemon.local", task_id=initial_snapshot.task.id)
        self.initial_snapshot = initial_snapshot
        self.queue: asyncio.Queue[WatchFrame | None] = asyncio.Queue()
        self.approve_calls: list[str] = []
        self.kill_calls: list[str] = []
        self.submit_calls: list[str] = []

    async def push(self, frame: WatchFrame) -> None:
        await self.queue.put(frame)

    async def submit_task(self, goal: str, token_budget: int | None = None) -> TaskResponse:
        self.submit_calls.append(goal)
        new_id = f"newtask{len(self.submit_calls):01d}-0000-0000-0000-000000000000"
        self.task_id = new_id
        new_task = self.initial_snapshot.task.model_copy(
            update={
                "id": new_id,
                "goal": goal,
                "status": TaskStatus.QUEUED,
                "total_tokens": 0,
                "result_summary": None,
                "error_message": None,
            }
        )
        self.initial_snapshot = self.initial_snapshot.model_copy(update={"task": new_task})
        return new_task

    async def approve_task(self, target_task_id: str) -> TaskResponse:
        self.approve_calls.append(target_task_id)
        return self.initial_snapshot.task.model_copy(update={"status": TaskStatus.RUNNING})

    async def kill_task(
        self,
        target_task_id: str,
        reason: str = "Killed by operator from TUI watch",
    ) -> TaskResponse:
        self.kill_calls.append(target_task_id)
        return self.initial_snapshot.task.model_copy(update={"status": TaskStatus.CANCELLED})

    async def stream_frames(
        self,
        stop_event: asyncio.Event,
        get_cursor: Callable[[], int],
    ) -> AsyncIterator[WatchFrame]:
        yield WatchFrame(kind="connection", payload="ONLINE")
        yield WatchFrame(kind="snapshot", payload=self.initial_snapshot)
        while not stop_event.is_set():
            try:
                item = await asyncio.wait_for(self.queue.get(), timeout=0.02)
            except TimeoutError:
                continue
            if item is None:
                return
            yield item
