"""Async SSE stream & HTTP action client for `agents watch` with gapless hydration & auto-reconnect."""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass
from typing import Any

import httpx

from agentd.schemas.event import EventResponse
from agentd.schemas.task import TaskResponse
from agentd.schemas.watch import WatchSnapshotResponse, WatchTreeSyncPayload


@dataclass
class WatchFrame:
    kind: str  # "connection" | "snapshot" | "event" | "tree_sync" | "done"
    payload: Any


class DaemonWatchStreamClient:
    """Connects strictly to the daemon HTTP/SSE API (never accesses DB or LLM directly)."""

    def __init__(
        self,
        base_url: str,
        task_id: str | None = None,
        transport: httpx.AsyncBaseTransport | None = None,
        reconnect_delay_seconds: float = 0.5,
        max_reconnect_attempts: int = 50,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.task_id = task_id
        self._transport = transport
        self.reconnect_delay_seconds = reconnect_delay_seconds
        self.max_reconnect_attempts = max_reconnect_attempts

    def _make_client(self, timeout: float | None = 15.0) -> httpx.AsyncClient:
        return httpx.AsyncClient(
            base_url=self.base_url,
            timeout=httpx.Timeout(timeout, read=None if timeout is None else timeout),
            transport=self._transport,
        )

    async def resolve_target_task_id(self) -> str | None:
        if self.task_id:
            return self.task_id
        async with self._make_client(timeout=5.0) as client:
            resp = await client.get("/tasks", params={"limit": 1})
            resp.raise_for_status()
            items = resp.json()
            if not items:
                return None
            resolved = str(items[0]["id"])
            self.task_id = resolved
            return resolved

    async def submit_task(self, goal: str, token_budget: int | None = None) -> TaskResponse:
        payload: dict[str, Any] = {"goal": goal}
        if token_budget is not None:
            payload["token_budget"] = token_budget
        async with self._make_client(timeout=10.0) as client:
            resp = await client.post("/tasks", json=payload)
            resp.raise_for_status()
            created = TaskResponse.model_validate(resp.json())
            self.task_id = created.id
            return created

    async def approve_task(self, target_task_id: str) -> TaskResponse:
        async with self._make_client(timeout=10.0) as client:
            resp = await client.post(f"/tasks/{target_task_id}/approve")
            resp.raise_for_status()
            return TaskResponse.model_validate(resp.json())

    async def kill_task(
        self,
        target_task_id: str,
        reason: str = "Killed by operator from TUI watch",
    ) -> TaskResponse:
        async with self._make_client(timeout=10.0) as client:
            resp = await client.post(f"/tasks/{target_task_id}/kill", json={"reason": reason})
            resp.raise_for_status()
            return TaskResponse.model_validate(resp.json())

    async def stream_frames(
        self,
        stop_event: asyncio.Event,
        get_cursor: Callable[[], int],
    ) -> AsyncIterator[WatchFrame]:
        """Loads initial snapshot first, then streams SSE from `after_id` with automatic reconnect."""
        attempts = 0
        hydrated_once = False

        while not stop_event.is_set() and attempts < self.max_reconnect_attempts:
            try:
                target_id = await self.resolve_target_task_id()
                if target_id is None:
                    yield WatchFrame(kind="connection", payload="ONLINE")
                    try:
                        await asyncio.wait_for(stop_event.wait(), timeout=1.0)
                    except TimeoutError:
                        pass
                    continue
                async with self._make_client(timeout=10.0) as client:
                    if not hydrated_once:
                        snap_resp = await client.get(f"/tasks/{target_id}/watch-snapshot")
                        snap_resp.raise_for_status()
                        snap = WatchSnapshotResponse.model_validate(snap_resp.json())
                        hydrated_once = True
                        yield WatchFrame(kind="connection", payload="ONLINE")
                        yield WatchFrame(kind="snapshot", payload=snap)
                        if snap.task.status.value in ("completed", "failed", "cancelled"):
                            yield WatchFrame(kind="done", payload=snap.task.status.value)
                            return

                # Open SSE stream starting strictly from current `last_event_id` (gapless!)
                after_id = get_cursor()
                async with self._make_client(timeout=None) as stream_http:
                    async with stream_http.stream(
                        "GET",
                        f"/tasks/{target_id}/stream",
                        params={"after_id": after_id},
                    ) as sse_resp:
                        sse_resp.raise_for_status()
                        attempts = 0
                        yield WatchFrame(kind="connection", payload="ONLINE")

                        event_name = "message"
                        data_lines: list[str] = []

                        async for raw_line in sse_resp.aiter_lines():
                            if stop_event.is_set():
                                return
                            line = raw_line.rstrip("\r")
                            if line.startswith(":"):
                                continue
                            if line == "":
                                if data_lines:
                                    raw_data = "\n".join(data_lines)
                                    data_lines.clear()
                                    if event_name == "agent_event":
                                        ev = EventResponse.model_validate_json(raw_data)
                                        yield WatchFrame(kind="event", payload=ev)
                                    elif event_name == "tree_sync":
                                        sync = WatchTreeSyncPayload.model_validate_json(raw_data)
                                        yield WatchFrame(kind="tree_sync", payload=sync)
                                    elif event_name == "stream_complete":
                                        info = json.loads(raw_data)
                                        yield WatchFrame(kind="done", payload=info.get("status", "done"))
                                        return
                                event_name = "message"
                                continue

                            if line.startswith("event:"):
                                event_name = line.partition(":")[2].strip()
                            elif line.startswith("data:"):
                                data_lines.append(line.partition(":")[2].lstrip(" "))

                # If SSE ended without `stream_complete` while not stopped, reconnect!
                if not stop_event.is_set():
                    attempts += 1
                    yield WatchFrame(kind="connection", payload="RECONNECTING")
                    await asyncio.sleep(min(self.reconnect_delay_seconds * attempts, 2.5))

            except asyncio.CancelledError:
                raise
            except Exception:
                attempts += 1
                state = "OFFLINE" if attempts >= 3 else "RECONNECTING"
                yield WatchFrame(kind="connection", payload=state)
                if stop_event.is_set():
                    return
                try:
                    await asyncio.wait_for(
                        stop_event.wait(),
                        timeout=min(self.reconnect_delay_seconds * attempts, 2.5),
                    )
                except TimeoutError:
                    pass
