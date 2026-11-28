"""HTTP API endpoints exposed by the agentd daemon."""

from __future__ import annotations

import asyncio
import json
import os
import time
from collections.abc import AsyncIterator
from typing import TYPE_CHECKING

from fastapi import APIRouter, HTTPException, Query, Request, status
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from agentd import __version__
from agentd.db.models import AgentModel
from agentd.db.repository import AgentdRepository, AmbiguousTaskPrefixError
from agentd.schemas.agent import AgentStatus, AgentTreeNode, TaskTreeResponse
from agentd.schemas.event import EventResponse
from agentd.schemas.task import ApprovalResponse, TaskCreate, TaskResponse, TaskStatus
from agentd.schemas.watch import WatchSnapshotResponse, WatchTreeSyncPayload

if TYPE_CHECKING:
    from agentd.daemon.app import DaemonRuntime

router = APIRouter()


class HealthResponse(BaseModel):
    status: str
    version: str
    pid: int


class TaskLogsResponse(BaseModel):
    task: TaskResponse
    events: list[EventResponse]


def _get_runtime(request: Request) -> DaemonRuntime:
    runtime: DaemonRuntime = request.app.state.runtime
    return runtime


@router.get("/health", response_model=HealthResponse)
async def health_check() -> HealthResponse:
    return HealthResponse(status="ok", version=__version__, pid=os.getpid())


@router.post("/tasks", response_model=TaskResponse, status_code=status.HTTP_201_CREATED)
async def submit_task(payload: TaskCreate, request: Request) -> TaskResponse:
    runtime = _get_runtime(request)
    default_budget = (
        max(runtime.settings.default_task_token_budget, 150000)
        if runtime.settings.llm_provider == "antigravity"
        else runtime.settings.default_task_token_budget
    )
    budget = payload.token_budget or default_budget
    async with runtime.db.session() as session:
        repo = AgentdRepository(session)
        task = await repo.create_task(goal=payload.goal, token_budget=budget)
    runtime.worker.notify()
    return TaskResponse.model_validate(task)


@router.get("/tasks", response_model=list[TaskResponse])
async def list_tasks(
    request: Request,
    limit: int = Query(default=50, ge=1, le=200),
) -> list[TaskResponse]:
    runtime = _get_runtime(request)
    async with runtime.db.session() as session:
        repo = AgentdRepository(session)
        tasks = await repo.list_tasks(limit=limit)
    return [TaskResponse.model_validate(t) for t in tasks]


@router.get("/tasks/{task_id}", response_model=TaskResponse)
async def get_task(task_id: str, request: Request) -> TaskResponse:
    runtime = _get_runtime(request)
    async with runtime.db.session() as session:
        repo = AgentdRepository(session)
        try:
            task = await repo.resolve_task(task_id)
        except AmbiguousTaskPrefixError as exc:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc

    if task is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Task '{task_id}' not found.",
        )
    return TaskResponse.model_validate(task)


@router.get("/tasks/{task_id}/logs", response_model=TaskLogsResponse)
async def get_task_logs(
    task_id: str,
    request: Request,
    after_id: int = Query(default=0, ge=0),
    limit: int = Query(default=500, ge=1, le=2000),
    run_id: str | None = Query(default=None),
    event_type: str | None = Query(default=None),
) -> TaskLogsResponse:
    runtime = _get_runtime(request)
    async with runtime.db.session() as session:
        repo = AgentdRepository(session)
        try:
            task = await repo.resolve_task(task_id)
        except AmbiguousTaskPrefixError as exc:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc

        if task is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Task '{task_id}' not found.",
            )
        events = await repo.list_events(
            task_id=task.id,
            after_id=after_id,
            limit=limit,
            run_id_prefix=run_id,
            event_type=event_type,
        )

    return TaskLogsResponse(
        task=TaskResponse.model_validate(task),
        events=[EventResponse.model_validate(e) for e in events],
    )


@router.get("/runs/{run_id}/events", response_model=list[EventResponse])
async def get_run_events(
    run_id: str,
    request: Request,
    after_id: int = Query(default=0, ge=0),
    limit: int = Query(default=500, ge=1, le=2000),
) -> list[EventResponse]:
    runtime = _get_runtime(request)
    async with runtime.db.session() as session:
        events = await AgentdRepository(session).list_events_by_run(
            run_id=run_id,
            after_id=after_id,
            limit=limit,
        )
    return [EventResponse.model_validate(e) for e in events]


def _build_agent_tree(agents: list[AgentModel]) -> tuple[list[AgentTreeNode], int]:
    nodes_by_id: dict[str, AgentTreeNode] = {}
    max_depth = 0
    for ag in agents:
        max_depth = max(max_depth, ag.depth)
        res_data = ag.result_json or {}
        summary = res_data.get("summary") if isinstance(res_data, dict) else None
        artifacts = res_data.get("artifacts", []) if isinstance(res_data, dict) else []
        nodes_by_id[ag.id] = AgentTreeNode(
            id=ag.id,
            role=ag.role,
            model=ag.model or "",
            goal=ag.goal or "",
            depth=ag.depth,
            status=AgentStatus(ag.status),
            tokens_used=ag.tokens_used,
            steps_taken=ag.steps_taken,
            max_steps=ag.max_steps,
            workspace_path=ag.workspace_path,
            summary=summary,
            artifacts=list(artifacts) if isinstance(artifacts, list) else [],
            created_at=ag.created_at,
            finished_at=ag.finished_at,
            children=[],
        )

    roots: list[AgentTreeNode] = []
    for ag in agents:
        node = nodes_by_id[ag.id]
        if ag.parent_id and ag.parent_id in nodes_by_id:
            nodes_by_id[ag.parent_id].children.append(node)
        else:
            roots.append(node)
    return roots, max_depth


@router.get("/tasks/{task_id}/tree", response_model=TaskTreeResponse)
async def get_task_tree(task_id: str, request: Request) -> TaskTreeResponse:
    runtime = _get_runtime(request)
    async with runtime.db.session() as session:
        repo = AgentdRepository(session)
        try:
            task = await repo.resolve_task(task_id)
        except AmbiguousTaskPrefixError as exc:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc

        if task is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Task '{task_id}' not found.",
            )
        agents = await repo.list_agents_for_task(task.id)

    roots, max_depth = _build_agent_tree(agents)
    return TaskTreeResponse(
        task=TaskResponse.model_validate(task),
        total_agents=len(agents),
        max_depth_reached=max_depth,
        roots=roots,
    )


@router.get("/tasks/{task_id}/watch-snapshot", response_model=WatchSnapshotResponse)
async def get_watch_snapshot(task_id: str, request: Request) -> WatchSnapshotResponse:
    runtime = _get_runtime(request)
    async with runtime.db.session() as session:
        repo = AgentdRepository(session)
        try:
            task = await repo.resolve_task(task_id)
        except AmbiguousTaskPrefixError as exc:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
        if task is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Task '{task_id}' not found.",
            )
        agents = await repo.list_agents_for_task(task.id)
        events = await repo.list_events(task_id=task.id, after_id=0, limit=2000)

    roots, max_depth = _build_agent_tree(agents)
    task_resp = TaskResponse.model_validate(task)
    tree_resp = TaskTreeResponse(
        task=task_resp,
        total_agents=len(agents),
        max_depth_reached=max_depth,
        roots=roots,
    )
    event_resps = [EventResponse.model_validate(e) for e in events]
    last_id = event_resps[-1].id if event_resps else 0
    return WatchSnapshotResponse(
        task=task_resp,
        tree=tree_resp,
        events=event_resps,
        last_event_id=last_id,
        max_total_agents=runtime.settings.max_total_agents,
        max_depth=runtime.settings.max_depth,
        max_children=runtime.settings.max_children,
    )


@router.get("/tasks/{task_id}/stream")
async def stream_task_events(
    task_id: str,
    request: Request,
    after_id: int = Query(default=0, ge=0),
    poll_ms: int = Query(default=80, ge=20, le=2000),
    max_seconds: float = Query(default=600.0, gt=0.5, le=3600.0),
) -> StreamingResponse:
    runtime = _get_runtime(request)
    async with runtime.db.session() as session:
        repo = AgentdRepository(session)
        try:
            initial_task = await repo.resolve_task(task_id)
        except AmbiguousTaskPrefixError as exc:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
        if initial_task is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Task '{task_id}' not found.",
            )
        resolved_task_id = initial_task.id

    async def _sse_generator() -> AsyncIterator[str]:
        cursor = after_id
        last_status = ""
        deadline = time.monotonic() + max_seconds
        last_heartbeat = time.monotonic()
        terminal_values = {
            TaskStatus.COMPLETED.value,
            TaskStatus.FAILED.value,
            TaskStatus.CANCELLED.value,
        }

        while time.monotonic() < deadline:
            if await request.is_disconnected():
                break

            async with runtime.db.session() as session:
                repo = AgentdRepository(session)
                curr_task = await repo.resolve_task(resolved_task_id)
                if curr_task is None:
                    break
                new_events = await repo.list_events(
                    task_id=resolved_task_id,
                    after_id=cursor,
                    limit=500,
                )
                need_tree_sync = bool(new_events) or (curr_task.status != last_status)
                agents = await repo.list_agents_for_task(resolved_task_id) if need_tree_sync else []

            for ev in new_events:
                cursor = ev.id
                ev_json = EventResponse.model_validate(ev).model_dump_json()
                yield f"id: {ev.id}\nevent: agent_event\ndata: {ev_json}\n\n"

            if need_tree_sync:
                last_status = curr_task.status
                roots, max_depth = _build_agent_tree(agents)
                sync_payload = WatchTreeSyncPayload(
                    task=TaskResponse.model_validate(curr_task),
                    total_agents=len(agents),
                    max_depth_reached=max_depth,
                    roots=roots,
                )
                yield f"event: tree_sync\ndata: {sync_payload.model_dump_json()}\n\n"

            if curr_task.status in terminal_values:
                done_json = json.dumps({"task_id": resolved_task_id, "status": curr_task.status})
                yield f"event: stream_complete\ndata: {done_json}\n\n"
                break

            now = time.monotonic()
            if now - last_heartbeat >= 1.5:
                last_heartbeat = now
                yield ": keepalive\n\n"

            await asyncio.sleep(poll_ms / 1000.0)

    return StreamingResponse(
        _sse_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@router.post("/admin/shutdown")
async def shutdown_daemon(request: Request) -> dict[str, str]:
    runtime = _get_runtime(request)
    if runtime.shutdown_callback is not None:
        asyncio.get_running_loop().call_later(0.05, runtime.shutdown_callback)
    return {"status": "shutting_down"}


class KillTaskRequest(BaseModel):
    reason: str = "Killed by operator via CLI"


@router.get("/tasks/{task_id}/approvals", response_model=list[ApprovalResponse])
async def list_task_approvals(task_id: str, request: Request) -> list[ApprovalResponse]:
    runtime = _get_runtime(request)
    async with runtime.db.session() as session:
        repo = AgentdRepository(session)
        try:
            task = await repo.resolve_task(task_id)
        except AmbiguousTaskPrefixError as exc:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
        if task is None:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Task '{task_id}' not found.")
        approvals = await repo.list_approvals_for_task(task.id)
    return [ApprovalResponse.model_validate(a) for a in approvals]


@router.post("/tasks/{task_id}/approve", response_model=TaskResponse)
async def approve_task(task_id: str, request: Request) -> TaskResponse:
    runtime = _get_runtime(request)
    async with runtime.db.session() as session:
        repo = AgentdRepository(session)
        try:
            task = await repo.resolve_task(task_id)
        except AmbiguousTaskPrefixError as exc:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
        if task is None:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Task '{task_id}' not found.")

        is_live = runtime.worker.is_task_live(task.id)
        try:
            updated_task, _ = await repo.approve_task_requests(
                task_id=task.id,
                requeue_if_idle=not is_live,
            )
        except ValueError as exc:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc

    if is_live:
        runtime.worker.notify_task_approved(updated_task.id)
    else:
        runtime.worker.notify()
    return TaskResponse.model_validate(updated_task)


@router.post("/tasks/{task_id}/kill", response_model=TaskResponse)
async def kill_task(
    task_id: str,
    request: Request,
    payload: KillTaskRequest | None = None,
) -> TaskResponse:
    runtime = _get_runtime(request)
    reason = payload.reason if payload is not None else "Killed by operator via CLI"
    async with runtime.db.session() as session:
        repo = AgentdRepository(session)
        try:
            task = await repo.resolve_task(task_id)
        except AmbiguousTaskPrefixError as exc:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
        if task is None:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Task '{task_id}' not found.")
        killed = await repo.kill_task(task_id=task.id, reason=reason)

    await runtime.worker.kill_active_task(killed.id, reason=reason)
    return TaskResponse.model_validate(killed)
