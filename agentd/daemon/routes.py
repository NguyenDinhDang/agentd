"""HTTP API endpoints exposed by the agentd daemon."""

from __future__ import annotations

import asyncio
import os
from typing import TYPE_CHECKING

from fastapi import APIRouter, HTTPException, Query, Request, status
from pydantic import BaseModel

from agentd import __version__
from agentd.db.models import AgentModel
from agentd.db.repository import AgentdRepository, AmbiguousTaskPrefixError
from agentd.schemas.agent import AgentStatus, AgentTreeNode, TaskTreeResponse
from agentd.schemas.event import EventResponse
from agentd.schemas.task import ApprovalResponse, TaskCreate, TaskResponse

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
            goal=ag.goal or "",
            depth=ag.depth,
            status=AgentStatus(ag.status),
            tokens_used=ag.tokens_used,
            steps_taken=ag.steps_taken,
            workspace_path=ag.workspace_path,
            summary=summary,
            artifacts=list(artifacts) if isinstance(artifacts, list) else [],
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
