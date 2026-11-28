"""HTTP API endpoints exposed by the agentd daemon."""

from __future__ import annotations

import asyncio
import os
from typing import TYPE_CHECKING

from fastapi import APIRouter, HTTPException, Query, Request, status
from pydantic import BaseModel

from agentd import __version__
from agentd.db.repository import AgentdRepository, AmbiguousTaskPrefixError
from agentd.schemas.event import EventResponse
from agentd.schemas.task import TaskCreate, TaskResponse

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
    budget = payload.token_budget or runtime.settings.default_task_token_budget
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
        events = await repo.list_events(task_id=task.id, after_id=after_id, limit=limit)

    return TaskLogsResponse(
        task=TaskResponse.model_validate(task),
        events=[EventResponse.model_validate(e) for e in events],
    )


@router.post("/admin/shutdown")
async def shutdown_daemon(request: Request) -> dict[str, str]:
    runtime = _get_runtime(request)
    if runtime.shutdown_callback is not None:
        asyncio.get_running_loop().call_later(0.05, runtime.shutdown_callback)
    return {"status": "shutting_down"}
