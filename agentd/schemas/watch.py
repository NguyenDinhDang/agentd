"""Schemas for the real-time `agents watch` dashboard snapshot and SSE frames."""

from __future__ import annotations

from enum import StrEnum

from pydantic import BaseModel, Field

from agentd.schemas.agent import AgentTreeNode, TaskTreeResponse
from agentd.schemas.event import EventResponse
from agentd.schemas.task import TaskResponse


class TaskStage(StrEnum):
    PLANNING = "planning"
    DELEGATING = "delegating"
    WORKING = "working"
    REVIEWING = "reviewing"
    DONE = "done"


class ReviewerStats(BaseModel):
    invocations: int = 0
    total_tokens: int = 0
    conclusions: list[str] = Field(default_factory=list)


class WatchSnapshotResponse(BaseModel):
    task: TaskResponse
    tree: TaskTreeResponse
    events: list[EventResponse]
    last_event_id: int
    max_total_agents: int
    max_depth: int
    max_children: int


class WatchTreeSyncPayload(BaseModel):
    task: TaskResponse
    total_agents: int
    max_depth_reached: int
    roots: list[AgentTreeNode]
