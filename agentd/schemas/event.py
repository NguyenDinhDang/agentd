"""Event tracking schemas indexed by run_id and task_id."""

from __future__ import annotations

from datetime import datetime
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class EventType(StrEnum):
    TASK_STATUS = "task_status"
    AGENT_STATUS = "agent_status"
    LLM_CALL = "llm_call"
    TOOL_CALL = "tool_call"
    CHECKPOINT = "checkpoint"
    RECOVERY = "recovery"
    APPROVAL_REQUESTED = "approval_requested"
    APPROVAL_GRANTED = "approval_granted"
    TASK_KILLED = "task_killed"
    BUDGET_EXCEEDED = "budget_exceeded"
    ERROR = "error"
    SYSTEM = "system"


class EventCreate(BaseModel):
    task_id: str
    run_id: str
    agent_id: str | None = None
    event_type: EventType
    payload: dict[str, Any] = Field(default_factory=dict)


class EventResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    task_id: str
    run_id: str
    agent_id: str | None = None
    event_type: EventType
    payload: dict[str, Any]
    created_at: datetime
