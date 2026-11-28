"""Pydantic schemas for agent state, structured results, and messages."""

from __future__ import annotations

from datetime import datetime
from enum import StrEnum
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


class AgentStatus(StrEnum):
    INITIALIZING = "initializing"
    ACTIVE = "active"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


class AgentMessage(BaseModel):
    """Typed message exchanged with LLM or between agent loop stages."""

    role: Literal["system", "user", "assistant", "tool"]
    content: str
    step: int = Field(default=0, ge=0)
    metadata: dict[str, Any] = Field(default_factory=dict)


class AgentResult(BaseModel):
    """Structured result returned by an agent (never raw conversation dump)."""

    status: Literal["completed", "failed", "cancelled"]
    summary: str
    artifacts: list[str] = Field(default_factory=list)
    tokens_used: int = Field(default=0, ge=0)
    steps_taken: int = Field(default=0, ge=0)


class AgentResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    task_id: str
    run_id: str
    role: str
    parent_id: str | None = None
    depth: int
    status: AgentStatus
    tokens_used: int
    steps_taken: int
    workspace_path: str | None = None
    result_json: dict[str, Any] | None = None
    created_at: datetime
    finished_at: datetime | None = None
