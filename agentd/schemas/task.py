"""Task lifecycle schemas."""

from __future__ import annotations

from datetime import datetime
from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field


class TaskStatus(StrEnum):
    QUEUED = "queued"
    RUNNING = "running"
    WAITING_APPROVAL = "waiting_approval"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


class TaskCreate(BaseModel):
    goal: str = Field(..., min_length=1, max_length=10000, description="Goal description for supervisor")
    token_budget: int | None = Field(
        default=None,
        ge=100,
        le=2000000,
        description="Optional token budget override for this task",
    )


class TaskResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    run_id: str
    goal: str
    status: TaskStatus
    token_budget: int
    total_tokens: int
    resume_count: int = 0
    result_summary: str | None = None
    error_message: str | None = None
    created_at: datetime
    updated_at: datetime
    started_at: datetime | None = None
    completed_at: datetime | None = None
