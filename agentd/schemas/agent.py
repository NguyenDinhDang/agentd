"""Pydantic schemas for agent state, structured results, tool calls, and agent trees."""

from __future__ import annotations

from datetime import datetime
from enum import StrEnum
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from agentd.schemas.task import TaskResponse


class AgentStatus(StrEnum):
    INITIALIZING = "initializing"
    ACTIVE = "active"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


class ToolCallRequest(BaseModel):
    """Structured tool invocation requested by an agent."""

    id: str
    name: str
    arguments: dict[str, Any] = Field(default_factory=dict)


class ToolCallResult(BaseModel):
    """Structured result returned by daemon tool execution."""

    tool_call_id: str
    tool_name: str
    ok: bool
    output: dict[str, Any] = Field(default_factory=dict)


class SpawnAgentArgs(BaseModel):
    """Validated arguments for spawn_agent(role, goal)."""

    role: str = Field(..., min_length=1, max_length=64)
    goal: str = Field(..., min_length=1, max_length=5000)


class SpawnAgentOutput(BaseModel):
    """Structured response when a sub-agent is spawned."""

    agent_id: str
    role: str
    depth: int
    workspace_path: str
    status: AgentStatus


class WaitForArgs(BaseModel):
    """Validated arguments for wait_for(agent_ids)."""

    agent_ids: list[str] = Field(..., min_length=1, max_length=20)


class WriteWorkspaceFileArgs(BaseModel):
    """Validated arguments for write_workspace_file(filename, content)."""

    filename: str = Field(..., min_length=1, max_length=255)
    content: str = Field(..., max_length=200000)


class RunShellArgs(BaseModel):
    """Validated arguments for sandboxed run_shell(command)."""

    command: str = Field(..., min_length=1, max_length=4000)


class BrowserTestLoginArgs(BaseModel):
    """Validated arguments for browser_test_login(html_path, email, password)."""

    html_path: str = Field(..., min_length=1, max_length=1000)
    email: str = Field(default="admin@example.com", min_length=1, max_length=255)
    password: str = Field(default="Secret123!", min_length=1, max_length=255)


class AgentMessage(BaseModel):
    """Typed message exchanged with LLM or tool execution stages."""

    role: Literal["system", "user", "assistant", "tool"]
    content: str
    step: int = Field(default=0, ge=0)
    tool_calls: list[ToolCallRequest] = Field(default_factory=list)
    tool_call_id: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class AgentResult(BaseModel):
    """Structured result returned by an agent (never raw conversation dump)."""

    status: Literal["completed", "failed", "cancelled"]
    summary: str
    artifacts: list[str] = Field(default_factory=list)
    tokens_used: int = Field(default=0, ge=0)
    steps_taken: int = Field(default=0, ge=0)


class WaitForOutput(BaseModel):
    """Structured sub-agent results keyed by agent_id."""

    results: dict[str, AgentResult]


class AgentResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    task_id: str
    run_id: str
    role: str
    model: str = ""
    goal: str = ""
    parent_id: str | None = None
    depth: int
    status: AgentStatus
    tokens_used: int
    steps_taken: int
    max_steps: int = 8
    workspace_path: str | None = None
    result_json: dict[str, Any] | None = None
    created_at: datetime
    finished_at: datetime | None = None


class AgentTreeNode(BaseModel):
    """Recursive representation of an agent node in a task's execution tree."""

    id: str
    role: str
    model: str = ""
    goal: str = ""
    depth: int
    status: AgentStatus
    tokens_used: int
    steps_taken: int
    max_steps: int = 8
    workspace_path: str | None = None
    summary: str | None = None
    artifacts: list[str] = Field(default_factory=list)
    created_at: datetime | None = None
    finished_at: datetime | None = None
    children: list[AgentTreeNode] = Field(default_factory=list)


class TaskTreeResponse(BaseModel):
    """Hierarchical agent tree response for `GET /tasks/{id}/tree`."""

    task: TaskResponse
    total_agents: int
    max_depth_reached: int
    roots: list[AgentTreeNode]
