"""Daemon-enforced multi-agent tree coordinator, workspace isolation, and budget guard."""

from __future__ import annotations

import asyncio
import time
import uuid
from collections.abc import Callable, Coroutine
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from agentd.config import RolesRegistry, Settings
from agentd.core.llm_client import LLMResponse
from agentd.db.models import AgentModel, TaskModel
from agentd.db.repository import AgentdRepository
from agentd.db.session import DatabaseManager
from agentd.schemas.agent import (
    AgentResult,
    AgentStatus,
    SpawnAgentArgs,
    SpawnAgentOutput,
    ToolCallRequest,
    ToolCallResult,
    WaitForArgs,
    WaitForOutput,
)
from agentd.schemas.event import EventType


class AgentLoopError(RuntimeError):
    """Base error for daemon-enforced agent loop failures."""


class BudgetExceededError(AgentLoopError):
    """Raised when task token usage reaches or exceeds the configured token budget."""


class AgentTimeoutError(AgentLoopError):
    """Raised when an agent exceeds its wall-clock timeout."""


class MaxStepsExceededError(AgentLoopError):
    """Raised when an agent exhausts max_steps without producing a final result."""


AgentCoroFactory = Callable[[AgentModel], Coroutine[Any, Any, AgentResult]]


class TaskTreeCoordinator:
    """Enforces hard daemon limits across the entire agent tree of a single task."""

    def __init__(
        self,
        task: TaskModel,
        db: DatabaseManager,
        roles_registry: RolesRegistry,
        settings: Settings,
        agent_coro_factory: AgentCoroFactory,
    ) -> None:
        self.task = task
        self.db = db
        self.roles_registry = roles_registry
        self.settings = settings
        self._agent_coro_factory = agent_coro_factory

        self._lock = asyncio.Lock()
        self._agent_tasks: dict[str, asyncio.Task[AgentResult]] = {}
        self._parent_map: dict[str, str | None] = {}
        self.abort_error: BudgetExceededError | None = None

    def create_isolated_workspace(self, agent_id: str) -> Path:
        """Creates an isolated workspace directory `.data/workspaces/<task_id>/<agent_id>/`."""
        ws = (self.settings.data_dir / "workspaces" / self.task.id / agent_id).resolve()
        ws.mkdir(parents=True, exist_ok=True)
        return ws

    async def create_root_agent(self, role: str = "supervisor") -> AgentModel:
        async with self._lock:
            agent_id = str(uuid.uuid4())
            ws = self.create_isolated_workspace(agent_id)
            async with self.db.session() as session:
                repo = AgentdRepository(session)
                agent = await repo.create_agent(
                    agent_id=agent_id,
                    task_id=self.task.id,
                    run_id=self.task.run_id,
                    role=role,
                    goal=self.task.goal,
                    parent_id=None,
                    depth=0,
                    workspace_path=str(ws),
                )
            self._parent_map[agent.id] = None
            return agent

    def register_root_task(self, agent_id: str, task_handle: asyncio.Task[AgentResult]) -> None:
        self._agent_tasks[agent_id] = task_handle

    async def check_pre_step_budget(self, step: int) -> None:
        async with self._lock:
            if self.abort_error is not None:
                raise self.abort_error
            async with self.db.session() as session:
                current_task = await AgentdRepository(session).resolve_task(self.task.id)
                if current_task and current_task.total_tokens >= self.task.token_budget:
                    err = BudgetExceededError(
                        f"Token budget exhausted prior to step {step} "
                        f"({current_task.total_tokens}/{self.task.token_budget} tokens)."
                    )
                    await self._abort_entire_tree_unlocked(
                        trigger_agent_id=None,
                        step=step,
                        total_tokens=current_task.total_tokens,
                        error=err,
                    )
                    raise err

    async def record_step_and_enforce_budget(
        self,
        agent_id: str,
        step: int,
        max_steps: int,
        llm_resp: LLMResponse,
    ) -> int:
        """Atomically updates task/agent token counters and aborts the entire tree if over budget."""
        async with self._lock:
            if self.abort_error is not None:
                raise self.abort_error

            async with self.db.session() as session:
                repo = AgentdRepository(session)
                total_task_tokens, agent_tokens = await repo.record_step_usage(
                    task_id=self.task.id,
                    agent_id=agent_id,
                    tokens_delta=llm_resp.total_tokens,
                    step_number=step,
                )
                await repo.record_event(
                    task_id=self.task.id,
                    run_id=self.task.run_id,
                    agent_id=agent_id,
                    event_type=EventType.LLM_CALL,
                    payload={
                        "step": step,
                        "max_steps": max_steps,
                        "model": llm_resp.model,
                        "prompt_tokens": llm_resp.prompt_tokens,
                        "completion_tokens": llm_resp.completion_tokens,
                        "total_tokens": llm_resp.total_tokens,
                        "task_total_tokens": total_task_tokens,
                        "token_budget": self.task.token_budget,
                        "latency_ms": llm_resp.latency_ms,
                        "is_final": llm_resp.is_final,
                        "tool_calls": [tc.name for tc in llm_resp.tool_calls],
                        "content_preview": llm_resp.content[:300],
                    },
                    auto_commit=True,
                )

            if total_task_tokens > self.task.token_budget:
                err = BudgetExceededError(
                    f"Task exceeded token budget ({total_task_tokens}/{self.task.token_budget} tokens)."
                )
                await self._abort_entire_tree_unlocked(
                    trigger_agent_id=agent_id,
                    step=step,
                    total_tokens=total_task_tokens,
                    error=err,
                )
                raise err

            return agent_tokens

    async def execute_tool_call(
        self,
        caller_agent: AgentModel,
        call: ToolCallRequest,
    ) -> ToolCallResult:
        start = time.perf_counter()
        if call.name == "spawn_agent":
            result = await self._handle_spawn_agent(caller_agent, call)
        elif call.name == "wait_for":
            result = await self._handle_wait_for(caller_agent, call)
        else:
            result = ToolCallResult(
                tool_call_id=call.id,
                tool_name=call.name,
                ok=False,
                output={"error": f"Unsupported tool '{call.name}'."},
            )

        latency_ms = round((time.perf_counter() - start) * 1000, 2)
        async with self.db.session() as session:
            await AgentdRepository(session).record_event(
                task_id=self.task.id,
                run_id=self.task.run_id,
                agent_id=caller_agent.id,
                event_type=EventType.TOOL_CALL,
                payload={
                    "tool_call_id": call.id,
                    "tool_name": call.name,
                    "arguments": call.arguments,
                    "ok": result.ok,
                    "output": result.output,
                    "latency_ms": latency_ms,
                },
                auto_commit=True,
            )
        return result

    async def _handle_spawn_agent(
        self,
        caller_agent: AgentModel,
        call: ToolCallRequest,
    ) -> ToolCallResult:
        try:
            args = SpawnAgentArgs.model_validate(call.arguments)
        except ValidationError as exc:
            return ToolCallResult(
                tool_call_id=call.id,
                tool_name=call.name,
                ok=False,
                output={"error": f"Invalid arguments: {exc}", "limit_violated": "validation"},
            )

        if args.role == "supervisor":
            return ToolCallResult(
                tool_call_id=call.id,
                tool_name=call.name,
                ok=False,
                output={
                    "error": "Role 'supervisor' is reserved for root agent; choose a worker role from roles.yaml.",
                    "limit_violated": "invalid_role",
                },
            )

        try:
            role_spec = self.roles_registry.get(args.role)
        except ValueError as exc:
            return ToolCallResult(
                tool_call_id=call.id,
                tool_name=call.name,
                ok=False,
                output={"error": str(exc), "limit_violated": "invalid_role"},
            )

        async with self._lock:
            if self.abort_error is not None:
                raise self.abort_error

            child_depth = caller_agent.depth + 1
            if child_depth > self.settings.max_depth:
                return ToolCallResult(
                    tool_call_id=call.id,
                    tool_name=call.name,
                    ok=False,
                    output={
                        "error": (
                            f"Daemon hard limit exceeded: child depth {child_depth} > "
                            f"max_depth={self.settings.max_depth}."
                        ),
                        "limit_violated": "max_depth",
                    },
                )

            async with self.db.session() as session:
                repo = AgentdRepository(session)
                children_count = await repo.count_children(caller_agent.id)
                if children_count >= self.settings.max_children:
                    return ToolCallResult(
                        tool_call_id=call.id,
                        tool_name=call.name,
                        ok=False,
                        output={
                            "error": (
                                f"Daemon hard limit exceeded: parent already has {children_count} "
                                f"children (max_children={self.settings.max_children})."
                            ),
                            "limit_violated": "max_children",
                        },
                    )

                total_agents = await repo.count_task_agents(self.task.id)
                if total_agents >= self.settings.max_total_agents:
                    return ToolCallResult(
                        tool_call_id=call.id,
                        tool_name=call.name,
                        ok=False,
                        output={
                            "error": (
                                f"Daemon hard limit exceeded: task already has {total_agents} "
                                f"agents (max_total_agents={self.settings.max_total_agents})."
                            ),
                            "limit_violated": "max_total_agents",
                        },
                    )

                child_id = str(uuid.uuid4())
                ws = self.create_isolated_workspace(child_id)
                child_agent = await repo.create_agent(
                    agent_id=child_id,
                    task_id=self.task.id,
                    run_id=self.task.run_id,
                    role=role_spec.name,
                    goal=args.goal,
                    parent_id=caller_agent.id,
                    depth=child_depth,
                    workspace_path=str(ws),
                )

            self._parent_map[child_agent.id] = caller_agent.id
            bg_task = asyncio.create_task(
                self._agent_coro_factory(child_agent),
                name=f"subagent-{child_agent.role}-{child_agent.id[:8]}",
            )
            self._agent_tasks[child_agent.id] = bg_task

            out = SpawnAgentOutput(
                agent_id=child_agent.id,
                role=child_agent.role,
                depth=child_agent.depth,
                workspace_path=str(ws),
                status=AgentStatus.ACTIVE,
            )
            return ToolCallResult(
                tool_call_id=call.id,
                tool_name=call.name,
                ok=True,
                output=out.model_dump(mode="json"),
            )

    async def _handle_wait_for(
        self,
        caller_agent: AgentModel,
        call: ToolCallRequest,
    ) -> ToolCallResult:
        try:
            args = WaitForArgs.model_validate(call.arguments)
        except ValidationError as exc:
            return ToolCallResult(
                tool_call_id=call.id,
                tool_name=call.name,
                ok=False,
                output={"error": f"Invalid arguments: {exc}"},
            )

        ancestors = self._get_ancestors_and_self(caller_agent.id)
        handles: list[tuple[str, asyncio.Task[AgentResult]]] = []
        for target_id in args.agent_ids:
            if target_id in ancestors:
                return ToolCallResult(
                    tool_call_id=call.id,
                    tool_name=call.name,
                    ok=False,
                    output={"error": f"Cannot wait_for self or ancestor agent '{target_id}'."},
                )
            handle = self._agent_tasks.get(target_id)
            if handle is None:
                return ToolCallResult(
                    tool_call_id=call.id,
                    tool_name=call.name,
                    ok=False,
                    output={"error": f"Unknown sub-agent ID '{target_id}' for this task."},
                )
            handles.append((target_id, handle))

        structured_results: dict[str, AgentResult] = {}
        for target_id, handle in handles:
            try:
                res = await handle
            except asyncio.CancelledError:
                if self.abort_error is not None:
                    raise self.abort_error
                raise
            except BudgetExceededError:
                if self.abort_error is not None:
                    raise self.abort_error
                raise

            if self.abort_error is not None:
                raise self.abort_error
            structured_results[target_id] = res

        out = WaitForOutput(results=structured_results)
        return ToolCallResult(
            tool_call_id=call.id,
            tool_name=call.name,
            ok=True,
            output=out.model_dump(mode="json"),
        )

    def _get_ancestors_and_self(self, agent_id: str) -> set[str]:
        visited: set[str] = set()
        curr: str | None = agent_id
        while curr is not None and curr not in visited:
            visited.add(curr)
            curr = self._parent_map.get(curr)
        return visited

    async def _abort_entire_tree_unlocked(
        self,
        trigger_agent_id: str | None,
        step: int,
        total_tokens: int,
        error: BudgetExceededError,
    ) -> None:
        if self.abort_error is not None:
            return
        self.abort_error = error
        async with self.db.session() as session:
            await AgentdRepository(session).record_event(
                task_id=self.task.id,
                run_id=self.task.run_id,
                agent_id=trigger_agent_id,
                event_type=EventType.BUDGET_EXCEEDED,
                payload={
                    "step": step,
                    "total_tokens": total_tokens,
                    "token_budget": self.task.token_budget,
                    "action": "abort_agent_tree",
                },
                auto_commit=True,
            )

        current_task = asyncio.current_task()
        for handle in self._agent_tasks.values():
            if handle is not current_task and not handle.done():
                handle.cancel()

    async def shutdown_tree(self, reason: str = "Task execution concluded") -> None:
        """Cancels and awaits any remaining running agent tasks in the tree."""
        current = asyncio.current_task()
        pending = [
            t for t in self._agent_tasks.values() if t is not current and not t.done()
        ]
        for t in pending:
            t.cancel()
        if pending:
            await asyncio.gather(*pending, return_exceptions=True)

        async with self.db.session() as session:
            await AgentdRepository(session).cancel_active_agents_for_task(
                task_id=self.task.id,
                reason=reason,
            )
