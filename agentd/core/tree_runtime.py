"""Daemon-enforced multi-agent tree coordinator, approval gate, kill switch, and sandbox dispatch."""

from __future__ import annotations

import asyncio
import time
import uuid
from collections.abc import Callable, Coroutine
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from agentd.config import RolesRegistry, Settings
from agentd.core.browser_tester import BrowserTester, CocCocBrowserTester
from agentd.core.llm_client import LLMResponse
from agentd.core.sandbox import DockerSandboxRunner, SandboxRunner
from agentd.db.models import AgentModel, TaskModel
from agentd.db.repository import AgentdRepository
from agentd.db.session import DatabaseManager
from agentd.schemas.agent import (
    AgentMessage,
    AgentResult,
    AgentStatus,
    BrowserTestLoginArgs,
    RunShellArgs,
    SpawnAgentArgs,
    SpawnAgentOutput,
    ToolCallRequest,
    ToolCallResult,
    WaitForArgs,
    WaitForOutput,
    WriteWorkspaceFileArgs,
)
from agentd.schemas.event import EventType
from agentd.schemas.task import ApprovalStatus


class AgentLoopError(RuntimeError):
    """Base error for daemon-enforced agent loop failures."""


class BudgetExceededError(AgentLoopError):
    """Raised when task token usage reaches or exceeds the configured token budget."""


class AgentTimeoutError(AgentLoopError):
    """Raised when an agent exceeds its wall-clock timeout."""


class MaxStepsExceededError(AgentLoopError):
    """Raised when an agent exhausts max_steps without producing a final result."""


class TaskKilledError(AgentLoopError):
    """Raised when the operator invokes the kill switch (`agents kill <id>`)."""


AgentCoroFactory = Callable[[AgentModel], Coroutine[Any, Any, AgentResult]]


async def _completed_result_coro(result: AgentResult) -> AgentResult:
    return result


class TaskTreeCoordinator:
    """Enforces hard daemon limits, operator approvals, and kill switch across a task's agent tree."""

    def __init__(
        self,
        task: TaskModel,
        db: DatabaseManager,
        roles_registry: RolesRegistry,
        settings: Settings,
        agent_coro_factory: AgentCoroFactory,
        sandbox_runner: SandboxRunner | None = None,
        browser_tester: BrowserTester | None = None,
    ) -> None:
        self.task = task
        self.db = db
        self.roles_registry = roles_registry
        self.settings = settings
        self._agent_coro_factory = agent_coro_factory
        self.sandbox_runner: SandboxRunner = sandbox_runner or DockerSandboxRunner(
            image=settings.docker_image,
            timeout_seconds=settings.sandbox_timeout_seconds,
        )
        self.browser_tester: BrowserTester = browser_tester or CocCocBrowserTester(
            coccoc_path=settings.coccoc_path,
            headless=settings.browser_headless,
            slow_mo_ms=settings.browser_slow_mo_ms,
            hold_open_seconds=settings.browser_hold_open_seconds,
        )

        self._lock = asyncio.Lock()
        self._agent_tasks: dict[str, asyncio.Task[AgentResult]] = {}
        self._parent_map: dict[str, str | None] = {}
        self._approval_waiters: dict[str, asyncio.Event] = {}
        self.abort_error: BudgetExceededError | None = None
        self.killed_error: TaskKilledError | None = None

    def _raise_if_halted(self) -> None:
        if self.killed_error is not None:
            raise self.killed_error
        if self.abort_error is not None:
            raise self.abort_error

    def notify_approvals_granted(self) -> None:
        for ev in list(self._approval_waiters.values()):
            ev.set()

    async def kill_tree(self, reason: str = "Killed by operator") -> None:
        if self.killed_error is None:
            self.killed_error = TaskKilledError(reason)
        for ev in list(self._approval_waiters.values()):
            ev.set()
        await self.sandbox_runner.kill_all_for_task(self.task.id)
        await self.browser_tester.abort_task_browsers(self.task.id)
        for handle in list(self._agent_tasks.values()):
            if not handle.done():
                handle.cancel()

    def create_isolated_workspace(self, agent_id: str) -> Path:
        ws = (self.settings.data_dir / "workspaces" / self.task.id / agent_id).resolve()
        ws.mkdir(parents=True, exist_ok=True)
        return ws

    async def initialize_or_resume_root(self, role: str = "supervisor") -> AgentModel:
        async with self._lock:
            self._raise_if_halted()
            async with self.db.session() as session:
                repo = AgentdRepository(session)
                existing_agents = await repo.list_agents_for_task(self.task.id)

            if not existing_agents:
                agent_id = str(uuid.uuid4())
                ws = self.create_isolated_workspace(agent_id)
                role_spec = self.roles_registry.get(role)
                eff_max_steps = min(role_spec.max_steps, self.settings.default_agent_max_steps, 20)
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
                        model=self.settings.llm_model,
                        max_steps=eff_max_steps,
                    )
                self._parent_map[agent.id] = None
                return agent

            for ag in existing_agents:
                self._parent_map[ag.id] = ag.parent_id
                if ag.workspace_path:
                    Path(ag.workspace_path).mkdir(parents=True, exist_ok=True)

            roots = [ag for ag in existing_agents if ag.parent_id is None]
            root_agent = roots[0] if roots else existing_agents[0]

            async with self.db.session() as session:
                repo = AgentdRepository(session)
                if root_agent.status != AgentStatus.COMPLETED.value:
                    root_agent = await repo.mark_agent_resumed(root_agent.id, self.task.run_id)

            sub_agents = sorted(
                [ag for ag in existing_agents if ag.id != root_agent.id],
                key=lambda x: (x.depth, x.created_at),
            )
            for sub in sub_agents:
                if sub.status == AgentStatus.COMPLETED.value and sub.result_json is not None:
                    cached = AgentResult.model_validate(sub.result_json)
                    self._agent_tasks[sub.id] = asyncio.create_task(
                        _completed_result_coro(cached),
                        name=f"reused-subagent-{sub.id[:8]}",
                    )
                    async with self.db.session() as session:
                        await AgentdRepository(session).record_event(
                            task_id=self.task.id,
                            run_id=self.task.run_id,
                            agent_id=sub.id,
                            event_type=EventType.RECOVERY,
                            payload={
                                "action": "subagent_reused_from_checkpoint",
                                "role": sub.role,
                                "depth": sub.depth,
                                "tokens_used": sub.tokens_used,
                            },
                            auto_commit=True,
                        )
                elif sub.status == AgentStatus.FAILED.value and sub.result_json is not None:
                    cached_fail = AgentResult.model_validate(sub.result_json)
                    self._agent_tasks[sub.id] = asyncio.create_task(
                        _completed_result_coro(cached_fail),
                        name=f"failed-subagent-{sub.id[:8]}",
                    )
                else:
                    async with self.db.session() as session:
                        resumed_sub = await AgentdRepository(session).mark_agent_resumed(
                            sub.id,
                            self.task.run_id,
                        )
                    bg_task = asyncio.create_task(
                        self._agent_coro_factory(resumed_sub),
                        name=f"resumed-subagent-{resumed_sub.role}-{resumed_sub.id[:8]}",
                    )
                    self._agent_tasks[resumed_sub.id] = bg_task

            return root_agent

    def register_root_task(self, agent_id: str, task_handle: asyncio.Task[AgentResult]) -> None:
        self._agent_tasks[agent_id] = task_handle

    async def save_checkpoint(
        self,
        agent_id: str,
        messages: list[AgentMessage],
        step_number: int,
        emit_event: bool = False,
    ) -> None:
        async with self._lock:
            self._raise_if_halted()
            async with self.db.session() as session:
                await AgentdRepository(session).save_agent_checkpoint(
                    agent_id=agent_id,
                    run_id=self.task.run_id,
                    messages=messages,
                    step_number=step_number,
                    emit_event=emit_event,
                )

    async def check_pre_step_budget(self, step: int) -> None:
        async with self._lock:
            self._raise_if_halted()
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
        async with self._lock:
            self._raise_if_halted()

            async with self.db.session() as session:
                repo = AgentdRepository(session)
                total_task_tokens, agent_tokens = await repo.record_step_usage(
                    task_id=self.task.id,
                    agent_id=agent_id,
                    tokens_delta=llm_resp.total_tokens,
                    step_number=step,
                    model_name=llm_resp.model,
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

    async def _await_operator_approval(
        self,
        caller_agent: AgentModel,
        tool_name: str,
        arguments: dict[str, Any],
        reason: str,
    ) -> None:
        self._raise_if_halted()
        async with self._lock:
            async with self.db.session() as session:
                repo = AgentdRepository(session)
                existing_approved = await repo.find_reusable_approval(
                    task_id=self.task.id,
                    agent_id=caller_agent.id,
                    tool_name=tool_name,
                )
                if existing_approved is not None:
                    return

                approval = await repo.create_approval_request(
                    task_id=self.task.id,
                    run_id=self.task.run_id,
                    agent_id=caller_agent.id,
                    tool_name=tool_name,
                    arguments=arguments,
                    reason=reason,
                )
                wait_ev = asyncio.Event()
                self._approval_waiters[approval.id] = wait_ev

        try:
            # Double-check DB in case approval arrived right as waiter was registered
            async with self.db.session() as session:
                latest_approvals = await AgentdRepository(session).list_approvals_for_task(
                    self.task.id
                )
                for appr in latest_approvals:
                    if appr.id == approval.id and appr.status == ApprovalStatus.APPROVED.value:
                        wait_ev.set()

            await asyncio.wait_for(
                wait_ev.wait(),
                timeout=self.settings.approval_timeout_seconds,
            )
            self._raise_if_halted()
        except TimeoutError as exc:
            raise AgentTimeoutError(
                f"Timed out waiting {self.settings.approval_timeout_seconds}s for operator approval."
            ) from exc
        finally:
            self._approval_waiters.pop(approval.id, None)

    async def execute_tool_call(
        self,
        caller_agent: AgentModel,
        call: ToolCallRequest,
    ) -> ToolCallResult:
        self._raise_if_halted()
        start = time.perf_counter()
        if call.name == "spawn_agent":
            result = await self._handle_spawn_agent(caller_agent, call)
        elif call.name == "wait_for":
            result = await self._handle_wait_for(caller_agent, call)
        elif call.name == "write_workspace_file":
            result = await self._handle_write_workspace_file(caller_agent, call)
        elif call.name == "run_shell":
            result = await self._handle_run_shell(caller_agent, call)
        elif call.name == "browser_test_login":
            result = await self._handle_browser_test_login(caller_agent, call)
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

    async def _handle_run_shell(
        self,
        caller_agent: AgentModel,
        call: ToolCallRequest,
    ) -> ToolCallResult:
        try:
            args = RunShellArgs.model_validate(call.arguments)
        except ValidationError as exc:
            return ToolCallResult(
                tool_call_id=call.id,
                tool_name=call.name,
                ok=False,
                output={"error": f"Invalid arguments: {exc}"},
            )

        await self._await_operator_approval(
            caller_agent=caller_agent,
            tool_name=call.name,
            arguments=args.model_dump(),
            reason=f"Sandboxed Docker shell command requires approval: {args.command[:120]}",
        )

        ws_root = (
            Path(caller_agent.workspace_path).resolve()
            if caller_agent.workspace_path
            else self.create_isolated_workspace(caller_agent.id)
        )
        try:
            sbx_res = await self.sandbox_runner.run_shell(
                task_id=self.task.id,
                workspace_dir=ws_root,
                command=args.command,
            )
            return ToolCallResult(
                tool_call_id=call.id,
                tool_name=call.name,
                ok=(sbx_res.exit_code == 0 and not sbx_res.timed_out),
                output=sbx_res.model_dump(),
            )
        except Exception as exc:
            return ToolCallResult(
                tool_call_id=call.id,
                tool_name=call.name,
                ok=False,
                output={"error": f"Docker sandbox execution error: {exc}"},
            )

    async def _handle_browser_test_login(
        self,
        caller_agent: AgentModel,
        call: ToolCallRequest,
    ) -> ToolCallResult:
        try:
            args = BrowserTestLoginArgs.model_validate(call.arguments)
        except ValidationError as exc:
            return ToolCallResult(
                tool_call_id=call.id,
                tool_name=call.name,
                ok=False,
                output={"error": f"Invalid arguments: {exc}"},
            )

        await self._await_operator_approval(
            caller_agent=caller_agent,
            tool_name=call.name,
            arguments=args.model_dump(),
            reason=(
                f"Opening Cốc Cốc browser on host screen to test '{args.html_path}' "
                f"(email={args.email}) requires operator approval."
            ),
        )

        ws_root = (
            Path(caller_agent.workspace_path).resolve()
            if caller_agent.workspace_path
            else self.create_isolated_workspace(caller_agent.id)
        )
        task_ws_root = (self.settings.data_dir / "workspaces" / self.task.id).resolve()
        try:
            b_res = await self.browser_tester.test_login_page(
                task_id=self.task.id,
                caller_workspace=ws_root,
                task_workspaces_root=task_ws_root,
                html_path=args.html_path,
                email=args.email,
                password=args.password,
            )
            return ToolCallResult(
                tool_call_id=call.id,
                tool_name=call.name,
                ok=b_res.ok,
                output=b_res.model_dump(),
            )
        except Exception as exc:
            return ToolCallResult(
                tool_call_id=call.id,
                tool_name=call.name,
                ok=False,
                output={"error": f"Browser login test error: {exc}"},
            )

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
            self._raise_if_halted()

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
                eff_max_steps = min(role_spec.max_steps, self.settings.default_agent_max_steps, 20)
                child_agent = await repo.create_agent(
                    agent_id=child_id,
                    task_id=self.task.id,
                    run_id=self.task.run_id,
                    role=role_spec.name,
                    goal=args.goal,
                    parent_id=caller_agent.id,
                    depth=child_depth,
                    workspace_path=str(ws),
                    model=self.settings.llm_model,
                    max_steps=eff_max_steps,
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
                self._raise_if_halted()
                raise
            except (BudgetExceededError, TaskKilledError):
                self._raise_if_halted()
                raise

            self._raise_if_halted()
            structured_results[target_id] = res

        out = WaitForOutput(results=structured_results)
        return ToolCallResult(
            tool_call_id=call.id,
            tool_name=call.name,
            ok=True,
            output=out.model_dump(mode="json"),
        )

    async def _handle_write_workspace_file(
        self,
        caller_agent: AgentModel,
        call: ToolCallRequest,
    ) -> ToolCallResult:
        try:
            args = WriteWorkspaceFileArgs.model_validate(call.arguments)
        except ValidationError as exc:
            return ToolCallResult(
                tool_call_id=call.id,
                tool_name=call.name,
                ok=False,
                output={"error": f"Invalid arguments: {exc}"},
            )

        ws_root = (
            Path(caller_agent.workspace_path).resolve()
            if caller_agent.workspace_path
            else self.create_isolated_workspace(caller_agent.id)
        )
        candidate = (ws_root / args.filename).resolve()
        if not candidate.is_relative_to(ws_root) or candidate == ws_root:
            return ToolCallResult(
                tool_call_id=call.id,
                tool_name=call.name,
                ok=False,
                output={
                    "error": f"Path '{args.filename}' escapes agent workspace boundary.",
                    "limit_violated": "workspace_jail",
                },
            )

        candidate.parent.mkdir(parents=True, exist_ok=True)
        candidate.write_text(args.content, encoding="utf-8")
        return ToolCallResult(
            tool_call_id=call.id,
            tool_name=call.name,
            ok=True,
            output={
                "artifact_path": candidate.as_posix(),
                "filename": args.filename,
                "bytes_written": len(args.content.encode("utf-8")),
            },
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

    async def shutdown_tree(
        self,
        reason: str = "Task execution concluded",
        preserve_for_resume: bool = False,
    ) -> None:
        await self.sandbox_runner.kill_all_for_task(self.task.id)
        await self.browser_tester.abort_task_browsers(self.task.id)
        current = asyncio.current_task()
        children = [t for t in self._agent_tasks.values() if t is not current]
        for t in children:
            if not t.done():
                t.cancel()
        if children:
            await asyncio.gather(*children, return_exceptions=True)

        if not preserve_for_resume:
            async with self.db.session() as session:
                await AgentdRepository(session).cancel_active_agents_for_task(
                    task_id=self.task.id,
                    reason=reason,
                )
