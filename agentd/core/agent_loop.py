"""Bounded multi-agent execution loop with durable checkpoints, approval support, and kill switch."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Callable
from pathlib import Path

from agentd.config import RolesRegistry, Settings
from agentd.core.browser_tester import BrowserTester
from agentd.core.llm_client import FINAL_PREFIX, LLMClient
from agentd.core.sandbox import SandboxRunner
from agentd.core.tree_runtime import (
    AgentLoopError,
    AgentTimeoutError,
    BudgetExceededError,
    MaxStepsExceededError,
    TaskKilledError,
    TaskTreeCoordinator,
)
from agentd.db.models import AgentModel, TaskModel
from agentd.db.repository import AgentdRepository
from agentd.db.session import DatabaseManager
from agentd.schemas.agent import AgentMessage, AgentResult, AgentStatus, ToolCallRequest


class SingleAgentRunner:
    """Executes the supervisor and spawned sub-agents with durable step checkpoints."""

    def __init__(
        self,
        db: DatabaseManager,
        roles_registry: RolesRegistry,
        llm_client: LLMClient,
        settings: Settings,
        sandbox_runner: SandboxRunner | None = None,
        browser_tester: BrowserTester | None = None,
        on_coordinator_ready: Callable[[TaskTreeCoordinator], None] | None = None,
    ) -> None:
        self.db = db
        self.roles_registry = roles_registry
        self.llm_client = llm_client
        self.settings = settings
        self.sandbox_runner = sandbox_runner
        self.browser_tester = browser_tester
        self.on_coordinator_ready = on_coordinator_ready

    async def run_supervisor(self, task: TaskModel) -> AgentResult:
        coordinator = TaskTreeCoordinator(
            task=task,
            db=self.db,
            roles_registry=self.roles_registry,
            settings=self.settings,
            agent_coro_factory=lambda child: self._run_subagent_safe(child, coordinator),
            sandbox_runner=self.sandbox_runner,
            browser_tester=self.browser_tester,
        )
        if self.on_coordinator_ready is not None:
            self.on_coordinator_ready(coordinator)

        root_agent = await coordinator.initialize_or_resume_root(role="supervisor")
        if root_agent.status == AgentStatus.COMPLETED.value and root_agent.result_json is not None:
            return AgentResult.model_validate(root_agent.result_json)

        current = asyncio.current_task()
        if current is not None:
            coordinator.register_root_task(root_agent.id, current)  # type: ignore[arg-type]

        daemon_interrupted = False
        try:
            result = await self._execute_agent_loop(root_agent, coordinator)
            coordinator._raise_if_halted()  # noqa: SLF001
            return result
        except asyncio.CancelledError:
            if coordinator.killed_error is not None:
                raise coordinator.killed_error from None
            if coordinator.abort_error is not None:
                await self._mark_agent_status(
                    root_agent.id,
                    AgentStatus.CANCELLED,
                    str(coordinator.abort_error),
                    root_agent.tokens_used,
                    root_agent.steps_taken,
                )
                raise coordinator.abort_error from None
            daemon_interrupted = True
            raise
        finally:
            await coordinator.shutdown_tree(
                reason="Parent task finished",
                preserve_for_resume=daemon_interrupted,
            )

    async def _run_subagent_safe(
        self,
        agent: AgentModel,
        coordinator: TaskTreeCoordinator,
    ) -> AgentResult:
        try:
            return await self._execute_agent_loop(agent, coordinator)
        except (BudgetExceededError, TaskKilledError):
            raise
        except asyncio.CancelledError:
            if coordinator.abort_error is not None or coordinator.killed_error is not None:
                reason = str(coordinator.killed_error or coordinator.abort_error)
                await self._mark_agent_status(
                    agent.id,
                    AgentStatus.CANCELLED,
                    reason,
                    agent.tokens_used,
                    agent.steps_taken,
                )
            raise
        except AgentLoopError as exc:
            coordinator._raise_if_halted()  # noqa: SLF001
            return AgentResult(
                status="failed",
                summary=str(exc),
                artifacts=[],
                tokens_used=agent.tokens_used,
                steps_taken=agent.steps_taken,
            )

    async def _execute_agent_loop(
        self,
        agent: AgentModel,
        coordinator: TaskTreeCoordinator,
    ) -> AgentResult:
        role_spec = self.roles_registry.get(agent.role)
        max_steps = min(role_spec.max_steps, self.settings.default_agent_max_steps, 20)
        timeout_seconds = min(
            role_spec.timeout_seconds,
            self.settings.default_agent_timeout_seconds,
        )
        can_spawn_more = agent.depth < self.settings.max_depth

        if agent.messages_json:
            messages = [AgentMessage.model_validate(m) for m in agent.messages_json]
            steps_completed = agent.steps_taken
        else:
            messages = [
                AgentMessage(role="system", content=role_spec.system_prompt, step=0),
                AgentMessage(role="user", content=agent.goal or coordinator.task.goal, step=0),
            ]
            steps_completed = 0
            await coordinator.save_checkpoint(agent.id, messages, step_number=0, emit_event=False)

        agent_tokens = agent.tokens_used

        try:
            pending_final = await self._replay_incomplete_step_if_needed(
                agent=agent,
                coordinator=coordinator,
                messages=messages,
                steps_completed=steps_completed,
                agent_tokens=agent_tokens,
            )
            if pending_final is not None:
                return pending_final

            for step in range(steps_completed + 1, max_steps + 1):
                await coordinator.check_pre_step_budget(step)

                async with asyncio.timeout(timeout_seconds):
                    llm_resp = await self.llm_client.generate(
                        messages=messages,
                        step=step,
                        max_steps=max_steps,
                        role=agent.role,
                        depth=agent.depth,
                        tools_enabled=can_spawn_more,
                    )

                steps_completed = step
                agent_tokens = await coordinator.record_step_and_enforce_budget(
                    agent_id=agent.id,
                    step=step,
                    max_steps=max_steps,
                    llm_resp=llm_resp,
                )

                messages.append(
                    AgentMessage(
                        role="assistant",
                        content=llm_resp.content,
                        step=step,
                        tool_calls=llm_resp.tool_calls,
                    )
                )
                await coordinator.save_checkpoint(
                    agent.id,
                    messages,
                    step_number=step,
                    emit_event=True,
                )

                if llm_resp.tool_calls:
                    await self._execute_and_checkpoint_tools(
                        agent=agent,
                        coordinator=coordinator,
                        messages=messages,
                        tool_calls=llm_resp.tool_calls,
                        step=step,
                    )
                    continue

                if llm_resp.is_final:
                    return await self._finalize_completed_agent(
                        agent=agent,
                        raw_content=llm_resp.content,
                        agent_tokens=agent_tokens,
                        steps_completed=steps_completed,
                    )

                messages.append(
                    AgentMessage(
                        role="user",
                        content="Continue reasoning and provide FINAL_ANSWER: when complete.",
                        step=step,
                    )
                )
                await coordinator.save_checkpoint(
                    agent.id,
                    messages,
                    step_number=step,
                    emit_event=False,
                )

            raise MaxStepsExceededError(
                f"Agent '{role_spec.name}' reached max_steps={max_steps} without finalizing."
            )

        except TimeoutError as exc:
            if coordinator.killed_error is not None:
                raise coordinator.killed_error from exc
            if coordinator.abort_error is not None:
                await self._mark_agent_status(
                    agent.id,
                    AgentStatus.CANCELLED,
                    str(coordinator.abort_error),
                    agent_tokens,
                    steps_completed,
                )
                raise coordinator.abort_error from exc
            err_msg = f"Agent '{role_spec.name}' timed out after {timeout_seconds}s."
            await self._mark_agent_status(
                agent.id,
                AgentStatus.FAILED,
                err_msg,
                agent_tokens,
                steps_completed,
            )
            raise AgentTimeoutError(err_msg) from exc
        except TaskKilledError:
            raise
        except asyncio.CancelledError:
            raise
        except AgentLoopError as exc:
            await self._mark_agent_status(
                agent.id,
                AgentStatus.FAILED,
                str(exc),
                agent_tokens,
                steps_completed,
            )
            raise
        except Exception as exc:
            err_msg = f"Unexpected agent error: {exc}"
            await self._mark_agent_status(
                agent.id,
                AgentStatus.FAILED,
                err_msg,
                agent_tokens,
                steps_completed,
            )
            raise AgentLoopError(err_msg) from exc

    async def _replay_incomplete_step_if_needed(
        self,
        agent: AgentModel,
        coordinator: TaskTreeCoordinator,
        messages: list[AgentMessage],
        steps_completed: int,
        agent_tokens: int,
    ) -> AgentResult | None:
        if not messages or steps_completed == 0:
            return None

        last_assistant_idx: int | None = None
        for idx in range(len(messages) - 1, -1, -1):
            if messages[idx].role == "assistant":
                last_assistant_idx = idx
                break

        if last_assistant_idx is None:
            return None

        last_assistant = messages[last_assistant_idx]
        if last_assistant.tool_calls:
            done_ids = {
                m.tool_call_id
                for m in messages[last_assistant_idx + 1 :]
                if m.role == "tool" and m.tool_call_id
            }
            pending_calls = [tc for tc in last_assistant.tool_calls if tc.id not in done_ids]
            if pending_calls:
                await self._execute_and_checkpoint_tools(
                    agent=agent,
                    coordinator=coordinator,
                    messages=messages,
                    tool_calls=pending_calls,
                    step=steps_completed,
                )
            return None

        if messages[-1].role == "assistant":
            if last_assistant.content.startswith(FINAL_PREFIX):
                return await self._finalize_completed_agent(
                    agent=agent,
                    raw_content=last_assistant.content,
                    agent_tokens=agent_tokens,
                    steps_completed=steps_completed,
                )
            messages.append(
                AgentMessage(
                    role="user",
                    content="Continue reasoning and provide FINAL_ANSWER: when complete.",
                    step=steps_completed,
                )
            )
            await coordinator.save_checkpoint(
                agent.id,
                messages,
                step_number=steps_completed,
                emit_event=False,
            )
        return None

    async def _execute_and_checkpoint_tools(
        self,
        agent: AgentModel,
        coordinator: TaskTreeCoordinator,
        messages: list[AgentMessage],
        tool_calls: list[ToolCallRequest],
        step: int,
    ) -> None:
        for tc in tool_calls:
            tool_res = await coordinator.execute_tool_call(agent, tc)
            messages.append(
                AgentMessage(
                    role="tool",
                    tool_call_id=tc.id,
                    content=json.dumps(
                        tool_res.model_dump(mode="json"),
                        ensure_ascii=False,
                    ),
                    step=step,
                )
            )
            await coordinator.save_checkpoint(
                agent.id,
                messages,
                step_number=step,
                emit_event=False,
            )

    async def _finalize_completed_agent(
        self,
        agent: AgentModel,
        raw_content: str,
        agent_tokens: int,
        steps_completed: int,
    ) -> AgentResult:
        clean_summary = raw_content.removeprefix(FINAL_PREFIX).strip()
        artifacts = self._write_workspace_summary_artifact(
            agent=agent,
            summary=clean_summary,
        )
        result = AgentResult(
            status="completed",
            summary=clean_summary,
            artifacts=artifacts,
            tokens_used=agent_tokens,
            steps_taken=steps_completed,
        )
        async with self.db.session() as session:
            await AgentdRepository(session).finish_agent(
                agent_id=agent.id,
                status=AgentStatus.COMPLETED,
                result=result,
            )
        return result

    def _write_workspace_summary_artifact(
        self,
        agent: AgentModel,
        summary: str,
    ) -> list[str]:
        if not agent.workspace_path:
            return []
        ws_dir = Path(agent.workspace_path)
        ws_dir.mkdir(parents=True, exist_ok=True)
        artifact_path = ws_dir / "summary.md"
        artifact_path.write_text(
            f"# Agent Summary ({agent.role})\n\n- Agent ID: `{agent.id}`\n- Depth: `{agent.depth}`\n\n{summary}\n",
            encoding="utf-8",
        )
        return [p.as_posix() for p in sorted(ws_dir.rglob("*")) if p.is_file()]

    async def _mark_agent_status(
        self,
        agent_id: str,
        status: AgentStatus,
        reason: str,
        tokens_used: int,
        steps_taken: int,
    ) -> None:
        res_status = "cancelled" if status == AgentStatus.CANCELLED else "failed"
        failed_result = AgentResult(
            status=res_status,
            summary=reason,
            artifacts=[],
            tokens_used=tokens_used,
            steps_taken=steps_taken,
        )
        async with self.db.session() as session:
            await AgentdRepository(session).finish_agent(
                agent_id=agent_id,
                status=status,
                result=failed_result,
            )
