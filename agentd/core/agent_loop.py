"""Bounded multi-agent execution loop enforced by the daemon."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

from agentd.config import RolesRegistry, Settings
from agentd.core.llm_client import FINAL_PREFIX, LLMClient
from agentd.core.tree_runtime import (
    AgentLoopError,
    AgentTimeoutError,
    BudgetExceededError,
    MaxStepsExceededError,
    TaskTreeCoordinator,
)
from agentd.db.models import AgentModel, TaskModel
from agentd.db.repository import AgentdRepository
from agentd.db.session import DatabaseManager
from agentd.schemas.agent import AgentMessage, AgentResult, AgentStatus


class SingleAgentRunner:
    """Executes the supervisor and any spawned sub-agents within a TaskTreeCoordinator."""

    def __init__(
        self,
        db: DatabaseManager,
        roles_registry: RolesRegistry,
        llm_client: LLMClient,
        settings: Settings,
    ) -> None:
        self.db = db
        self.roles_registry = roles_registry
        self.llm_client = llm_client
        self.settings = settings

    async def run_supervisor(self, task: TaskModel) -> AgentResult:
        coordinator = TaskTreeCoordinator(
            task=task,
            db=self.db,
            roles_registry=self.roles_registry,
            settings=self.settings,
            agent_coro_factory=lambda child: self._run_subagent_safe(child, coordinator),
        )
        root_agent = await coordinator.create_root_agent(role="supervisor")
        current = asyncio.current_task()
        if current is not None:
            coordinator.register_root_task(root_agent.id, current)  # type: ignore[arg-type]

        try:
            result = await self._execute_agent_loop(root_agent, coordinator)
            if coordinator.abort_error is not None:
                raise coordinator.abort_error
            return result
        except asyncio.CancelledError:
            if coordinator.abort_error is not None:
                await self._mark_agent_status(
                    root_agent.id,
                    AgentStatus.CANCELLED,
                    str(coordinator.abort_error),
                    0,
                    0,
                )
                raise coordinator.abort_error from None
            raise
        finally:
            await coordinator.shutdown_tree(reason="Parent task finished")

    async def _run_subagent_safe(
        self,
        agent: AgentModel,
        coordinator: TaskTreeCoordinator,
    ) -> AgentResult:
        """Runs a spawned sub-agent; returns structured failure result on local error, re-raises tree abort."""
        try:
            return await self._execute_agent_loop(agent, coordinator)
        except BudgetExceededError:
            raise
        except asyncio.CancelledError:
            await self._mark_agent_status(
                agent.id,
                AgentStatus.CANCELLED,
                "Cancelled because task agent tree was halted.",
                agent.tokens_used,
                agent.steps_taken,
            )
            raise
        except AgentLoopError as exc:
            if coordinator.abort_error is not None:
                raise coordinator.abort_error from exc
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

        messages: list[AgentMessage] = [
            AgentMessage(role="system", content=role_spec.system_prompt, step=0),
            AgentMessage(role="user", content=agent.goal or coordinator.task.goal, step=0),
        ]

        agent_tokens = 0
        steps_completed = 0

        try:
            async with asyncio.timeout(timeout_seconds):
                for step in range(1, max_steps + 1):
                    await coordinator.check_pre_step_budget(step)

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

                    if llm_resp.tool_calls:
                        for tc in llm_resp.tool_calls:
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
                        continue

                    if llm_resp.is_final:
                        clean_summary = llm_resp.content.removeprefix(FINAL_PREFIX).strip()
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

                    messages.append(
                        AgentMessage(
                            role="user",
                            content="Continue reasoning and provide FINAL_ANSWER: when complete.",
                            step=step,
                        )
                    )

                raise MaxStepsExceededError(
                    f"Agent '{role_spec.name}' reached max_steps={max_steps} without finalizing."
                )

        except TimeoutError as exc:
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
        return [artifact_path.as_posix()]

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
