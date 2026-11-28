"""Bounded single-agent execution loop enforced by the daemon."""

from __future__ import annotations

import asyncio

from agentd.config import RolesRegistry, Settings
from agentd.core.llm_client import FINAL_PREFIX, LLMClient
from agentd.db.models import TaskModel
from agentd.db.repository import AgentdRepository
from agentd.db.session import DatabaseManager
from agentd.schemas.agent import AgentMessage, AgentResult, AgentStatus
from agentd.schemas.event import EventType


class AgentLoopError(RuntimeError):
    """Base error for daemon-enforced agent loop failures."""


class BudgetExceededError(AgentLoopError):
    """Raised when task token usage reaches or exceeds the configured token budget."""


class AgentTimeoutError(AgentLoopError):
    """Raised when an agent exceeds its wall-clock timeout."""


class MaxStepsExceededError(AgentLoopError):
    """Raised when an agent exhausts max_steps without producing a final result."""


class SingleAgentRunner:
    """Executes one agent loop with strict max_steps, timeout, and token_budget bounds."""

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
        role_spec = self.roles_registry.get("supervisor")
        max_steps = min(role_spec.max_steps, self.settings.default_agent_max_steps, 20)
        timeout_seconds = min(
            role_spec.timeout_seconds,
            self.settings.default_agent_timeout_seconds,
        )
        token_budget = task.token_budget

        async with self.db.session() as session:
            repo = AgentdRepository(session)
            agent = await repo.create_agent(
                task_id=task.id,
                run_id=task.run_id,
                role=role_spec.name,
                parent_id=None,
                depth=0,
            )
            agent_id = agent.id

        messages: list[AgentMessage] = [
            AgentMessage(role="system", content=role_spec.system_prompt, step=0),
            AgentMessage(role="user", content=task.goal, step=0),
        ]

        agent_tokens = 0
        steps_completed = 0

        try:
            async with asyncio.timeout(timeout_seconds):
                for step in range(1, max_steps + 1):
                    # Pre-call budget check enforced by daemon
                    async with self.db.session() as session:
                        current_task = await AgentdRepository(session).resolve_task(task.id)
                        if current_task and current_task.total_tokens >= token_budget:
                            raise BudgetExceededError(
                                f"Token budget exhausted prior to step {step} "
                                f"({current_task.total_tokens}/{token_budget} tokens)."
                            )

                    llm_resp = await self.llm_client.generate(
                        messages=messages,
                        step=step,
                        max_steps=max_steps,
                    )
                    steps_completed = step

                    async with self.db.session() as session:
                        repo = AgentdRepository(session)
                        total_task_tokens, agent_tokens = await repo.record_step_usage(
                            task_id=task.id,
                            agent_id=agent_id,
                            tokens_delta=llm_resp.total_tokens,
                            step_number=step,
                        )
                        await repo.record_event(
                            task_id=task.id,
                            run_id=task.run_id,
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
                                "token_budget": token_budget,
                                "latency_ms": llm_resp.latency_ms,
                                "is_final": llm_resp.is_final,
                                "content_preview": llm_resp.content[:300],
                            },
                            auto_commit=True,
                        )

                    if total_task_tokens > token_budget:
                        async with self.db.session() as session:
                            repo = AgentdRepository(session)
                            await repo.record_event(
                                task_id=task.id,
                                run_id=task.run_id,
                                agent_id=agent_id,
                                event_type=EventType.BUDGET_EXCEEDED,
                                payload={
                                    "step": step,
                                    "total_tokens": total_task_tokens,
                                    "token_budget": token_budget,
                                },
                                auto_commit=True,
                            )
                        raise BudgetExceededError(
                            f"Task exceeded token budget ({total_task_tokens}/{token_budget} tokens)."
                        )

                    messages.append(
                        AgentMessage(
                            role="assistant",
                            content=llm_resp.content,
                            step=step,
                        )
                    )

                    if llm_resp.is_final:
                        clean_summary = llm_resp.content.removeprefix(FINAL_PREFIX).strip()
                        result = AgentResult(
                            status="completed",
                            summary=clean_summary,
                            artifacts=[],
                            tokens_used=agent_tokens,
                            steps_taken=steps_completed,
                        )
                        async with self.db.session() as session:
                            await AgentdRepository(session).finish_agent(
                                agent_id=agent_id,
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
            err_msg = f"Agent '{role_spec.name}' timed out after {timeout_seconds}s."
            await self._mark_agent_failed(agent_id, err_msg, agent_tokens, steps_completed)
            raise AgentTimeoutError(err_msg) from exc
        except AgentLoopError as exc:
            await self._mark_agent_failed(agent_id, str(exc), agent_tokens, steps_completed)
            raise
        except Exception as exc:
            err_msg = f"Unexpected agent error: {exc}"
            await self._mark_agent_failed(agent_id, err_msg, agent_tokens, steps_completed)
            raise AgentLoopError(err_msg) from exc

    async def _mark_agent_failed(
        self,
        agent_id: str,
        reason: str,
        tokens_used: int,
        steps_taken: int,
    ) -> None:
        failed_result = AgentResult(
            status="failed",
            summary=reason,
            artifacts=[],
            tokens_used=tokens_used,
            steps_taken=steps_taken,
        )
        async with self.db.session() as session:
            await AgentdRepository(session).finish_agent(
                agent_id=agent_id,
                status=AgentStatus.FAILED,
                result=failed_result,
            )
