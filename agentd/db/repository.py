"""Async repository methods for tasks, agents, and structured events."""

from __future__ import annotations

import uuid
from typing import Any

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from agentd.db.models import AgentModel, ApprovalModel, EventModel, TaskModel, utc_now
from agentd.schemas.agent import AgentMessage, AgentResult, AgentStatus
from agentd.schemas.event import EventType
from agentd.schemas.task import ApprovalStatus, TaskStatus


class AmbiguousTaskPrefixError(ValueError):
    """Raised when a short task ID prefix matches more than one task."""


class AgentdRepository:
    """Encapsulates async persistence operations within a unit-of-work session."""

    def __init__(self, session: AsyncSession) -> None:
        self.session = session

    async def create_task(self, goal: str, token_budget: int) -> TaskModel:
        now = utc_now()
        task_id = str(uuid.uuid4())
        run_id = str(uuid.uuid4())
        task = TaskModel(
            id=task_id,
            run_id=run_id,
            goal=goal,
            status=TaskStatus.QUEUED.value,
            token_budget=token_budget,
            total_tokens=0,
            created_at=now,
            updated_at=now,
        )
        self.session.add(task)
        await self.session.flush()
        await self.record_event(
            task_id=task.id,
            run_id=task.run_id,
            event_type=EventType.TASK_STATUS,
            payload={"status": TaskStatus.QUEUED.value, "token_budget": token_budget},
        )
        await self.session.commit()
        await self.session.refresh(task)
        return task

    async def resolve_task(self, task_id_or_prefix: str) -> TaskModel | None:
        exact = await self.session.get(TaskModel, task_id_or_prefix)
        if exact is not None:
            return exact

        stmt = (
            select(TaskModel)
            .where(TaskModel.id.startswith(task_id_or_prefix))
            .limit(2)
        )
        matches = list((await self.session.scalars(stmt)).all())
        if len(matches) > 1:
            raise AmbiguousTaskPrefixError(
                f"Task prefix '{task_id_or_prefix}' is ambiguous; provide more characters."
            )
        return matches[0] if matches else None

    async def list_tasks(self, limit: int = 50) -> list[TaskModel]:
        stmt = select(TaskModel).order_by(TaskModel.created_at.desc()).limit(limit)
        return list((await self.session.scalars(stmt)).all())

    async def claim_next_queued_task(self) -> TaskModel | None:
        stmt = (
            select(TaskModel)
            .where(TaskModel.status == TaskStatus.QUEUED.value)
            .order_by(TaskModel.created_at.asc())
            .limit(1)
        )
        task = (await self.session.scalars(stmt)).first()
        if task is None:
            return None

        now = utc_now()
        task.status = TaskStatus.RUNNING.value
        if task.started_at is None:
            task.started_at = now
        task.updated_at = now
        await self.record_event(
            task_id=task.id,
            run_id=task.run_id,
            event_type=EventType.TASK_STATUS,
            payload={
                "status": TaskStatus.RUNNING.value,
                "resume_count": task.resume_count,
            },
        )
        await self.session.commit()
        await self.session.refresh(task)
        return task

    async def recover_interrupted_tasks(self, max_resumes: int = 3) -> list[TaskModel]:
        """Finds tasks left in `running` state after an unclean daemon stop and re-queues or aborts them."""
        stmt = (
            select(TaskModel)
            .where(TaskModel.status == TaskStatus.RUNNING.value)
            .order_by(TaskModel.created_at.asc())
        )
        interrupted = list((await self.session.scalars(stmt)).all())
        if not interrupted:
            return []

        now = utc_now()
        requeued: list[TaskModel] = []
        for task in interrupted:
            if task.resume_count >= max_resumes:
                reason = (
                    f"Task aborted: exceeded max_task_resumes={max_resumes} "
                    "across daemon restarts (crash-loop protection)."
                )
                task.status = TaskStatus.FAILED.value
                task.error_message = reason
                task.completed_at = now
                task.updated_at = now
                await self.cancel_active_agents_for_task(task.id, reason=reason)
                await self.record_event(
                    task_id=task.id,
                    run_id=task.run_id,
                    event_type=EventType.ERROR,
                    payload={
                        "action": "crash_loop_aborted",
                        "resume_count": task.resume_count,
                        "max_resumes": max_resumes,
                        "error": reason,
                    },
                )
                continue

            previous_run_id = task.run_id
            new_run_id = str(uuid.uuid4())
            task.run_id = new_run_id
            task.resume_count += 1
            task.status = TaskStatus.QUEUED.value
            task.updated_at = now
            await self.record_event(
                task_id=task.id,
                run_id=new_run_id,
                event_type=EventType.RECOVERY,
                payload={
                    "action": "task_recovered_after_restart",
                    "previous_run_id": previous_run_id,
                    "new_run_id": new_run_id,
                    "resume_count": task.resume_count,
                    "preserved_tokens": task.total_tokens,
                    "token_budget": task.token_budget,
                },
            )
            requeued.append(task)
        await self.session.commit()
        for task in requeued:
            await self.session.refresh(task)
        return requeued

    async def complete_task(self, task_id: str, summary: str, total_tokens: int) -> TaskModel:
        task = await self.session.get(TaskModel, task_id)
        if task is None:
            raise ValueError(f"Task '{task_id}' not found")
        now = utc_now()
        task.status = TaskStatus.COMPLETED.value
        task.result_summary = summary
        task.total_tokens = total_tokens
        task.completed_at = now
        task.updated_at = now
        await self.record_event(
            task_id=task.id,
            run_id=task.run_id,
            event_type=EventType.TASK_STATUS,
            payload={
                "status": TaskStatus.COMPLETED.value,
                "total_tokens": total_tokens,
                "summary": summary,
            },
        )
        await self.session.commit()
        await self.session.refresh(task)
        return task

    async def fail_task(
        self,
        task_id: str,
        error_message: str,
        total_tokens: int,
        event_type: EventType = EventType.ERROR,
    ) -> TaskModel:
        task = await self.session.get(TaskModel, task_id)
        if task is None:
            raise ValueError(f"Task '{task_id}' not found")
        now = utc_now()
        task.status = TaskStatus.FAILED.value
        task.error_message = error_message
        task.total_tokens = total_tokens
        task.completed_at = now
        task.updated_at = now
        await self.record_event(
            task_id=task.id,
            run_id=task.run_id,
            event_type=event_type,
            payload={
                "status": TaskStatus.FAILED.value,
                "error": error_message,
                "total_tokens": total_tokens,
            },
        )
        await self.session.commit()
        await self.session.refresh(task)
        return task

    async def create_agent(
        self,
        task_id: str,
        run_id: str,
        role: str,
        goal: str = "",
        parent_id: str | None = None,
        depth: int = 0,
        workspace_path: str | None = None,
        agent_id: str | None = None,
        model: str = "",
        max_steps: int = 8,
    ) -> AgentModel:
        agent = AgentModel(
            id=agent_id or str(uuid.uuid4()),
            task_id=task_id,
            run_id=run_id,
            role=role,
            model=model,
            goal=goal,
            parent_id=parent_id,
            depth=depth,
            status=AgentStatus.ACTIVE.value,
            tokens_used=0,
            steps_taken=0,
            max_steps=max_steps,
            workspace_path=workspace_path,
            created_at=utc_now(),
        )
        self.session.add(agent)
        await self.session.flush()
        await self.record_event(
            task_id=task_id,
            run_id=run_id,
            agent_id=agent.id,
            event_type=EventType.AGENT_STATUS,
            payload={
                "status": AgentStatus.ACTIVE.value,
                "role": role,
                "model": model,
                "max_steps": max_steps,
                "depth": depth,
                "parent_id": parent_id,
                "goal": goal[:200],
            },
        )
        await self.session.commit()
        await self.session.refresh(agent)
        return agent

    async def count_task_agents(self, task_id: str) -> int:
        from sqlalchemy import func

        stmt = select(func.count()).select_from(AgentModel).where(AgentModel.task_id == task_id)
        count = await self.session.scalar(stmt)
        return int(count or 0)

    async def count_children(self, parent_id: str) -> int:
        from sqlalchemy import func

        stmt = select(func.count()).select_from(AgentModel).where(AgentModel.parent_id == parent_id)
        count = await self.session.scalar(stmt)
        return int(count or 0)

    async def cancel_active_agents_for_task(self, task_id: str, reason: str) -> int:
        stmt = select(AgentModel).where(
            AgentModel.task_id == task_id,
            AgentModel.status.in_([AgentStatus.INITIALIZING.value, AgentStatus.ACTIVE.value]),
        )
        active_agents = list((await self.session.scalars(stmt)).all())
        now = utc_now()
        for ag in active_agents:
            ag.status = AgentStatus.CANCELLED.value
            ag.finished_at = now
            ag.result_json = AgentResult(
                status="cancelled",
                summary=reason,
                artifacts=[],
                tokens_used=ag.tokens_used,
                steps_taken=ag.steps_taken,
            ).model_dump()
            await self.record_event(
                task_id=ag.task_id,
                run_id=ag.run_id,
                agent_id=ag.id,
                event_type=EventType.AGENT_STATUS,
                payload={
                    "status": AgentStatus.CANCELLED.value,
                    "role": ag.role,
                    "reason": reason,
                },
            )
        if active_agents:
            await self.session.commit()
        return len(active_agents)

    async def record_step_usage(
        self,
        task_id: str,
        agent_id: str,
        tokens_delta: int,
        step_number: int,
        model_name: str | None = None,
    ) -> tuple[int, int]:
        """Updates agent & task token counters and returns (task_total_tokens, agent_tokens)."""
        task = await self.session.get(TaskModel, task_id)
        agent = await self.session.get(AgentModel, agent_id)
        if task is None or agent is None:
            raise ValueError("Task or Agent not found when recording step usage")

        agent.tokens_used += tokens_delta
        agent.steps_taken = step_number
        if model_name:
            agent.model = model_name
        task.total_tokens += tokens_delta
        task.updated_at = utc_now()
        await self.session.commit()
        return task.total_tokens, agent.tokens_used

    async def finish_agent(
        self,
        agent_id: str,
        status: AgentStatus,
        result: AgentResult,
    ) -> AgentModel:
        agent = await self.session.get(AgentModel, agent_id)
        if agent is None:
            raise ValueError(f"Agent '{agent_id}' not found")

        agent.status = status.value
        agent.result_json = result.model_dump()
        agent.finished_at = utc_now()
        await self.record_event(
            task_id=agent.task_id,
            run_id=agent.run_id,
            agent_id=agent.id,
            event_type=EventType.AGENT_STATUS,
            payload={
                "status": status.value,
                "role": agent.role,
                "tokens_used": agent.tokens_used,
                "steps_taken": agent.steps_taken,
                "summary": result.summary,
            },
        )
        await self.session.commit()
        await self.session.refresh(agent)
        return agent

    async def list_agents_for_task(self, task_id: str) -> list[AgentModel]:
        stmt = (
            select(AgentModel)
            .where(AgentModel.task_id == task_id)
            .order_by(AgentModel.created_at.asc())
        )
        return list((await self.session.scalars(stmt)).all())

    async def record_event(
        self,
        task_id: str,
        run_id: str,
        event_type: EventType,
        payload: dict[str, Any],
        agent_id: str | None = None,
        auto_commit: bool = False,
    ) -> EventModel:
        ev = EventModel(
            task_id=task_id,
            run_id=run_id,
            agent_id=agent_id,
            event_type=event_type.value,
            payload=payload,
            created_at=utc_now(),
        )
        self.session.add(ev)
        await self.session.flush()
        if auto_commit:
            await self.session.commit()
            await self.session.refresh(ev)
        return ev

    async def save_agent_checkpoint(
        self,
        agent_id: str,
        run_id: str,
        messages: list[AgentMessage],
        step_number: int,
        emit_event: bool = False,
    ) -> AgentModel:
        agent = await self.session.get(AgentModel, agent_id)
        if agent is None:
            raise ValueError(f"Agent '{agent_id}' not found when saving checkpoint")
        agent.run_id = run_id
        agent.steps_taken = step_number
        agent.messages_json = [m.model_dump(mode="json") for m in messages]
        if emit_event:
            await self.record_event(
                task_id=agent.task_id,
                run_id=run_id,
                agent_id=agent.id,
                event_type=EventType.CHECKPOINT,
                payload={
                    "step": step_number,
                    "message_count": len(messages),
                },
            )
        await self.session.commit()
        await self.session.refresh(agent)
        return agent

    async def mark_agent_resumed(self, agent_id: str, new_run_id: str) -> AgentModel:
        agent = await self.session.get(AgentModel, agent_id)
        if agent is None:
            raise ValueError(f"Agent '{agent_id}' not found")
        prev_run = agent.run_id
        agent.run_id = new_run_id
        agent.status = AgentStatus.ACTIVE.value
        agent.finished_at = None
        await self.record_event(
            task_id=agent.task_id,
            run_id=new_run_id,
            agent_id=agent.id,
            event_type=EventType.RECOVERY,
            payload={
                "action": "agent_resumed_from_checkpoint",
                "role": agent.role,
                "depth": agent.depth,
                "previous_run_id": prev_run,
                "resumed_at_step": agent.steps_taken,
                "tokens_used_so_far": agent.tokens_used,
            },
        )
        await self.session.commit()
        await self.session.refresh(agent)
        return agent

    async def list_events(
        self,
        task_id: str,
        after_id: int = 0,
        limit: int = 500,
        run_id_prefix: str | None = None,
        event_type: str | None = None,
    ) -> list[EventModel]:
        stmt = select(EventModel).where(EventModel.task_id == task_id, EventModel.id > after_id)
        if run_id_prefix:
            stmt = stmt.where(EventModel.run_id.startswith(run_id_prefix))
        if event_type:
            stmt = stmt.where(EventModel.event_type == event_type)
        stmt = stmt.order_by(EventModel.id.asc()).limit(limit)
        return list((await self.session.scalars(stmt)).all())

    async def list_events_by_run(
        self,
        run_id: str,
        after_id: int = 0,
        limit: int = 500,
    ) -> list[EventModel]:
        stmt = (
            select(EventModel)
            .where(EventModel.run_id.startswith(run_id), EventModel.id > after_id)
            .order_by(EventModel.id.asc())
            .limit(limit)
        )
        return list((await self.session.scalars(stmt)).all())

    async def create_approval_request(
        self,
        task_id: str,
        run_id: str,
        agent_id: str,
        tool_name: str,
        arguments: dict[str, Any],
        reason: str,
    ) -> ApprovalModel:
        task = await self.session.get(TaskModel, task_id)
        if task is None:
            raise ValueError(f"Task '{task_id}' not found")

        now = utc_now()
        approval = ApprovalModel(
            id=str(uuid.uuid4()),
            task_id=task_id,
            run_id=run_id,
            agent_id=agent_id,
            tool_name=tool_name,
            arguments=arguments,
            reason=reason,
            status=ApprovalStatus.PENDING.value,
            created_at=now,
        )
        self.session.add(approval)
        task.status = TaskStatus.WAITING_APPROVAL.value
        task.updated_at = now
        await self.session.flush()
        await self.record_event(
            task_id=task_id,
            run_id=run_id,
            agent_id=agent_id,
            event_type=EventType.APPROVAL_REQUESTED,
            payload={
                "approval_id": approval.id,
                "tool_name": tool_name,
                "arguments": arguments,
                "reason": reason,
                "status": TaskStatus.WAITING_APPROVAL.value,
            },
        )
        await self.session.commit()
        await self.session.refresh(approval)
        return approval

    async def find_reusable_approval(
        self,
        task_id: str,
        agent_id: str,
        tool_name: str,
    ) -> ApprovalModel | None:
        stmt = (
            select(ApprovalModel)
            .where(
                ApprovalModel.task_id == task_id,
                ApprovalModel.agent_id == agent_id,
                ApprovalModel.tool_name == tool_name,
                ApprovalModel.status == ApprovalStatus.APPROVED.value,
            )
            .order_by(ApprovalModel.created_at.desc())
            .limit(1)
        )
        return (await self.session.scalars(stmt)).first()

    async def list_approvals_for_task(self, task_id: str) -> list[ApprovalModel]:
        stmt = (
            select(ApprovalModel)
            .where(ApprovalModel.task_id == task_id)
            .order_by(ApprovalModel.created_at.asc())
        )
        return list((await self.session.scalars(stmt)).all())

    async def approve_task_requests(
        self,
        task_id: str,
        requeue_if_idle: bool = False,
    ) -> tuple[TaskModel, list[ApprovalModel]]:
        task = await self.session.get(TaskModel, task_id)
        if task is None:
            raise ValueError(f"Task '{task_id}' not found")

        stmt = (
            select(ApprovalModel)
            .where(
                ApprovalModel.task_id == task_id,
                ApprovalModel.status == ApprovalStatus.PENDING.value,
            )
            .order_by(ApprovalModel.created_at.asc())
        )
        pending = list((await self.session.scalars(stmt)).all())
        if not pending and task.status != TaskStatus.WAITING_APPROVAL.value:
            raise ValueError(f"Task '{task_id}' is not waiting for approval (status={task.status}).")

        now = utc_now()
        for item in pending:
            item.status = ApprovalStatus.APPROVED.value
            item.decided_at = now
            await self.record_event(
                task_id=task.id,
                run_id=task.run_id,
                agent_id=item.agent_id,
                event_type=EventType.APPROVAL_GRANTED,
                payload={
                    "approval_id": item.id,
                    "tool_name": item.tool_name,
                },
            )

        task.status = TaskStatus.QUEUED.value if requeue_if_idle else TaskStatus.RUNNING.value
        task.updated_at = now
        await self.record_event(
            task_id=task.id,
            run_id=task.run_id,
            event_type=EventType.TASK_STATUS,
            payload={"status": task.status, "approved_count": len(pending)},
        )
        await self.session.commit()
        await self.session.refresh(task)
        return task, pending

    async def kill_task(self, task_id: str, reason: str = "Killed by operator via CLI") -> TaskModel:
        task = await self.session.get(TaskModel, task_id)
        if task is None:
            raise ValueError(f"Task '{task_id}' not found")

        if task.status in (
            TaskStatus.COMPLETED.value,
            TaskStatus.FAILED.value,
            TaskStatus.CANCELLED.value,
        ):
            return task

        now = utc_now()
        task.status = TaskStatus.CANCELLED.value
        task.error_message = reason
        task.completed_at = now
        task.updated_at = now

        # Cancel any pending approval rows
        pending_stmt = select(ApprovalModel).where(
            ApprovalModel.task_id == task_id,
            ApprovalModel.status == ApprovalStatus.PENDING.value,
        )
        for appr in (await self.session.scalars(pending_stmt)).all():
            appr.status = ApprovalStatus.CANCELLED.value
            appr.decided_at = now

        await self.cancel_active_agents_for_task(task_id=task_id, reason=reason)
        await self.record_event(
            task_id=task.id,
            run_id=task.run_id,
            event_type=EventType.TASK_KILLED,
            payload={
                "status": TaskStatus.CANCELLED.value,
                "reason": reason,
                "total_tokens": task.total_tokens,
            },
        )
        await self.session.commit()
        await self.session.refresh(task)
        return task
