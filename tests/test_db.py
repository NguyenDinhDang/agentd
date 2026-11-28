"""Unit tests for async SQLite persistence, run_id event indexing, and role registry."""

from __future__ import annotations

import pytest

from agentd.config import RolesRegistry
from agentd.db.models import TaskModel, utc_now
from agentd.db.repository import AgentdRepository, AmbiguousTaskPrefixError
from agentd.db.session import DatabaseManager
from agentd.schemas.agent import AgentResult, AgentStatus
from agentd.schemas.event import EventType
from agentd.schemas.task import TaskStatus


async def test_task_lifecycle_and_run_id_events(db_manager: DatabaseManager) -> None:
    async with db_manager.session() as session:
        repo = AgentdRepository(session)
        task = await repo.create_task(goal="Build async queue", token_budget=1500)
        assert task.status == TaskStatus.QUEUED.value
        assert task.total_tokens == 0

        claimed = await repo.claim_next_queued_task()
        assert claimed is not None
        assert claimed.id == task.id
        assert claimed.status == TaskStatus.RUNNING.value

        agent = await repo.create_agent(
            task_id=task.id,
            run_id=task.run_id,
            role="supervisor",
            depth=0,
        )
        total_task_tokens, agent_tokens = await repo.record_step_usage(
            task_id=task.id,
            agent_id=agent.id,
            tokens_delta=140,
            step_number=1,
        )
        assert total_task_tokens == 140
        assert agent_tokens == 140

        await repo.record_event(
            task_id=task.id,
            run_id=task.run_id,
            agent_id=agent.id,
            event_type=EventType.LLM_CALL,
            payload={"step": 1, "total_tokens": 140},
            auto_commit=True,
        )

        result = AgentResult(
            status="completed",
            summary="Queue ready",
            artifacts=[],
            tokens_used=140,
            steps_taken=1,
        )
        await repo.finish_agent(agent.id, AgentStatus.COMPLETED, result)
        completed = await repo.complete_task(task.id, summary=result.summary, total_tokens=140)
        assert completed.status == TaskStatus.COMPLETED.value
        assert completed.result_summary == "Queue ready"

        events_by_run = await repo.list_events_by_run(task.run_id)
        assert len(events_by_run) >= 5
        assert any(e.event_type == EventType.LLM_CALL.value for e in events_by_run)

        tail_events = await repo.list_events(task.id, after_id=events_by_run[1].id)
        assert len(tail_events) == len(events_by_run) - 2


async def test_prefix_resolution_and_ambiguity(db_manager: DatabaseManager) -> None:
    now = utc_now()
    async with db_manager.session() as session:
        session.add_all(
            [
                TaskModel(
                    id="abcd1111-0000-0000-0000-000000000001",
                    run_id="run-1",
                    goal="Task A",
                    status="queued",
                    token_budget=1000,
                    total_tokens=0,
                    created_at=now,
                    updated_at=now,
                ),
                TaskModel(
                    id="abcd2222-0000-0000-0000-000000000002",
                    run_id="run-2",
                    goal="Task B",
                    status="queued",
                    token_budget=1000,
                    total_tokens=0,
                    created_at=now,
                    updated_at=now,
                ),
            ]
        )
        await session.commit()

        repo = AgentdRepository(session)
        resolved = await repo.resolve_task("abcd1111")
        assert resolved is not None
        assert resolved.goal == "Task A"

        with pytest.raises(AmbiguousTaskPrefixError):
            await repo.resolve_task("abcd")


def test_roles_registry_rejects_unknown_role(roles_registry: RolesRegistry) -> None:
    supervisor = roles_registry.get("supervisor")
    assert supervisor.name == "supervisor"
    with pytest.raises(ValueError, match="Unknown role"):
        roles_registry.get("invented_hacker_role")
