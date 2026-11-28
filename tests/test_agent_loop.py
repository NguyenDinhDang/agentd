"""Unit tests verifying daemon-enforced bounds on SingleAgentRunner."""

from __future__ import annotations

import pytest

from agentd.config import RolesRegistry, Settings
from agentd.core.agent_loop import (
    AgentTimeoutError,
    BudgetExceededError,
    MaxStepsExceededError,
    SingleAgentRunner,
)
from agentd.core.llm_client import MockLLMClient
from agentd.db.repository import AgentdRepository
from agentd.db.session import DatabaseManager
from agentd.schemas.agent import AgentStatus
from agentd.schemas.event import EventType


async def test_supervisor_completes_within_limits(
    db_manager: DatabaseManager,
    roles_registry: RolesRegistry,
    test_settings: Settings,
) -> None:
    async with db_manager.session() as session:
        task = await AgentdRepository(session).create_task(
            goal="Summarize hexagonal architecture",
            token_budget=1000,
        )

    llm = MockLLMClient(steps_to_complete=2, tokens_per_step=100, simulated_delay_seconds=0.0)
    runner = SingleAgentRunner(
        db=db_manager,
        roles_registry=roles_registry,
        llm_client=llm,
        settings=test_settings,
    )
    result = await runner.run_supervisor(task)
    assert result.status == "completed"
    assert result.steps_taken == 2
    assert result.tokens_used == 200
    assert "Summarize hexagonal architecture" in result.summary

    async with db_manager.session() as session:
        repo = AgentdRepository(session)
        events = await repo.list_events_by_run(task.run_id)
        llm_events = [e for e in events if e.event_type == EventType.LLM_CALL.value]
        assert len(llm_events) == 2


async def test_supervisor_halts_on_token_budget_exceeded(
    db_manager: DatabaseManager,
    roles_registry: RolesRegistry,
    test_settings: Settings,
) -> None:
    async with db_manager.session() as session:
        task = await AgentdRepository(session).create_task(
            goal="Expensive analysis",
            token_budget=180,
        )

    llm = MockLLMClient(steps_to_complete=4, tokens_per_step=120, simulated_delay_seconds=0.0)
    runner = SingleAgentRunner(
        db=db_manager,
        roles_registry=roles_registry,
        llm_client=llm,
        settings=test_settings,
    )
    with pytest.raises(BudgetExceededError):
        await runner.run_supervisor(task)

    async with db_manager.session() as session:
        repo = AgentdRepository(session)
        agents = await repo.list_agents_for_task(task.id)
        assert len(agents) == 1
        assert agents[0].status == AgentStatus.FAILED.value

        events = await repo.list_events_by_run(task.run_id)
        assert any(e.event_type == EventType.BUDGET_EXCEEDED.value for e in events)


async def test_supervisor_halts_on_max_steps(
    db_manager: DatabaseManager,
    roles_registry: RolesRegistry,
    test_settings: Settings,
) -> None:
    capped_settings = test_settings.model_copy(update={"default_agent_max_steps": 3})
    async with db_manager.session() as session:
        task = await AgentdRepository(session).create_task(
            goal="Never ending task",
            token_budget=5000,
        )

    llm = MockLLMClient(steps_to_complete=10, tokens_per_step=50, simulated_delay_seconds=0.0)
    runner = SingleAgentRunner(
        db=db_manager,
        roles_registry=roles_registry,
        llm_client=llm,
        settings=capped_settings,
    )
    with pytest.raises(MaxStepsExceededError):
        await runner.run_supervisor(task)
    assert llm.calls_made == 3


async def test_supervisor_halts_on_timeout(
    db_manager: DatabaseManager,
    roles_registry: RolesRegistry,
    test_settings: Settings,
) -> None:
    fast_timeout_settings = test_settings.model_copy(
        update={"default_agent_timeout_seconds": 0.08}
    )
    async with db_manager.session() as session:
        task = await AgentdRepository(session).create_task(
            goal="Slow LLM task",
            token_budget=5000,
        )

    llm = MockLLMClient(steps_to_complete=3, tokens_per_step=50, simulated_delay_seconds=0.25)
    runner = SingleAgentRunner(
        db=db_manager,
        roles_registry=roles_registry,
        llm_client=llm,
        settings=fast_timeout_settings,
    )
    with pytest.raises(AgentTimeoutError):
        await runner.run_supervisor(task)
