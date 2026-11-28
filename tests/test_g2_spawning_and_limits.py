"""G2 unit & integration tests for spawn_agent, wait_for, workspaces, and daemon hard limits."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import pytest

from agentd.config import RolesRegistry, Settings
from agentd.core.agent_loop import SingleAgentRunner
from agentd.core.llm_client import FINAL_PREFIX, LLMResponse, MockLLMClient, ScriptedLLMClient
from agentd.core.tree_runtime import BudgetExceededError
from agentd.db.repository import AgentdRepository
from agentd.db.session import DatabaseManager
from agentd.schemas.agent import AgentMessage, AgentStatus, ToolCallRequest
from agentd.schemas.event import EventType


def test_default_daemon_limits_match_spec() -> None:
    defaults = Settings()
    assert defaults.max_depth == 2
    assert defaults.max_children == 4
    assert defaults.max_total_agents == 10


async def test_supervisor_spawns_waits_and_isolates_workspaces(
    db_manager: DatabaseManager,
    roles_registry: RolesRegistry,
    test_settings: Settings,
) -> None:
    async with db_manager.session() as session:
        task = await AgentdRepository(session).create_task(
            goal="Design and review microservice API",
            token_budget=2500,
        )

    llm = MockLLMClient(
        steps_to_complete=2,
        tokens_per_step=80,
        simulated_delay_seconds=0.0,
        delegate_roles=["researcher", "coder"],
    )
    runner = SingleAgentRunner(
        db=db_manager,
        roles_registry=roles_registry,
        llm_client=llm,
        settings=test_settings,
    )

    result = await runner.run_supervisor(task)
    assert result.status == "completed"
    assert "Synthesized 2 sub-agent results" in result.summary
    assert llm.calls_made == 7  # 3 supervisor + 2 researcher + 2 coder

    async with db_manager.session() as session:
        repo = AgentdRepository(session)
        agents = await repo.list_agents_for_task(task.id)
        assert len(agents) == 3

        workspaces = {a.workspace_path for a in agents}
        assert len(workspaces) == 3  # Strictly distinct workspaces per agent
        for a in agents:
            assert a.workspace_path is not None
            summary_file = Path(a.workspace_path) / "summary.md"
            assert summary_file.exists()
            assert a.id in summary_file.read_text(encoding="utf-8")

        events = await repo.list_events_by_run(task.run_id)
        tool_events = [e for e in events if e.event_type == EventType.TOOL_CALL.value]
        spawn_events = [e for e in tool_events if e.payload["tool_name"] == "spawn_agent"]
        wait_events = [e for e in tool_events if e.payload["tool_name"] == "wait_for"]
        assert len(spawn_events) == 2
        assert len(wait_events) == 1

        # Verify wait_for returns structured AgentResult only (never raw conversation messages)
        wait_results = wait_events[0].payload["output"]["results"]
        assert len(wait_results) == 2
        for sub_res in wait_results.values():
            assert set(sub_res.keys()) == {
                "status",
                "summary",
                "artifacts",
                "tokens_used",
                "steps_taken",
            }
            assert "messages" not in sub_res


async def test_daemon_enforces_max_depth_2(
    db_manager: DatabaseManager,
    roles_registry: RolesRegistry,
    test_settings: Settings,
) -> None:
    """Depth 0 -> Depth 1 -> Depth 2 succeeds; Depth 2 attempting Depth 3 is blocked by daemon."""
    async with db_manager.session() as session:
        task = await AgentdRepository(session).create_task(goal="Deep hierarchy test", token_budget=4000)

    def _extract_spawned_ids(messages: list[AgentMessage]) -> list[str]:
        ids: list[str] = []
        for m in messages:
            if m.role == "tool":
                data = json.loads(m.content)
                if data.get("ok") and "agent_id" in data.get("output", {}):
                    ids.append(data["output"]["agent_id"])
        return ids

    def _decision(
        messages: list[AgentMessage],
        step: int,
        _max_steps: int,
        role: str,
        depth: int,
    ) -> LLMResponse:
        if depth in (0, 1):
            next_role = "researcher" if depth == 0 else "coder"
            if step == 1:
                return LLMResponse(
                    content=f"Spawning {next_role} from depth {depth}",
                    tool_calls=[
                        ToolCallRequest(
                            id=f"spawn_d{depth}",
                            name="spawn_agent",
                            arguments={"role": next_role, "goal": f"Work at depth {depth + 1}"},
                        )
                    ],
                    prompt_tokens=20,
                    completion_tokens=20,
                    total_tokens=40,
                    finish_reason="tool_calls",
                    model="scripted",
                    latency_ms=1.0,
                )
            if step == 2:
                ids = _extract_spawned_ids(messages)
                return LLMResponse(
                    content="Waiting on child",
                    tool_calls=[
                        ToolCallRequest(
                            id=f"wait_d{depth}",
                            name="wait_for",
                            arguments={"agent_ids": ids},
                        )
                    ],
                    prompt_tokens=20,
                    completion_tokens=20,
                    total_tokens=40,
                    finish_reason="tool_calls",
                    model="scripted",
                    latency_ms=1.0,
                )
            return LLMResponse(
                content=f"{FINAL_PREFIX} Done at depth {depth}",
                prompt_tokens=20,
                completion_tokens=20,
                total_tokens=40,
                finish_reason="final",
                is_final=True,
                model="scripted",
                latency_ms=1.0,
            )

        # Depth 2 tries to illegally spawn depth 3 on step 1!
        if step == 1:
            return LLMResponse(
                content="Attempting illegal depth 3 spawn",
                tool_calls=[
                    ToolCallRequest(
                        id="illegal_d3",
                        name="spawn_agent",
                        arguments={"role": "reviewer", "goal": "Illegal depth 3"},
                    )
                ],
                prompt_tokens=20,
                completion_tokens=20,
                total_tokens=40,
                finish_reason="tool_calls",
                model="scripted",
                latency_ms=1.0,
            )
        # Step 2 at depth 2 sees the daemon rejection and finishes cleanly
        return LLMResponse(
            content=f"{FINAL_PREFIX} Completed at leaf depth 2 ({role})",
            prompt_tokens=20,
            completion_tokens=20,
            total_tokens=40,
            finish_reason="final",
            is_final=True,
            model="scripted",
            latency_ms=1.0,
        )

    llm = ScriptedLLMClient(_decision, max_calls=20)
    runner = SingleAgentRunner(db_manager, roles_registry, llm, test_settings)
    res = await runner.run_supervisor(task)
    assert res.status == "completed"

    async with db_manager.session() as session:
        repo = AgentdRepository(session)
        agents = await repo.list_agents_for_task(task.id)
        assert [a.depth for a in agents] == [0, 1, 2]

        events = await repo.list_events_by_run(task.run_id)
        blocked = [
            e
            for e in events
            if e.event_type == EventType.TOOL_CALL.value
            and e.payload.get("output", {}).get("limit_violated") == "max_depth"
        ]
        assert len(blocked) == 1


async def test_daemon_enforces_max_children_and_invalid_roles(
    db_manager: DatabaseManager,
    roles_registry: RolesRegistry,
    test_settings: Settings,
) -> None:
    """Parent attempting 5 children (max_children=4) + invalid roles gets blocked on extras."""
    async with db_manager.session() as session:
        task = await AgentdRepository(session).create_task(goal="Fan-out limit test", token_budget=4000)

    def _decision(
        messages: list[AgentMessage],
        step: int,
        _max_steps: int,
        _role: str,
        depth: int,
    ) -> LLMResponse:
        if depth > 0:
            return LLMResponse(
                content=f"{FINAL_PREFIX} Sub-agent done",
                prompt_tokens=10,
                completion_tokens=10,
                total_tokens=20,
                finish_reason="final",
                is_final=True,
                model="scripted",
                latency_ms=1.0,
            )

        if step == 1:
            calls = [
                ToolCallRequest(
                    id="bad_role",
                    name="spawn_agent",
                    arguments={"role": "hacker_prompt", "goal": "Invented role"},
                ),
                ToolCallRequest(
                    id="bad_sup",
                    name="spawn_agent",
                    arguments={"role": "supervisor", "goal": "Duplicate root"},
                ),
            ] + [
                ToolCallRequest(
                    id=f"child_{i}",
                    name="spawn_agent",
                    arguments={"role": "researcher", "goal": f"Shard {i}"},
                )
                for i in range(5)  # 5 valid requests > max_children=4
            ]
            return LLMResponse(
                content="Attempting fan-out",
                tool_calls=calls,
                prompt_tokens=20,
                completion_tokens=20,
                total_tokens=40,
                finish_reason="tool_calls",
                model="scripted",
                latency_ms=1.0,
            )

        if step == 2:
            spawned = [
                json.loads(m.content)["output"]["agent_id"]
                for m in messages
                if m.role == "tool" and json.loads(m.content).get("ok")
            ]
            return LLMResponse(
                content="Wait for 4 allowed children",
                tool_calls=[
                    ToolCallRequest(
                        id="wait_all",
                        name="wait_for",
                        arguments={"agent_ids": spawned},
                    )
                ],
                prompt_tokens=20,
                completion_tokens=20,
                total_tokens=40,
                finish_reason="tool_calls",
                model="scripted",
                latency_ms=1.0,
            )

        return LLMResponse(
            content=f"{FINAL_PREFIX} Completed with 4 allowed children",
            prompt_tokens=20,
            completion_tokens=20,
            total_tokens=40,
            finish_reason="final",
            is_final=True,
            model="scripted",
            latency_ms=1.0,
        )

    llm = ScriptedLLMClient(_decision, max_calls=20)
    runner = SingleAgentRunner(db_manager, roles_registry, llm, test_settings)
    res = await runner.run_supervisor(task)
    assert res.status == "completed"

    async with db_manager.session() as session:
        repo = AgentdRepository(session)
        agents = await repo.list_agents_for_task(task.id)
        assert len(agents) == 5  # 1 supervisor + 4 children (5th child & 2 invalid roles blocked)

        events = await repo.list_events_by_run(task.run_id)
        violations = [
            e.payload["output"].get("limit_violated")
            for e in events
            if e.event_type == EventType.TOOL_CALL.value and not e.payload["ok"]
        ]
        assert violations.count("invalid_role") == 2
        assert violations.count("max_children") == 1


async def test_daemon_enforces_max_total_agents(
    db_manager: DatabaseManager,
    roles_registry: RolesRegistry,
    test_settings: Settings,
) -> None:
    """When max_total_agents=3, supervisor (#1) + child 1 (#2) + child 2 (#3) succeeds, child 3 is blocked."""
    tight_settings = test_settings.model_copy(update={"max_total_agents": 3})
    async with db_manager.session() as session:
        task = await AgentdRepository(session).create_task(goal="Total agents cap", token_budget=3000)

    def _decision(
        _messages: list[AgentMessage],
        step: int,
        _max_steps: int,
        _role: str,
        depth: int,
    ) -> LLMResponse:
        if depth > 0:
            return LLMResponse(
                content=f"{FINAL_PREFIX} Done",
                prompt_tokens=10,
                completion_tokens=10,
                total_tokens=20,
                finish_reason="final",
                is_final=True,
                model="scripted",
                latency_ms=1.0,
            )
        if step == 1:
            return LLMResponse(
                content="Spawn 3 children",
                tool_calls=[
                    ToolCallRequest(
                        id=f"c_{i}",
                        name="spawn_agent",
                        arguments={"role": "coder", "goal": f"Task {i}"},
                    )
                    for i in range(3)
                ],
                prompt_tokens=10,
                completion_tokens=10,
                total_tokens=20,
                finish_reason="tool_calls",
                model="scripted",
                latency_ms=1.0,
            )
        return LLMResponse(
            content=f"{FINAL_PREFIX} Done",
            prompt_tokens=10,
            completion_tokens=10,
            total_tokens=20,
            finish_reason="final",
            is_final=True,
            model="scripted",
            latency_ms=1.0,
        )

    llm = ScriptedLLMClient(_decision, max_calls=20)
    runner = SingleAgentRunner(db_manager, roles_registry, llm, tight_settings)
    await runner.run_supervisor(task)

    async with db_manager.session() as session:
        repo = AgentdRepository(session)
        agents = await repo.list_agents_for_task(task.id)
        assert len(agents) == 3  # Strictly capped at max_total_agents=3
        events = await repo.list_events_by_run(task.run_id)
        assert any(
            e.event_type == EventType.TOOL_CALL.value
            and e.payload.get("output", {}).get("limit_violated") == "max_total_agents"
            for e in events
        )


async def test_subagent_budget_exceeded_aborts_entire_tree(
    db_manager: DatabaseManager,
    roles_registry: RolesRegistry,
    test_settings: Settings,
) -> None:
    """Exceeding task token_budget inside a sub-agent halts sibling agents and root supervisor."""
    async with db_manager.session() as session:
        task = await AgentdRepository(session).create_task(goal="Budget abort tree", token_budget=250)

    class _SlowAndBurnLLM:
        def __init__(self) -> None:
            self.calls_made = 0

        async def generate(
            self,
            messages: list[AgentMessage],
            step: int,
            max_steps: int,
            role: str = "supervisor",
            depth: int = 0,
            tools_enabled: bool = False,
        ) -> LLMResponse:
            self.calls_made += 1
            if depth == 0:
                if step == 1:
                    return LLMResponse(
                        content="Spawn fast burner and slow sibling",
                        tool_calls=[
                            ToolCallRequest(
                                id="s1",
                                name="spawn_agent",
                                arguments={"role": "researcher", "goal": "Burn budget"},
                            ),
                            ToolCallRequest(
                                id="s2",
                                name="spawn_agent",
                                arguments={"role": "coder", "goal": "Slow work"},
                            ),
                        ],
                        prompt_tokens=25,
                        completion_tokens=25,
                        total_tokens=50,
                        finish_reason="tool_calls",
                        model="burn-test",
                        latency_ms=1.0,
                    )
                spawned = [
                    json.loads(m.content)["output"]["agent_id"]
                    for m in messages
                    if m.role == "tool" and json.loads(m.content).get("ok")
                ]
                return LLMResponse(
                    content="Wait for children",
                    tool_calls=[
                        ToolCallRequest(
                            id="w1",
                            name="wait_for",
                            arguments={"agent_ids": spawned},
                        )
                    ],
                    prompt_tokens=25,
                    completion_tokens=25,
                    total_tokens=50,
                    finish_reason="tool_calls",
                    model="burn-test",
                    latency_ms=1.0,
                )

            if role == "researcher":
                # Pushes total tokens over 250!
                return LLMResponse(
                    content=f"{FINAL_PREFIX} Huge token burst",
                    prompt_tokens=100,
                    completion_tokens=120,
                    total_tokens=220,
                    finish_reason="final",
                    is_final=True,
                    model="burn-test",
                    latency_ms=1.0,
                )

            # Slow sibling (`coder`) should get cancelled mid-sleep when researcher blows budget!
            await asyncio.sleep(2.0)
            return LLMResponse(
                content=f"{FINAL_PREFIX} Should never finish",
                prompt_tokens=10,
                completion_tokens=10,
                total_tokens=20,
                finish_reason="final",
                is_final=True,
                model="burn-test",
                latency_ms=1.0,
            )

    runner = SingleAgentRunner(db_manager, roles_registry, _SlowAndBurnLLM(), test_settings)
    with pytest.raises(BudgetExceededError):
        await runner.run_supervisor(task)

    async with db_manager.session() as session:
        repo = AgentdRepository(session)
        agents = await repo.list_agents_for_task(task.id)
        assert len(agents) == 3
        # Zero agents left active!
        assert all(
            a.status in (AgentStatus.FAILED.value, AgentStatus.CANCELLED.value) for a in agents
        )
        events = await repo.list_events_by_run(task.run_id)
        budget_events = [
            e for e in events if e.event_type == EventType.BUDGET_EXCEEDED.value
        ]
        assert len(budget_events) == 1
        assert budget_events[0].payload["action"] == "abort_agent_tree"
