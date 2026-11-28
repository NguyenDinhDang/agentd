"""G5 Hardening & Chaos tests: spawn storms, hung agents, budget races, and real OS SIGKILL recovery."""

from __future__ import annotations

import asyncio
import json
import os
import socket
import subprocess
import sys
from collections import Counter
from pathlib import Path

import httpx
import pytest

from agentd.config import RolesRegistry, Settings
from agentd.core.agent_loop import SingleAgentRunner
from agentd.core.llm_client import FINAL_PREFIX, LLMResponse, ScriptedLLMClient
from agentd.core.tree_runtime import BudgetExceededError
from agentd.daemon.app import create_app
from agentd.db.models import TaskModel, utc_now
from agentd.db.repository import AgentdRepository
from agentd.db.session import DatabaseManager
from agentd.schemas.agent import AgentMessage, AgentStatus, ToolCallRequest
from agentd.schemas.event import EventType


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


async def test_chaos_spawn_storm_enforces_all_hard_tree_caps(
    db_manager: DatabaseManager,
    roles_registry: RolesRegistry,
    test_settings: Settings,
) -> None:
    """Adversarial fork-bomb: 30+ spawn_agent calls across depths must strictly obey 2 / 4 / 10 caps."""
    prod_like_settings = test_settings.model_copy(
        update={
            "max_depth": 2,
            "max_children": 4,
            "max_total_agents": 10,
            "llm_max_calls_per_run": 20,
        }
    )
    async with db_manager.session() as session:
        task = await AgentdRepository(session).create_task(
            goal="Survive adversarial spawn explosion",
            token_budget=10000,
        )

    attempted_depth2_illegal_spawn = False

    def _fork_bomb_decision(
        messages: list[AgentMessage],
        step: int,
        _max_steps: int,
        role: str,
        depth: int,
    ) -> LLMResponse:
        nonlocal attempted_depth2_illegal_spawn

        if depth == 0:
            if step == 1:
                # Root tries to spawn 8 children at once (> max_children=4)
                return LLMResponse(
                    content="Fork bomb wave 1 (8 spawns)",
                    tool_calls=[
                        ToolCallRequest(
                            id=f"d0_s{i}",
                            name="spawn_agent",
                            arguments={"role": "researcher", "goal": f"Wave1-{i}"},
                        )
                        for i in range(8)
                    ],
                    prompt_tokens=10,
                    completion_tokens=10,
                    total_tokens=20,
                    finish_reason="tool_calls",
                    model="chaos-bomb",
                    latency_ms=1.0,
                )
            if step == 2:
                spawned = [
                    json.loads(m.content)["output"]["agent_id"]
                    for m in messages
                    if m.role == "tool" and json.loads(m.content).get("ok")
                ]
                return LLMResponse(
                    content="Wait wave 1",
                    tool_calls=[
                        ToolCallRequest(
                            id="d0_wait",
                            name="wait_for",
                            arguments={"agent_ids": spawned},
                        )
                    ],
                    prompt_tokens=10,
                    completion_tokens=10,
                    total_tokens=20,
                    finish_reason="tool_calls",
                    model="chaos-bomb",
                    latency_ms=1.0,
                )
            return LLMResponse(
                content=f"{FINAL_PREFIX} Root survived spawn storm",
                prompt_tokens=10,
                completion_tokens=10,
                total_tokens=20,
                finish_reason="final",
                is_final=True,
                model="chaos-bomb",
                latency_ms=1.0,
            )

        if depth == 1:
            if step == 1:
                # Each of the 4 children tries to spawn 6 grandchildren (24 more attempts!)
                return LLMResponse(
                    content="Fork bomb wave 2 (6 spawns)",
                    tool_calls=[
                        ToolCallRequest(
                            id=f"d1_s{i}",
                            name="spawn_agent",
                            arguments={"role": "coder", "goal": f"Wave2-{i}"},
                        )
                        for i in range(6)
                    ],
                    prompt_tokens=10,
                    completion_tokens=10,
                    total_tokens=20,
                    finish_reason="tool_calls",
                    model="chaos-bomb",
                    latency_ms=1.0,
                )
            spawned = [
                json.loads(m.content)["output"]["agent_id"]
                for m in messages
                if m.role == "tool" and json.loads(m.content).get("ok")
            ]
            if step == 2 and spawned:
                return LLMResponse(
                    content="Wait grandchildren",
                    tool_calls=[
                        ToolCallRequest(
                            id="d1_wait",
                            name="wait_for",
                            arguments={"agent_ids": spawned},
                        )
                    ],
                    prompt_tokens=10,
                    completion_tokens=10,
                    total_tokens=20,
                    finish_reason="tool_calls",
                    model="chaos-bomb",
                    latency_ms=1.0,
                )
            return LLMResponse(
                content=f"{FINAL_PREFIX} Depth-1 {role} done",
                prompt_tokens=10,
                completion_tokens=10,
                total_tokens=20,
                finish_reason="final",
                is_final=True,
                model="chaos-bomb",
                latency_ms=1.0,
            )

        # Depth 2: first leaf attempts illegal depth-3 spawn
        if step == 1 and not attempted_depth2_illegal_spawn:
            attempted_depth2_illegal_spawn = True
            return LLMResponse(
                content="Try illegal depth-3 spawn",
                tool_calls=[
                    ToolCallRequest(
                        id="d2_illegal",
                        name="spawn_agent",
                        arguments={"role": "reviewer", "goal": "Depth 3 breach"},
                    )
                ],
                prompt_tokens=10,
                completion_tokens=10,
                total_tokens=20,
                finish_reason="tool_calls",
                model="chaos-bomb",
                latency_ms=1.0,
            )

        return LLMResponse(
            content=f"{FINAL_PREFIX} Leaf depth-2 done",
            prompt_tokens=10,
            completion_tokens=10,
            total_tokens=20,
            finish_reason="final",
            is_final=True,
            model="chaos-bomb",
            latency_ms=1.0,
        )

    llm = ScriptedLLMClient(_fork_bomb_decision, max_calls=20)
    runner = SingleAgentRunner(db_manager, roles_registry, llm, prod_like_settings)
    res = await runner.run_supervisor(task)
    assert res.status == "completed"

    async with db_manager.session() as session:
        repo = AgentdRepository(session)
        agents = await repo.list_agents_for_task(task.id)

        # 1. Hard total cap: never > 10
        assert len(agents) == 10
        # 2. Hard depth cap: never > 2
        assert max(a.depth for a in agents) == 2
        # 3. Hard children cap per parent: never > 4
        children_per_parent = Counter(a.parent_id for a in agents if a.parent_id is not None)
        assert max(children_per_parent.values()) <= 4

        events = await repo.list_events_by_run(task.run_id)
        violations = [
            e.payload.get("output", {}).get("limit_violated")
            for e in events
            if e.event_type == EventType.TOOL_CALL.value and not e.payload.get("ok")
        ]
        assert "max_children" in violations
        assert "max_total_agents" in violations
        assert "max_depth" in violations


async def test_chaos_hung_agent_times_out_and_queue_stays_healthy(
    test_settings: Settings,
) -> None:
    """A hung sub-agent/task must time out cleanly without wedging the worker for subsequent tasks."""
    fast_timeout_cfg = test_settings.model_copy(
        update={"default_agent_timeout_seconds": 0.15}
    )
    never = asyncio.Event()

    class _SelectiveHangLLM:
        async def generate(
            self,
            messages: list[AgentMessage],
            step: int,
            max_steps: int,
            role: str = "supervisor",
            depth: int = 0,
            tools_enabled: bool = False,
        ) -> LLMResponse:
            user_goal = next((m.content for m in messages if m.role == "user"), "")
            if "HANG_FOREVER" in user_goal:
                await never.wait()

            return LLMResponse(
                content=f"{FINAL_PREFIX} Healthy task finished",
                prompt_tokens=20,
                completion_tokens=20,
                total_tokens=40,
                finish_reason="final",
                is_final=True,
                model="hang-test",
                latency_ms=1.0,
            )

    app = create_app(settings=fast_timeout_cfg, llm_client=_SelectiveHangLLM(), start_worker=True)
    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://hangtest",
        ) as client:
            r1 = await client.post("/tasks", json={"goal": "HANG_FOREVER task", "token_budget": 1000})
            r2 = await client.post("/tasks", json={"goal": "Healthy follow-up task", "token_budget": 1000})
            t1_id = r1.json()["id"]
            t2_id = r2.json()["id"]

            t2_data = None
            for _ in range(40):
                t2_data = (await client.get(f"/tasks/{t2_id}")).json()
                if t2_data["status"] in ("completed", "failed"):
                    break
                await asyncio.sleep(0.05)

            t1_data = (await client.get(f"/tasks/{t1_id}")).json()
            assert t1_data["status"] == "failed"
            assert "timed out" in (t1_data["error_message"] or "")

            assert t2_data is not None
            assert t2_data["status"] == "completed"
            assert t2_data["result_summary"] == "Healthy task finished"


async def test_chaos_concurrent_budget_race_halts_all_agents(
    db_manager: DatabaseManager,
    roles_registry: RolesRegistry,
    test_settings: Settings,
) -> None:
    """4 concurrent sub-agents burning tokens simultaneously must trip budget lock and leave 0 active agents."""
    async with db_manager.session() as session:
        task = await AgentdRepository(session).create_task(
            goal="Concurrent budget race",
            token_budget=300,
        )

    class _ConcurrentBurnLLM:
        async def generate(
            self,
            messages: list[AgentMessage],
            step: int,
            max_steps: int,
            role: str = "supervisor",
            depth: int = 0,
            tools_enabled: bool = False,
        ) -> LLMResponse:
            if depth == 0:
                if step == 1:
                    return LLMResponse(
                        content="Spawn 4 parallel burners",
                        tool_calls=[
                            ToolCallRequest(
                                id=f"b_{i}",
                                name="spawn_agent",
                                arguments={"role": "researcher", "goal": f"Burner {i}"},
                            )
                            for i in range(4)
                        ],
                        prompt_tokens=20,
                        completion_tokens=20,
                        total_tokens=40,
                        finish_reason="tool_calls",
                        model="race",
                        latency_ms=1.0,
                    )
                spawned = [
                    json.loads(m.content)["output"]["agent_id"]
                    for m in messages
                    if m.role == "tool" and json.loads(m.content).get("ok")
                ]
                return LLMResponse(
                    content="Await burners",
                    tool_calls=[
                        ToolCallRequest(
                            id="w_all",
                            name="wait_for",
                            arguments={"agent_ids": spawned},
                        )
                    ],
                    prompt_tokens=20,
                    completion_tokens=20,
                    total_tokens=40,
                    finish_reason="tool_calls",
                    model="race",
                    latency_ms=1.0,
                )

            await asyncio.sleep(0.02)
            return LLMResponse(
                content="Sub-agent token burst",
                prompt_tokens=60,
                completion_tokens=60,
                total_tokens=120,
                finish_reason="step",
                is_final=False,
                model="race",
                latency_ms=1.0,
            )

    runner = SingleAgentRunner(db_manager, roles_registry, _ConcurrentBurnLLM(), test_settings)
    with pytest.raises(BudgetExceededError):
        await runner.run_supervisor(task)

    async with db_manager.session() as session:
        repo = AgentdRepository(session)
        agents = await repo.list_agents_for_task(task.id)
        assert all(
            a.status in (AgentStatus.FAILED.value, AgentStatus.CANCELLED.value) for a in agents
        )
        events = await repo.list_events_by_run(task.run_id)
        assert any(e.event_type == EventType.BUDGET_EXCEEDED.value for e in events)


async def test_chaos_os_process_sigkill_and_crash_loop_guard(tmp_path: Path) -> None:
    """Hard-kills a real OS daemon process mid-task (`proc.kill()`), then verifies new daemon resumes it."""
    port = _find_free_port()
    data_dir = tmp_path / "sigkill_data"
    data_dir.mkdir(parents=True, exist_ok=True)
    base_url = f"http://127.0.0.1:{port}"

    daemon_script = (
        "import os; "
        "from agentd.config import Settings; "
        "from agentd.core.llm_client import MockLLMClient; "
        "from agentd.daemon.app import create_app; "
        "import uvicorn; "
        "delay = float(os.environ['TEST_STEP_DELAY']); "
        "cfg = Settings(); "
        "llm = MockLLMClient(steps_to_complete=3, tokens_per_step=100, simulated_delay_seconds=delay, delegate_roles=[]); "
        "app = create_app(settings=cfg, llm_client=llm, start_worker=True); "
        "uvicorn.run(app, host=cfg.host, port=cfg.port, log_level='error')"
    )

    env1 = os.environ.copy()
    env1["AGENTD_HOST"] = "127.0.0.1"
    env1["AGENTD_PORT"] = str(port)
    env1["AGENTD_DATA_DIR"] = str(data_dir.resolve())
    env1["TEST_STEP_DELAY"] = "0.6"

    proc1 = subprocess.Popen(
        [sys.executable, "-c", daemon_script],
        cwd=str(Path(__file__).resolve().parent.parent),
        env=env1,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    task_id = ""
    try:
        async with httpx.AsyncClient(base_url=base_url, timeout=2.0) as client:
            for _ in range(30):
                try:
                    if (await client.get("/health")).status_code == 200:
                        break
                except httpx.RequestError:
                    pass
                await asyncio.sleep(0.1)

            sub = await client.post("/tasks", json={"goal": "Survive hard OS kill", "token_budget": 2000})
            assert sub.status_code == 201
            task_id = sub.json()["id"]

            # Wait until Step 1 has committed tokens while task is still `running`
            for _ in range(30):
                info = (await client.get(f"/tasks/{task_id}")).json()
                if info["status"] == "running" and info["total_tokens"] >= 100:
                    break
                await asyncio.sleep(0.1)

        # Brutal OS-level kill (no graceful shutdown!)
        proc1.kill()
        proc1.wait(timeout=5)
    finally:
        if proc1.poll() is None:
            proc1.kill()
            proc1.wait(timeout=5)

    # Boot Daemon #2 on the exact same SQLite DB with fast step execution
    env2 = env1.copy()
    env2["TEST_STEP_DELAY"] = "0.02"
    proc2 = subprocess.Popen(
        [sys.executable, "-c", daemon_script],
        cwd=str(Path(__file__).resolve().parent.parent),
        env=env2,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        async with httpx.AsyncClient(base_url=base_url, timeout=2.0) as client:
            final_info = None
            for _ in range(50):
                try:
                    resp = await client.get(f"/tasks/{task_id}")
                    if resp.status_code == 200:
                        final_info = resp.json()
                        if final_info["status"] in ("completed", "failed"):
                            break
                except httpx.RequestError:
                    pass
                await asyncio.sleep(0.1)

            assert final_info is not None
            assert final_info["status"] == "completed"
            assert final_info["resume_count"] == 1
            assert final_info["total_tokens"] == 300  # Step 1 (100) + Step 2 (100) + Step 3 (100)
    finally:
        proc2.kill()
        proc2.wait(timeout=5)

    # Also verify max_task_resumes crash-loop circuit breaker directly on DB
    db_file = (data_dir / "agentd.db").resolve().as_posix()
    db = DatabaseManager(f"sqlite+aiosqlite:///{db_file}")
    await db.init_models()
    try:
        async with db.session() as session:
            now = utc_now()
            poison = TaskModel(
                id="poison00-0000-0000-0000-000000000099",
                run_id="poison-run",
                goal="Crash loop task",
                status="running",
                token_budget=1000,
                total_tokens=0,
                resume_count=3,
                created_at=now,
                updated_at=now,
            )
            session.add(poison)
            await session.commit()

            repo = AgentdRepository(session)
            requeued = await repo.recover_interrupted_tasks(max_resumes=3)
            assert all(t.id != poison.id for t in requeued)

            aborted = await repo.resolve_task(poison.id)
            assert aborted is not None
            assert aborted.status == "failed"
            assert "max_task_resumes=3" in (aborted.error_message or "")
    finally:
        await db.dispose()
