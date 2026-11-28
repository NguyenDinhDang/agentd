"""G3 tests for SQLite checkpoint persistence, daemon restart recovery, and run_id event logs."""

from __future__ import annotations

import asyncio
import json

import httpx
from fastapi.testclient import TestClient
from typer.testing import CliRunner

import agentd.cli.main as cli_main
from agentd.cli.client import DaemonHTTPClient
from agentd.config import Settings
from agentd.core.llm_client import FINAL_PREFIX, LLMResponse
from agentd.daemon.app import create_app
from agentd.schemas.agent import AgentMessage, ToolCallRequest

runner = CliRunner()


async def test_daemon_restart_resumes_single_agent_from_checkpoint(test_settings: Settings) -> None:
    step1_done = asyncio.Event()
    block_daemon_1 = asyncio.Event()
    steps_called: list[int] = []

    class _InterruptibleLLM:
        def __init__(self, should_hang_step2: bool) -> None:
            self.should_hang_step2 = should_hang_step2

        async def generate(
            self,
            messages: list[AgentMessage],
            step: int,
            max_steps: int,
            role: str = "supervisor",
            depth: int = 0,
            tools_enabled: bool = False,
        ) -> LLMResponse:
            if self.should_hang_step2 and step == 2:
                step1_done.set()
                await block_daemon_1.wait()

            steps_called.append(step)
            is_final = step >= 3
            content = (
                f"{FINAL_PREFIX} Completed across restart at step {step}"
                if is_final
                else f"Progressing at step {step}"
            )
            return LLMResponse(
                content=content,
                prompt_tokens=50,
                completion_tokens=50,
                total_tokens=100,
                finish_reason="final" if is_final else "step",
                is_final=is_final,
                model="checkpoint-llm",
                latency_ms=1.0,
            )

    # --- Daemon Instance 1: runs Step 1, then gets stopped mid-Step-2 ---
    app1 = create_app(
        settings=test_settings,
        llm_client=_InterruptibleLLM(should_hang_step2=True),
        start_worker=True,
    )
    async with app1.router.lifespan_context(app1):
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app1),
            base_url="http://daemon1",
        ) as client1:
            sub = await client1.post("/tasks", json={"goal": "Durable 3-step job", "token_budget": 1000})
            assert sub.status_code == 201
            task_data_1 = sub.json()
            task_id = task_data_1["id"]
            run_id_1 = task_data_1["run_id"]
            await asyncio.wait_for(step1_done.wait(), timeout=2.0)
            # Exiting lifespan now simulates daemon shutdown while task is mid-step-2!

    assert steps_called == [1]

    # --- Daemon Instance 2: boots on the same SQLite DB and automatically resumes ---
    app2 = create_app(
        settings=test_settings,
        llm_client=_InterruptibleLLM(should_hang_step2=False),
        start_worker=True,
    )
    async with app2.router.lifespan_context(app2):
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app2),
            base_url="http://daemon2",
        ) as client2:
            final_task = None
            for _ in range(40):
                r = await client2.get(f"/tasks/{task_id}")
                final_task = r.json()
                if final_task["status"] in ("completed", "failed"):
                    break
                await asyncio.sleep(0.05)

            assert final_task is not None
            assert final_task["status"] == "completed"
            assert final_task["resume_count"] == 1
            assert final_task["run_id"] != run_id_1
            run_id_2 = final_task["run_id"]

            # Step 1 was NOT re-executed; total tokens = 100 (run 1) + 200 (run 2) = 300!
            assert steps_called == [1, 2, 3]
            assert final_task["total_tokens"] == 300

            run1_events = (await client2.get(f"/runs/{run_id_1}/events")).json()
            run2_events = (await client2.get(f"/runs/{run_id_2}/events")).json()
            assert any(e["event_type"] == "checkpoint" for e in run1_events)
            assert any(e["event_type"] == "recovery" for e in run2_events)


async def test_daemon_restart_reuses_completed_subagent_and_resumes_active_sibling(
    test_settings: Settings,
) -> None:
    ready_to_crash = asyncio.Event()
    forever = asyncio.Event()
    role_step_calls: list[tuple[str, int]] = []

    class _MultiAgentCrashLLM:
        def __init__(self, crash_mode: bool) -> None:
            self.crash_mode = crash_mode

        async def generate(
            self,
            messages: list[AgentMessage],
            step: int,
            max_steps: int,
            role: str = "supervisor",
            depth: int = 0,
            tools_enabled: bool = False,
        ) -> LLMResponse:
            if role == "coder" and self.crash_mode and step == 2:
                ready_to_crash.set()
                await forever.wait()

            role_step_calls.append((role, step))

            if role == "supervisor":
                if step == 1:
                    return LLMResponse(
                        content="Spawning researcher and coder",
                        tool_calls=[
                            ToolCallRequest(
                                id="tc_res",
                                name="spawn_agent",
                                arguments={"role": "researcher", "goal": "Fast research"},
                            ),
                            ToolCallRequest(
                                id="tc_cod",
                                name="spawn_agent",
                                arguments={"role": "coder", "goal": "2-step coding"},
                            ),
                        ],
                        prompt_tokens=30,
                        completion_tokens=30,
                        total_tokens=60,
                        finish_reason="tool_calls",
                        model="ma-crash",
                        latency_ms=1.0,
                    )
                if step == 2:
                    spawned = [
                        json.loads(m.content)["output"]["agent_id"]
                        for m in messages
                        if m.role == "tool" and json.loads(m.content).get("ok")
                    ]
                    return LLMResponse(
                        content="Waiting for both sub-agents",
                        tool_calls=[
                            ToolCallRequest(
                                id="tc_wait",
                                name="wait_for",
                                arguments={"agent_ids": spawned},
                            )
                        ],
                        prompt_tokens=30,
                        completion_tokens=30,
                        total_tokens=60,
                        finish_reason="tool_calls",
                        model="ma-crash",
                        latency_ms=1.0,
                    )
                return LLMResponse(
                    content=f"{FINAL_PREFIX} Multi-agent tree resumed and synthesized!",
                    prompt_tokens=30,
                    completion_tokens=30,
                    total_tokens=60,
                    finish_reason="final",
                    is_final=True,
                    model="ma-crash",
                    latency_ms=1.0,
                )

            if role == "researcher":
                return LLMResponse(
                    content=f"{FINAL_PREFIX} Research complete in 1 step",
                    prompt_tokens=25,
                    completion_tokens=25,
                    total_tokens=50,
                    finish_reason="final",
                    is_final=True,
                    model="ma-crash",
                    latency_ms=1.0,
                )

            # coder takes 2 steps
            if step == 1:
                return LLMResponse(
                    content="Coder step 1 draft",
                    prompt_tokens=25,
                    completion_tokens=25,
                    total_tokens=50,
                    finish_reason="step",
                    is_final=False,
                    model="ma-crash",
                    latency_ms=1.0,
                )
            return LLMResponse(
                content=f"{FINAL_PREFIX} Coder step 2 finished after restart",
                prompt_tokens=25,
                completion_tokens=25,
                total_tokens=50,
                finish_reason="final",
                is_final=True,
                model="ma-crash",
                latency_ms=1.0,
            )

    # Run 1: researcher finishes, coder finishes step 1 and hangs at step 2, supervisor waits in wait_for
    app1 = create_app(
        settings=test_settings,
        llm_client=_MultiAgentCrashLLM(crash_mode=True),
        start_worker=True,
    )
    async with app1.router.lifespan_context(app1):
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app1),
            base_url="http://d1",
        ) as c1:
            sub = await c1.post("/tasks", json={"goal": "Resumable tree", "token_budget": 2000})
            task_id = sub.json()["id"]
            await asyncio.wait_for(ready_to_crash.wait(), timeout=2.0)
            # Give researcher a tiny tick to ensure its completion commit settled
            await asyncio.sleep(0.05)

    # Run 2: restarts and finishes cleanly
    app2 = create_app(
        settings=test_settings,
        llm_client=_MultiAgentCrashLLM(crash_mode=False),
        start_worker=True,
    )
    async with app2.router.lifespan_context(app2):
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app2),
            base_url="http://d2",
        ) as c2:
            final_task = None
            for _ in range(50):
                r = await c2.get(f"/tasks/{task_id}")
                final_task = r.json()
                if final_task["status"] in ("completed", "failed"):
                    break
                await asyncio.sleep(0.05)

            assert final_task is not None
            assert final_task["status"] == "completed"
            assert "resumed and synthesized" in final_task["result_summary"]

            # Researcher was called ONLY ONCE (in Run 1), reused from SQLite in Run 2!
            assert role_step_calls.count(("researcher", 1)) == 1
            # Coder ran step 1 in Run 1 and resumed directly at step 2 in Run 2!
            assert role_step_calls.count(("coder", 1)) == 1
            assert role_step_calls.count(("coder", 2)) == 1

            logs = (await c2.get(f"/tasks/{task_id}/logs", params={"event_type": "recovery"})).json()
            actions = [e["payload"].get("action") for e in logs["events"]]
            assert "task_recovered_after_restart" in actions
            assert "subagent_reused_from_checkpoint" in actions
            assert "agent_resumed_from_checkpoint" in actions


async def test_restart_preserves_cumulative_token_budget_and_cli_filters(
    test_settings: Settings,
    monkeypatch: object,
) -> None:
    step1_done = asyncio.Event()
    hang = asyncio.Event()

    class _BudgetAcrossRestartLLM:
        def __init__(self, crash_step2: bool) -> None:
            self.crash_step2 = crash_step2

        async def generate(
            self,
            messages: list[AgentMessage],
            step: int,
            max_steps: int,
            role: str = "supervisor",
            depth: int = 0,
            tools_enabled: bool = False,
        ) -> LLMResponse:
            if self.crash_step2 and step == 2:
                step1_done.set()
                await hang.wait()
            return LLMResponse(
                content=f"Step {step} burning 150 tokens",
                prompt_tokens=75,
                completion_tokens=75,
                total_tokens=150,
                finish_reason="step",
                is_final=False,
                model="budget-restart",
                latency_ms=1.0,
            )

    # Budget is 250. Run 1 uses 150 tokens at step 1, then daemon stops.
    app1 = create_app(
        settings=test_settings,
        llm_client=_BudgetAcrossRestartLLM(crash_step2=True),
        start_worker=True,
    )
    async with app1.router.lifespan_context(app1):
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app1),
            base_url="http://d1",
        ) as c1:
            sub = await c1.post("/tasks", json={"goal": "Budget across restart", "token_budget": 250})
            task_id = sub.json()["id"]
            await asyncio.wait_for(step1_done.wait(), timeout=2.0)

    # Run 2 resumes at step 2, adds 150 -> cumulative 300 > 250 -> MUST fail with budget_exceeded!
    app2 = create_app(
        settings=test_settings,
        llm_client=_BudgetAcrossRestartLLM(crash_step2=False),
        start_worker=True,
    )
    with TestClient(app2) as test_http:
        def _factory() -> DaemonHTTPClient:
            return DaemonHTTPClient(
                base_url=str(test_http.base_url),
                transport=test_http._transport,  # noqa: SLF001
            )

        monkeypatch.setattr(cli_main, "_client_factory", _factory)

        res_logs_follow = runner.invoke(cli_main.app, ["logs", task_id[:8], "-f", "--timeout", "5"])
        assert res_logs_follow.exit_code == 0, res_logs_follow.output
        assert "budget_exceeded" in res_logs_follow.output
        assert "resumes=1" in res_logs_follow.output

        res_recovery_only = runner.invoke(
            cli_main.app,
            ["logs", task_id[:8], "--type", "recovery"],
        )
        assert res_recovery_only.exit_code == 0, res_recovery_only.output
        assert "task_recovered_after_restart" in res_recovery_only.output
        assert "llm_call" not in res_recovery_only.output

        res_ls = runner.invoke(cli_main.app, ["ls"])
        assert res_ls.exit_code == 0
        assert "(r1)" in res_ls.output
