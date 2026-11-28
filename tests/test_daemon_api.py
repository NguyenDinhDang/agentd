"""Integration tests for the FastAPI daemon endpoints and background worker."""

from __future__ import annotations

import asyncio

import httpx

from agentd.config import Settings
from agentd.core.llm_client import MockLLMClient
from agentd.daemon.app import create_app


async def test_daemon_submit_worker_execution_and_logs(test_settings: Settings) -> None:
    llm = MockLLMClient(steps_to_complete=2, tokens_per_step=90, simulated_delay_seconds=0.01)
    app = create_app(settings=test_settings, llm_client=llm, start_worker=True)

    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            health = await client.get("/health")
            assert health.status_code == 200
            assert health.json()["status"] == "ok"

            submit = await client.post(
                "/tasks",
                json={"goal": "Design SQLite WAL concurrency policy", "token_budget": 1200},
            )
            assert submit.status_code == 201
            created = submit.json()
            task_id = created["id"]
            short_id = task_id[:8]

            # Bounded polling for background worker completion (max 40 * 0.05s = 2.0s)
            final_task = created
            for _ in range(40):
                resp = await client.get(f"/tasks/{short_id}")
                assert resp.status_code == 200
                final_task = resp.json()
                if final_task["status"] in ("completed", "failed"):
                    break
                await asyncio.sleep(0.05)

            assert final_task["status"] == "completed"
            assert final_task["total_tokens"] == 180
            assert "SQLite WAL" in final_task["result_summary"]

            all_tasks = await client.get("/tasks")
            assert all_tasks.status_code == 200
            assert len(all_tasks.json()) == 1

            logs_resp = await client.get(f"/tasks/{short_id}/logs")
            assert logs_resp.status_code == 200
            logs_data = logs_resp.json()
            event_types = [e["event_type"] for e in logs_data["events"]]
            assert "task_status" in event_types
            assert "agent_status" in event_types
            assert event_types.count("llm_call") == 2

            missing = await client.get("/tasks/does-not-exist")
            assert missing.status_code == 404
