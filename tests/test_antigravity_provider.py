"""Unit tests for AntigravityCLIClient JSON envelope parsing and workspace file jail."""

from __future__ import annotations

import json
from pathlib import Path

from agentd.config import RolesRegistry, Settings
from agentd.core.agent_loop import SingleAgentRunner
from agentd.core.llm_client import FINAL_PREFIX, AntigravityCLIClient, LLMResponse, ScriptedLLMClient
from agentd.db.repository import AgentdRepository
from agentd.db.session import DatabaseManager
from agentd.schemas.agent import AgentMessage, ToolCallRequest


def test_parse_agy_json_tool_call_and_final_answer() -> None:
    sample_tool_stdout = json.dumps(
        {
            "conversation_id": "conv-1",
            "status": "SUCCESS",
            "structured_output": {
                "thought": "Spawning coder to build login.html",
                "tool_calls": [
                    {
                        "name": "spawn_agent",
                        "role": "coder",
                        "goal": "Create login.html",
                    }
                ],
                "is_final": False,
                "final_summary": "",
            },
            "usage": {
                "input_tokens": 12000,
                "cache_read_tokens": 11500,
                "output_tokens": 80,
                "thinking_tokens": 20,
                "total_tokens": 12100,
            },
        }
    )
    resp = AntigravityCLIClient.parse_agy_json_output(
        raw_stdout=sample_tool_stdout,
        model="gemini-3.8-flash-low",
        latency_ms=420.5,
        step=1,
        max_steps=8,
    )
    assert resp.is_final is False
    assert resp.finish_reason == "tool_calls"
    assert len(resp.tool_calls) == 1
    assert resp.tool_calls[0].name == "spawn_agent"
    assert resp.tool_calls[0].arguments == {"role": "coder", "goal": "Create login.html"}
    assert resp.prompt_tokens == 500
    assert resp.completion_tokens == 100
    assert resp.total_tokens == 600

    sample_final_stdout = json.dumps(
        {
            "status": "SUCCESS",
            "structured_output": {
                "thought": "All tasks completed.",
                "tool_calls": [],
                "is_final": True,
                "final_summary": "Login page saved at login.html",
            },
            "usage": {"input_tokens": 300, "output_tokens": 50},
        }
    )
    final_resp = AntigravityCLIClient.parse_agy_json_output(
        raw_stdout=sample_final_stdout,
        model="gemini-3.8-flash-low",
        latency_ms=310.0,
        step=2,
        max_steps=8,
    )
    assert final_resp.is_final is True
    assert final_resp.content.startswith(FINAL_PREFIX)
    assert "login.html" in final_resp.content


async def test_write_workspace_file_saves_artifact_and_blocks_path_traversal(
    db_manager: DatabaseManager,
    roles_registry: RolesRegistry,
    test_settings: Settings,
) -> None:
    async with db_manager.session() as session:
        task = await AgentdRepository(session).create_task(
            goal="Write HTML file safely",
            token_budget=2000,
        )

    def _decision(
        messages: list[AgentMessage],
        step: int,
        _max_steps: int,
        _role: str,
        _depth: int,
    ) -> LLMResponse:
        if step == 1:
            return LLMResponse(
                content="Test both traversal rejection and valid write",
                tool_calls=[
                    ToolCallRequest(
                        id="escape_try",
                        name="write_workspace_file",
                        arguments={"filename": "../outside.html", "content": "bad"},
                    ),
                    ToolCallRequest(
                        id="valid_write",
                        name="write_workspace_file",
                        arguments={
                            "filename": "login.html",
                            "content": "<!DOCTYPE html><html><body>Login</body></html>",
                        },
                    ),
                ],
                prompt_tokens=20,
                completion_tokens=20,
                total_tokens=40,
                finish_reason="tool_calls",
                model="scripted",
                latency_ms=1.0,
            )
        tool_Payloads = [json.loads(m.content) for m in messages if m.role == "tool"]
        assert tool_Payloads[0]["ok"] is False
        assert tool_Payloads[0]["output"]["limit_violated"] == "workspace_jail"
        assert tool_Payloads[1]["ok"] is True

        return LLMResponse(
            content=f"{FINAL_PREFIX} Created login.html cleanly",
            prompt_tokens=20,
            completion_tokens=20,
            total_tokens=40,
            finish_reason="final",
            is_final=True,
            model="scripted",
            latency_ms=1.0,
        )

    runner = SingleAgentRunner(
        db=db_manager,
        roles_registry=roles_registry,
        llm_client=ScriptedLLMClient(_decision),
        settings=test_settings,
    )
    res = await runner.run_supervisor(task)
    assert res.status == "completed"
    assert any(p.endswith("login.html") for p in res.artifacts)
    html_paths = [Path(p) for p in res.artifacts if p.endswith("login.html")]
    assert len(html_paths) == 1
    assert "Login" in html_paths[0].read_text(encoding="utf-8")
