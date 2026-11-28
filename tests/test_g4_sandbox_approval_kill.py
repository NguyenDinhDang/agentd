"""G4 tests for Docker sandbox arguments, operator approval gate, kill switch, and Cốc Cốc tester."""

from __future__ import annotations

import asyncio
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient
from typer.testing import CliRunner

import agentd.cli.main as cli_main
from agentd.cli.client import DaemonHTTPClient
from agentd.config import Settings
from agentd.core.browser_tester import (
    CocCocBrowserTester,
    resolve_coccoc_executable,
    resolve_jailed_html_file,
)
from agentd.core.llm_client import FINAL_PREFIX, LLMResponse, ScriptedLLMClient
from agentd.core.sandbox import DockerSandboxRunner, SandboxResult
from agentd.daemon.app import create_app
from agentd.schemas.agent import AgentMessage, ToolCallRequest

runner = CliRunner()


class _StubSandboxRunner:
    def __init__(self) -> None:
        self.commands_executed: list[tuple[str, Path, str]] = []
        self.killed_tasks: list[str] = []

    async def run_shell(self, task_id: str, workspace_dir: Path, command: str) -> SandboxResult:
        self.commands_executed.append((task_id, workspace_dir, command))
        (workspace_dir / "sbx_out.txt").write_text("sandbox_ok", encoding="utf-8")
        return SandboxResult(
            exit_code=0,
            stdout="sandbox_ok\n",
            stderr="",
            timed_out=False,
            container_name=f"agentd-sbx-{task_id[:8]}-stub",
        )

    async def kill_all_for_task(self, task_id: str) -> None:
        self.killed_tasks.append(task_id)


def test_docker_sandbox_cli_args_isolation(tmp_path: Path) -> None:
    ws = tmp_path / "agent_ws"
    ws.mkdir()
    args = DockerSandboxRunner.build_docker_args(
        docker_binary="docker",
        container_name="agentd-sbx-test",
        workspace_dir=ws,
        image="alpine:3.20",
        command="echo isolated",
    )
    assert "--network" in args
    net_idx = args.index("--network")
    assert args[net_idx + 1] == "none"
    assert "--security-opt" in args
    assert "no-new-privileges" in args
    assert f"{ws.resolve()}:/workspace:rw" in args


def test_approval_gate_pauses_task_until_cli_approve(
    test_settings: Settings,
    monkeypatch: object,
) -> None:
    sandbox = _StubSandboxRunner()

    def _decision(
        _messages: list[AgentMessage],
        step: int,
        _max_steps: int,
        _role: str,
        _depth: int,
    ) -> LLMResponse:
        if step == 1:
            return LLMResponse(
                content="Requesting sandboxed shell command",
                tool_calls=[
                    ToolCallRequest(
                        id="sh_1",
                        name="run_shell",
                        arguments={"command": "echo sandbox_ok > sbx_out.txt"},
                    )
                ],
                prompt_tokens=20,
                completion_tokens=20,
                total_tokens=40,
                finish_reason="tool_calls",
                model="g4-test",
                latency_ms=1.0,
            )
        return LLMResponse(
            content=f"{FINAL_PREFIX} Shell command approved and executed in sandbox",
            prompt_tokens=20,
            completion_tokens=20,
            total_tokens=40,
            finish_reason="final",
            is_final=True,
            model="g4-test",
            latency_ms=1.0,
        )

    app = create_app(
        settings=test_settings,
        llm_client=ScriptedLLMClient(_decision),
        sandbox_runner=sandbox,
        start_worker=True,
    )

    with TestClient(app) as test_http:
        def _factory() -> DaemonHTTPClient:
            return DaemonHTTPClient(
                base_url=str(test_http.base_url),
                transport=test_http._transport,  # noqa: SLF001
            )

        monkeypatch.setattr(cli_main, "_client_factory", _factory)

        sub = test_http.post("/tasks", json={"goal": "Run sandboxed build check", "token_budget": 1000})
        assert sub.status_code == 201
        task_id = sub.json()["id"]
        short_id = task_id[:8]

        # Wait until task reaches waiting_approval
        import time

        status_seen = ""
        for _ in range(40):
            status_seen = test_http.get(f"/tasks/{short_id}").json()["status"]
            if status_seen == "waiting_approval":
                break
            time.sleep(0.05)

        assert status_seen == "waiting_approval"
        assert sandbox.commands_executed == []  # Must NOT execute before approval!

        approvals = test_http.get(f"/tasks/{short_id}/approvals").json()
        assert len(approvals) == 1
        assert approvals[0]["status"] == "pending"
        assert approvals[0]["tool_name"] == "run_shell"

        # Approve via CLI `agents approve <id>`
        res_approve = runner.invoke(cli_main.app, ["approve", short_id])
        assert res_approve.exit_code == 0, res_approve.output
        assert "Approval Granted" in res_approve.output

        # Wait for completion
        res_logs = runner.invoke(cli_main.app, ["logs", short_id, "-f", "--timeout", "5"])
        assert res_logs.exit_code == 0, res_logs.output
        assert "approval_requested" in res_logs.output
        assert "approval_granted" in res_logs.output
        assert len(sandbox.commands_executed) == 1

        final_task = test_http.get(f"/tasks/{short_id}").json()
        assert final_task["status"] == "completed"


async def test_kill_switch_cancels_running_tree_and_waiting_approval(
    test_settings: Settings,
) -> None:
    sandbox = _StubSandboxRunner()
    subagent_started = asyncio.Event()
    never_event = asyncio.Event()

    class _SlowTreeLLM:
        async def generate(
            self,
            messages: list[AgentMessage],
            step: int,
            max_steps: int,
            role: str = "supervisor",
            depth: int = 0,
            tools_enabled: bool = False,
        ) -> LLMResponse:
            if depth == 0 and step == 1:
                return LLMResponse(
                    content="Spawn coder",
                    tool_calls=[
                        ToolCallRequest(
                            id="sp_1",
                            name="spawn_agent",
                            arguments={"role": "coder", "goal": "Long running sub-task"},
                        )
                    ],
                    prompt_tokens=15,
                    completion_tokens=15,
                    total_tokens=30,
                    finish_reason="tool_calls",
                    model="kill-test",
                    latency_ms=1.0,
                )
            subagent_started.set()
            await never_event.wait()
            return LLMResponse(
                content=f"{FINAL_PREFIX} unreachable",
                prompt_tokens=10,
                completion_tokens=10,
                total_tokens=20,
                finish_reason="final",
                is_final=True,
                model="kill-test",
                latency_ms=1.0,
            )

    app = create_app(
        settings=test_settings,
        llm_client=_SlowTreeLLM(),
        sandbox_runner=sandbox,
        start_worker=True,
    )
    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://killtest",
        ) as client:
            sub = await client.post("/tasks", json={"goal": "Kill me mid-tree", "token_budget": 1000})
            task_id = sub.json()["id"]
            await asyncio.wait_for(subagent_started.wait(), timeout=2.0)

            kill_resp = await client.post(
                f"/tasks/{task_id[:8]}/kill",
                json={"reason": "Emergency operator stop"},
            )
            assert kill_resp.status_code == 200
            assert kill_resp.json()["status"] == "cancelled"
            assert task_id in sandbox.killed_tasks

            await asyncio.sleep(0.05)
            tree = (await client.get(f"/tasks/{task_id[:8]}/tree")).json()
            assert tree["task"]["status"] == "cancelled"
            for root in tree["roots"]:
                assert root["status"] == "cancelled"
                for child in root["children"]:
                    assert child["status"] == "cancelled"


async def test_coccoc_jail_and_headless_playwright_login(tmp_path: Path) -> None:
    task_ws_root = tmp_path / "workspaces" / "task-1"
    coder_ws = task_ws_root / "coder-1"
    tester_ws = task_ws_root / "tester-1"
    coder_ws.mkdir(parents=True)
    tester_ws.mkdir(parents=True)

    # Rejects URLs and outside files
    with pytest.raises(ValueError, match="Network URLs are forbidden"):
        resolve_jailed_html_file(task_ws_root, tester_ws, "https://example.com/login.html")

    outside = tmp_path / "outside.html"
    outside.write_text("<html></html>", encoding="utf-8")
    with pytest.raises(ValueError, match="Security violation"):
        resolve_jailed_html_file(task_ws_root, tester_ws, str(outside))

    html_file = coder_ws / "login.html"
    html_file.write_text(
        """<!DOCTYPE html>
<html><head><title>Cốc Cốc QA Test</title></head>
<body>
  <form id="f" onsubmit="event.preventDefault(); document.getElementById('msg').textContent = 'WELCOME:' + document.getElementById('email').value;">
    <input type="email" id="email" required />
    <input type="password" id="password" required />
    <button type="submit">Đăng nhập</button>
  </form>
  <div id="msg"></div>
</body></html>""",
        encoding="utf-8",
    )

    try:
        resolve_coccoc_executable()
    except FileNotFoundError:
        pytest.skip("Cốc Cốc browser not installed on this host")

    tester = CocCocBrowserTester(headless=True, slow_mo_ms=20, hold_open_seconds=0.1)
    res = await tester.test_login_page(
        task_id="task-1",
        caller_workspace=tester_ws,
        task_workspaces_root=task_ws_root,
        html_path="login.html",  # Automatically locates sibling coder's login.html!
        email="qa_user@coccoc.com",
        password="MyPassword123",
    )
    assert res.ok is True
    assert "WELCOME:qa_user@coccoc.com" in res.visible_result_text
    assert Path(res.screenshot_path).is_file()
