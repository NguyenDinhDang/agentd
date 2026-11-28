"""End-to-end tests for `GET /tasks/{id}/tree` and `agents tree <id>` CLI command."""

from __future__ import annotations

import re

from fastapi.testclient import TestClient
from typer.testing import CliRunner

import agentd.cli.main as cli_main
from agentd.cli.client import DaemonHTTPClient
from agentd.config import Settings
from agentd.core.llm_client import MockLLMClient
from agentd.daemon.app import create_app

runner = CliRunner()


def test_tree_endpoint_and_cli_command(test_settings: Settings, monkeypatch: object) -> None:
    llm = MockLLMClient(
        steps_to_complete=2,
        tokens_per_step=60,
        simulated_delay_seconds=0.01,
        delegate_roles=["researcher", "reviewer"],
    )
    app = create_app(settings=test_settings, llm_client=llm, start_worker=True)

    with TestClient(app) as test_http:
        def _test_client_factory() -> DaemonHTTPClient:
            return DaemonHTTPClient(
                base_url=str(test_http.base_url),
                transport=test_http._transport,  # noqa: SLF001
            )

        monkeypatch.setattr(cli_main, "_client_factory", _test_client_factory)

        res_submit = runner.invoke(
            cli_main.app,
            ["submit", "Audit authentication flow with sub-agents", "--budget", "1500"],
        )
        assert res_submit.exit_code == 0, res_submit.output
        match = re.search(r"Task ID:\s*([0-9a-f\-]{36})", res_submit.output)
        assert match is not None
        short_id = match.group(1)[:8]

        res_logs = runner.invoke(cli_main.app, ["logs", short_id, "-f", "--timeout", "5"])
        assert res_logs.exit_code == 0, res_logs.output
        assert "tool_call" in res_logs.output

        # Verify structured JSON from GET /tasks/{id}/tree
        api_tree = test_http.get(f"/tasks/{short_id}/tree")
        assert api_tree.status_code == 200
        tree_data = api_tree.json()
        assert tree_data["total_agents"] == 3
        assert tree_data["max_depth_reached"] == 1
        assert len(tree_data["roots"]) == 1
        child_roles = [c["role"] for c in tree_data["roots"][0]["children"]]
        assert child_roles == ["researcher", "reviewer"]

        # Verify Rich CLI output of `agents tree <id>`
        res_tree = runner.invoke(cli_main.app, ["tree", short_id])
        assert res_tree.exit_code == 0, res_tree.output
        assert "[supervisor]" in res_tree.output
        assert "[researcher]" in res_tree.output
        assert "[reviewer]" in res_tree.output
        assert "agents=3" in res_tree.output
        assert "max_depth=1" in res_tree.output
