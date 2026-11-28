"""End-to-end CLI tests (`agents submit`, `agents ls`, `agents logs -f`) via Typer CliRunner."""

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


def test_cli_submit_ls_and_logs_follow(test_settings: Settings, monkeypatch: object) -> None:
    llm = MockLLMClient(steps_to_complete=2, tokens_per_step=80, simulated_delay_seconds=0.01)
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
            ["submit", "Implement token budget guardrails", "--budget", "900"],
        )
        assert res_submit.exit_code == 0, res_submit.output
        assert "Task Submitted" in res_submit.output

        match = re.search(r"Task ID:\s*([0-9a-f\-]{36})", res_submit.output)
        assert match is not None
        task_id = match.group(1)

        res_logs = runner.invoke(
            cli_main.app,
            ["logs", task_id[:8], "-f", "--timeout", "5"],
        )
        assert res_logs.exit_code == 0, res_logs.output
        assert "llm_call" in res_logs.output
        assert "[RESULT]" in res_logs.output

        res_ls = runner.invoke(cli_main.app, ["ls"])
        assert res_ls.exit_code == 0, res_ls.output
        assert task_id[:8] in res_ls.output
        assert "completed" in res_ls.output


def test_cli_handles_offline_daemon_gracefully(monkeypatch: object) -> None:
    def _offline_factory() -> DaemonHTTPClient:
        return DaemonHTTPClient(base_url="http://127.0.0.1:19999", timeout=0.3)

    monkeypatch.setattr(cli_main, "_client_factory", _offline_factory)
    res = runner.invoke(cli_main.app, ["ls"])
    assert res.exit_code == 1
    assert "Cannot connect to agentd daemon" in res.output
