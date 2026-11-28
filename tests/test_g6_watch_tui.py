"""G6 comprehensive test suite for `agents watch` Textual TUI & SSE streaming."""

from __future__ import annotations

import ast
import asyncio
from pathlib import Path

import httpx
from textual.widgets import Static

from agentd.cli.tui.app import AgentWatchApp
from agentd.cli.tui.stream_client import DaemonWatchStreamClient, WatchFrame
from agentd.config import Settings
from agentd.core.llm_client import MockLLMClient
from agentd.daemon.app import create_app
from agentd.schemas.watch import TaskStage
from tests.fake_event_generator import ControllableFakeStreamClient, FakeEventGenerator


def test_tui_package_has_zero_db_or_core_imports() -> None:
    """Verifies TUI is strictly a read-only client with zero DB, ORM, or core agent imports."""
    tui_dir = Path(__file__).resolve().parent.parent / "agentd" / "cli" / "tui"
    forbidden_prefixes = ("agentd.db", "agentd.core", "sqlalchemy", "aiosqlite")

    for py_file in tui_dir.glob("*.py"):
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert not alias.name.startswith(forbidden_prefixes), (
                        f"Forbidden import '{alias.name}' in {py_file.name}"
                    )
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert not node.module.startswith(forbidden_prefixes), (
                    f"Forbidden import from '{node.module}' in {py_file.name}"
                )


async def test_tui_50_agents_spawn_swimlanes_reviewer_and_task_done() -> None:
    """50 sub-agents spawning concurrently + reviewer verdicts + task completion."""
    gen = FakeEventGenerator()
    snap = gen.make_initial_snapshot(max_total_agents=60)
    client = ControllableFakeStreamClient(snap)
    app = AgentWatchApp(stream_client=client, ascii_only=False)

    async with app.run_test(size=(140, 42)) as pilot:
        await pilot.pause(0.15)
        assert app.watch_state.compute_stage() == TaskStage.PLANNING

        # Spawn 50 sub-agents simultaneously
        for ev in gen.generate_spawn_wave(count=50):
            await client.push(WatchFrame(kind="event", payload=ev))

        await pilot.pause(0.25)
        assert len(app.watch_state.agents_by_id) == 51  # 1 supervisor + 50 sub-agents
        assert app.watch_state.active_agents_count() == 51
        assert app.watch_state.compute_stage() == TaskStage.WORKING

        tree_text = str(app.query_one("#agent-tree-body", Static).render())
        assert "supervisor" in tree_text
        assert "researcher" in tree_text
        assert "coder" in tree_text

        swimlane_text = str(app.query_one("#swimlane-body", Static).render())
        assert "Timeline Swimlanes" in swimlane_text
        assert "+26 more agents" in swimlane_text

        # Emit reviewer conclusion & task completion
        for ev in gen.generate_reviewer_verdicts():
            await client.push(WatchFrame(kind="event", payload=ev))
        for ev in gen.generate_task_done_events("Payment gateway verified by 50 agents."):
            await client.push(WatchFrame(kind="event", payload=ev))

        await pilot.pause(0.25)
        assert app.watch_state.compute_stage() == TaskStage.DONE

        header_text = str(app.query_one("#stage-header", Static).render())
        assert "COMPLETED" in header_text
        assert "DONE" in header_text

        tree_done_text = str(app.query_one("#agent-tree-body", Static).render())
        assert "OUTPUT:" in tree_done_text
        assert "Payment gateway verified by 50 agents." in tree_done_text

        rev_text = str(app.query_one("#reviewer-body", Static).render())
        assert "Audit PASSED" in rev_text
        assert "1,400" in rev_text


async def test_tui_burst_500_events_capped_at_10_fps_and_deduplicated() -> None:
    """500 events arriving in a tight burst must coalesce into <=4 redraws in 250ms and drop 0 events."""
    gen = FakeEventGenerator()
    snap = gen.make_initial_snapshot()
    client = ControllableFakeStreamClient(snap)
    app = AgentWatchApp(stream_client=client, ascii_only=False)

    async with app.run_test(size=(120, 36)) as pilot:
        await pilot.pause(0.15)
        baseline_flushes = app.render_flush_count

        burst = gen.generate_burst_llm_events(count=500)
        for ev in burst:
            app.enqueue_frame(WatchFrame(kind="event", payload=ev))
        # Also re-enqueue duplicate events to prove idempotency
        for dup_ev in burst[:20]:
            app.enqueue_frame(WatchFrame(kind="event", payload=dup_ev))

        await pilot.pause(0.25)
        flushes_during_burst = app.render_flush_count - baseline_flushes
        # In 0.25s at <=10 Hz, at most 3 flushes can execute!
        assert 1 <= flushes_during_burst <= 4
        assert app.watch_state.last_event_id == burst[-1].id
        assert app.watch_state.task is not None
        assert app.watch_state.task.total_tokens == 500 * 50


async def test_tui_daemon_killed_mid_stream_shows_offline_and_reconnects() -> None:
    """Daemon disconnect updates Footer to RECONNECTING/OFFLINE and resumes cleanly when back ONLINE."""
    gen = FakeEventGenerator()
    snap = gen.make_initial_snapshot()
    client = ControllableFakeStreamClient(snap)
    app = AgentWatchApp(stream_client=client, ascii_only=False)

    async with app.run_test(size=(120, 36)) as pilot:
        await pilot.pause(0.15)
        footer_online = str(app.query_one("#watch-footer", Static).render())
        assert "ONLINE" in footer_online

        # Simulate daemon killed mid-flight
        await client.push(WatchFrame(kind="connection", payload="RECONNECTING"))
        await pilot.pause(0.22)
        assert "RECONNECTING" in str(app.query_one("#watch-footer", Static).render())

        await client.push(WatchFrame(kind="connection", payload="OFFLINE"))
        await pilot.pause(0.22)
        assert "OFFLINE" in str(app.query_one("#watch-footer", Static).render())

        # Daemon comes back online and streams next event without gap
        await client.push(WatchFrame(kind="connection", payload="ONLINE"))
        next_events = gen.generate_burst_llm_events(count=2)
        for ev in next_events:
            await client.push(WatchFrame(kind="event", payload=ev))
        await pilot.pause(0.25)

        assert "ONLINE" in str(app.query_one("#watch-footer", Static).render())
        assert app.watch_state.last_event_id == next_events[-1].id


async def test_tui_masks_api_keys_and_tokens_across_all_panels() -> None:
    """No API key, GitHub token, Bearer JWT, or password may ever appear unredacted in TUI."""
    raw_openai = "sk-proj-RealLookingSecretKey1234567890"
    raw_live = "sk-live-99887766554433221100"
    raw_google = "AIzaSyD9876543210abcdefghijklmnopqr"
    raw_gh = "ghp_abcdefghijklmnopqrstuvwxyz123456"
    raw_pwd = "SuperSecretPassword2026!"

    gen = FakeEventGenerator(goal=f"Deploy with api_key={raw_openai} and selector input[type='password'] [/dim] C:\\path\\")
    snap = gen.make_initial_snapshot()
    client = ControllableFakeStreamClient(snap)
    app = AgentWatchApp(stream_client=client, ascii_only=False)

    async with app.run_test(size=(130, 40)) as pilot:
        for ev in gen.generate_secret_leak_events():
            await client.push(WatchFrame(kind="event", payload=ev))
        await pilot.pause(0.25)

        combined_screen_text = "\n".join(
            str(app.query_one(sel, Static).render())
            for sel in (
                "#stage-header",
                "#agent-tree-body",
                "#log-tail-body",
                "#swimlane-body",
                "#reviewer-body",
                "#watch-footer",
            )
        )
        assert "***REDACTED***" in combined_screen_text
        for secret in (raw_openai, raw_live, raw_google, raw_gh, raw_pwd):
            assert secret not in combined_screen_text


async def test_tui_hotkeys_require_two_step_confirmation_and_filter_cycles() -> None:
    """Pressing `a` or `k` once NEVER executes the action; confirmation modal must be accepted."""
    gen = FakeEventGenerator()
    snap = gen.make_initial_snapshot()
    client = ControllableFakeStreamClient(snap)
    app = AgentWatchApp(stream_client=client, ascii_only=False)

    async with app.run_test(size=(120, 36)) as pilot:
        for ev in gen.generate_spawn_wave(count=2):
            await client.push(WatchFrame(kind="event", payload=ev))
        await pilot.pause(0.20)

        # Single press 'k' -> opens modal, MUST NOT call kill API!
        await pilot.press("k")
        await pilot.pause(0.10)
        assert client.kill_calls == []

        # Cancel with 'n' -> still zero calls!
        await pilot.press("n")
        await pilot.pause(0.10)
        assert client.kill_calls == []

        # Two-step 'k' -> 'y' -> executes kill via client API!
        await pilot.press("k")
        await pilot.pause(0.10)
        await pilot.press("y")
        await pilot.pause(0.15)
        assert client.kill_calls == [snap.task.id]

        # Two-step 'a' -> 'n' (cancelled) vs 'a' -> 'y' (approved)
        await pilot.press("a")
        await pilot.pause(0.10)
        await pilot.press(" escape") if False else await pilot.press("escape")
        await pilot.pause(0.10)
        assert client.approve_calls == []

        await pilot.press("a")
        await pilot.pause(0.10)
        await pilot.press("y")
        await pilot.pause(0.15)
        assert client.approve_calls == [snap.task.id]

        # Agent filter cycling with 'f'
        assert app.watch_state.selected_agent_filter is None
        await pilot.press("f")
        await pilot.pause(0.15)
        assert app.watch_state.selected_agent_filter == gen.root_agent_id


async def test_tui_narrow_80_columns_and_ascii_mode() -> None:
    """80-col terminal hides non-essential panels (5 & 6) and --ascii uses 7-bit characters."""
    gen = FakeEventGenerator()
    snap = gen.make_initial_snapshot()
    client = ControllableFakeStreamClient(snap)
    app = AgentWatchApp(stream_client=client, ascii_only=True)

    async with app.run_test(size=(80, 24)) as pilot:
        for ev in gen.generate_spawn_wave(count=2):
            await client.push(WatchFrame(kind="event", payload=ev))
        await pilot.pause(0.25)

        assert app.screen.has_class("narrow")
        assert app.query_one("#bottom-row").display is False

        tree_ascii = str(app.query_one("#agent-tree-body", Static).render())
        assert "+--" in tree_ascii or "\\--" in tree_ascii
        assert "█" not in tree_ascii
        assert "└──" not in tree_ascii


async def test_daemon_sse_and_watch_snapshot_gapless_e2e(test_settings: Settings) -> None:
    """Verifies real daemon `/watch-snapshot` + `/stream` SSE with `DaemonWatchStreamClient`."""
    llm = MockLLMClient(
        steps_to_complete=2,
        tokens_per_step=60,
        simulated_delay_seconds=0.03,
        delegate_roles=["researcher", "reviewer"],
    )
    app = create_app(settings=test_settings, llm_client=llm, start_worker=True)

    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://watchtest") as http:
            sub = await http.post("/tasks", json={"goal": "Verify gapless SSE watch", "token_budget": 2000})
            task_id = sub.json()["id"]

        stream_client = DaemonWatchStreamClient(
            base_url="http://watchtest",
            task_id=task_id[:8],
            transport=transport,
        )
        tui_app = AgentWatchApp(stream_client=stream_client)
        async with tui_app.run_test(size=(120, 36)) as pilot:
            for _ in range(30):
                await pilot.pause(0.10)
                if tui_app.watch_state.compute_stage() == TaskStage.DONE:
                    break

            assert tui_app.watch_state.compute_stage() == TaskStage.DONE
            assert len(tui_app.watch_state.agents_by_id) == 3
            seen_ids = [e.id for e in tui_app.watch_state.events]
            # Strictly contiguous monotonic event IDs with zero gaps and zero duplicates!
            assert seen_ids == list(range(seen_ids[0], seen_ids[-1] + 1))


async def test_tui_inline_prompt_submits_task_without_leaving_watch() -> None:
    """Typing a prompt in #prompt-input submits via daemon API and switches watch stream to new task."""
    gen = FakeEventGenerator()
    snap = gen.make_initial_snapshot()
    client = ControllableFakeStreamClient(snap)
    app = AgentWatchApp(stream_client=client, ascii_only=False)

    async with app.run_test(size=(120, 36)) as pilot:
        await pilot.pause(0.15)
        await pilot.press("i")
        await pilot.pause(0.05)

        # Typing 'a' and 'k' inside the focused prompt input must NOT trigger approve/kill modals!
        for ch in "Make a dark login":
            await pilot.press(ch)
        await pilot.pause(0.05)
        assert client.approve_calls == []
        assert client.kill_calls == []

        await pilot.press("enter")
        await pilot.pause(0.25)

        assert client.submit_calls == ["Make a dark login"]
        assert app.watch_state.task is not None
        assert app.watch_state.task.id.startswith("newtask1")
        header_text = str(app.query_one("#stage-header").render())
        assert "newtask1" in header_text
