"""Shared pytest fixtures using isolated temporary SQLite databases."""

from __future__ import annotations

from collections.abc import AsyncIterator
from pathlib import Path

import pytest

from agentd.config import RolesRegistry, Settings, load_roles_registry
from agentd.db.session import DatabaseManager


@pytest.fixture()
def test_settings(tmp_path: Path) -> Settings:
    data_dir = tmp_path / "runtime_data"
    data_dir.mkdir(parents=True, exist_ok=True)
    db_file = (data_dir / "test_agentd.db").resolve().as_posix()
    return Settings(
        host="127.0.0.1",
        port=18765,
        data_dir=data_dir,
        db_url=f"sqlite+aiosqlite:///{db_file}",
        default_task_token_budget=2000,
        default_agent_max_steps=6,
        default_agent_timeout_seconds=5.0,
        worker_poll_interval_seconds=0.05,
        llm_provider="mock",
    )


@pytest.fixture()
async def db_manager(test_settings: Settings) -> AsyncIterator[DatabaseManager]:
    db = DatabaseManager(test_settings.resolved_db_url)
    await db.init_models()
    try:
        yield db
    finally:
        await db.dispose()


@pytest.fixture()
def roles_registry() -> RolesRegistry:
    return load_roles_registry()
