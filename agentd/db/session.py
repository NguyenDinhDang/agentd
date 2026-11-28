"""Async SQLAlchemy engine and session management."""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

from sqlalchemy import event
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession, async_sessionmaker, create_async_engine

from agentd.db.models import Base


class DatabaseManager:
    """Owns the async SQLAlchemy engine and session factory for a daemon instance."""

    def __init__(self, db_url: str) -> None:
        self.db_url = db_url
        self.engine: AsyncEngine = create_async_engine(
            db_url,
            future=True,
            connect_args={"timeout": 30} if db_url.startswith("sqlite") else {},
        )
        if db_url.startswith("sqlite"):
            @event.listens_for(self.engine.sync_engine, "connect")
            def _set_sqlite_pragma(dbapi_connection: Any, _connection_record: Any) -> None:
                cursor = dbapi_connection.cursor()
                cursor.execute("PRAGMA journal_mode=WAL;")
                cursor.execute("PRAGMA synchronous=NORMAL;")
                cursor.execute("PRAGMA foreign_keys=ON;")
                cursor.close()

        self.session_factory: async_sessionmaker[AsyncSession] = async_sessionmaker(
            bind=self.engine,
            expire_on_commit=False,
            class_=AsyncSession,
        )

    async def init_models(self) -> None:
        async with self.engine.begin() as conn:
            await conn.run_sync(Base.metadata.create_all)
            if self.db_url.startswith("sqlite"):
                task_cols = {
                    row[1]
                    for row in (await conn.exec_driver_sql("PRAGMA table_info(tasks);")).fetchall()
                }
                if "resume_count" not in task_cols:
                    await conn.exec_driver_sql(
                        "ALTER TABLE tasks ADD COLUMN resume_count INTEGER NOT NULL DEFAULT 0;"
                    )

                agent_cols = {
                    row[1]
                    for row in (await conn.exec_driver_sql("PRAGMA table_info(agents);")).fetchall()
                }
                if "goal" not in agent_cols:
                    await conn.exec_driver_sql(
                        "ALTER TABLE agents ADD COLUMN goal TEXT NOT NULL DEFAULT '';"
                    )
                if "messages_json" not in agent_cols:
                    await conn.exec_driver_sql(
                        "ALTER TABLE agents ADD COLUMN messages_json JSON;"
                    )
                if "model" not in agent_cols:
                    await conn.exec_driver_sql(
                        "ALTER TABLE agents ADD COLUMN model VARCHAR(96) NOT NULL DEFAULT '';"
                    )
                if "max_steps" not in agent_cols:
                    await conn.exec_driver_sql(
                        "ALTER TABLE agents ADD COLUMN max_steps INTEGER NOT NULL DEFAULT 8;"
                    )

    @asynccontextmanager
    async def session(self) -> AsyncIterator[AsyncSession]:
        async with self.session_factory() as session:
            yield session

    async def dispose(self) -> None:
        await self.engine.dispose()
