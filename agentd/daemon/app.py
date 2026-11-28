"""FastAPI application factory and lifespan management."""

from __future__ import annotations

from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass

from fastapi import FastAPI

from agentd import __version__
from agentd.config import RolesRegistry, Settings, get_settings, load_roles_registry
from agentd.core.browser_tester import BrowserTester
from agentd.core.llm_client import LLMClient, build_llm_client
from agentd.core.sandbox import SandboxRunner
from agentd.core.task_queue import TaskWorker
from agentd.daemon.routes import router
from agentd.db.repository import AgentdRepository
from agentd.db.session import DatabaseManager


@dataclass
class DaemonRuntime:
    settings: Settings
    db: DatabaseManager
    roles_registry: RolesRegistry
    llm_client: LLMClient
    worker: TaskWorker
    shutdown_callback: Callable[[], None] | None = None


def create_app(
    settings: Settings | None = None,
    llm_client: LLMClient | None = None,
    sandbox_runner: SandboxRunner | None = None,
    browser_tester: BrowserTester | None = None,
    start_worker: bool = True,
) -> FastAPI:
    cfg = settings or get_settings()
    db = DatabaseManager(cfg.resolved_db_url)
    roles_registry = load_roles_registry(cfg.roles_file)
    resolved_llm = llm_client or build_llm_client(cfg)
    worker = TaskWorker(
        db=db,
        roles_registry=roles_registry,
        llm_client=resolved_llm,
        settings=cfg,
        sandbox_runner=sandbox_runner,
        browser_tester=browser_tester,
    )

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        await db.init_models()
        async with db.session() as session:
            recovered = await AgentdRepository(session).recover_interrupted_tasks(
                max_resumes=cfg.max_task_resumes,
            )
            if recovered:
                worker.notify()
        if start_worker:
            worker.start()
        try:
            yield
        finally:
            await worker.stop()
            await db.dispose()

    app = FastAPI(
        title="agentd daemon",
        version=__version__,
        lifespan=lifespan,
    )
    app.state.runtime = DaemonRuntime(
        settings=cfg,
        db=db,
        roles_registry=roles_registry,
        llm_client=resolved_llm,
        worker=worker,
    )
    app.include_router(router)
    return app
