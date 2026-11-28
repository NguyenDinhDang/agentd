"""Async background task queue worker for the daemon."""

from __future__ import annotations

import asyncio
import logging

from agentd.config import RolesRegistry, Settings
from agentd.core.agent_loop import BudgetExceededError, SingleAgentRunner
from agentd.core.llm_client import LLMClient
from agentd.db.models import TaskModel
from agentd.db.repository import AgentdRepository
from agentd.db.session import DatabaseManager
from agentd.schemas.event import EventType

logger = logging.getLogger("agentd.worker")


class TaskWorker:
    """Consumes queued tasks sequentially/asynchronously until stopped."""

    def __init__(
        self,
        db: DatabaseManager,
        roles_registry: RolesRegistry,
        llm_client: LLMClient,
        settings: Settings,
    ) -> None:
        self.db = db
        self.roles_registry = roles_registry
        self.llm_client = llm_client
        self.settings = settings
        self._wake_event = asyncio.Event()
        self._stop_event = asyncio.Event()
        self._runner_task: asyncio.Task[None] | None = None

    def notify(self) -> None:
        """Signals the worker immediately when a new task is submitted."""
        self._wake_event.set()

    def start(self) -> None:
        if self._runner_task is None or self._runner_task.done():
            self._stop_event.clear()
            self._runner_task = asyncio.create_task(self._run_loop(), name="agentd-task-worker")

    async def stop(self, drain_seconds: float = 0.15) -> None:
        self._stop_event.set()
        self._wake_event.set()
        if self._runner_task is not None:
            try:
                await asyncio.wait_for(self._runner_task, timeout=drain_seconds)
            except TimeoutError:
                self._runner_task.cancel()
                try:
                    await self._runner_task
                except asyncio.CancelledError:
                    pass
            finally:
                self._runner_task = None

    async def process_one_if_available(self) -> bool:
        """Claims and executes a single queued task. Returns True if a task was processed."""
        async with self.db.session() as session:
            repo = AgentdRepository(session)
            task = await repo.claim_next_queued_task()

        if task is None:
            return False

        await self._execute_task(task)
        return True

    async def _execute_task(self, task: TaskModel) -> None:
        runner = SingleAgentRunner(
            db=self.db,
            roles_registry=self.roles_registry,
            llm_client=self.llm_client,
            settings=self.settings,
        )
        try:
            result = await runner.run_supervisor(task)
            async with self.db.session() as session:
                repo = AgentdRepository(session)
                refreshed = await repo.resolve_task(task.id)
                total_tokens = refreshed.total_tokens if refreshed else result.tokens_used
                await repo.complete_task(
                    task_id=task.id,
                    summary=result.summary,
                    total_tokens=total_tokens,
                )
        except BudgetExceededError as exc:
            await self._fail_task_safely(task.id, str(exc), EventType.BUDGET_EXCEEDED)
        except Exception as exc:
            logger.exception("Task %s failed: %s", task.id, exc)
            await self._fail_task_safely(task.id, str(exc), EventType.ERROR)

    async def _fail_task_safely(
        self,
        task_id: str,
        error_message: str,
        event_type: EventType,
    ) -> None:
        async with self.db.session() as session:
            repo = AgentdRepository(session)
            refreshed = await repo.resolve_task(task_id)
            total_tokens = refreshed.total_tokens if refreshed else 0
            await repo.fail_task(
                task_id=task_id,
                error_message=error_message,
                total_tokens=total_tokens,
                event_type=event_type,
            )

    async def _run_loop(self) -> None:
        while not self._stop_event.is_set():
            processed = await self.process_one_if_available()
            if processed:
                # Immediately check for more queued tasks before sleeping
                continue

            self._wake_event.clear()
            try:
                await asyncio.wait_for(
                    self._wake_event.wait(),
                    timeout=self.settings.worker_poll_interval_seconds,
                )
            except TimeoutError:
                pass
