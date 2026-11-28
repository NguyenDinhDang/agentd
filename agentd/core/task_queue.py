"""Async background task queue worker supporting approval wakeup and kill switch."""

from __future__ import annotations

import asyncio
import logging

from agentd.config import RolesRegistry, Settings
from agentd.core.agent_loop import SingleAgentRunner
from agentd.core.browser_tester import BrowserTester
from agentd.core.llm_client import LLMClient
from agentd.core.sandbox import SandboxRunner
from agentd.core.tree_runtime import BudgetExceededError, TaskKilledError, TaskTreeCoordinator
from agentd.db.models import TaskModel
from agentd.db.repository import AgentdRepository
from agentd.db.session import DatabaseManager
from agentd.schemas.event import EventType
from agentd.schemas.task import TaskStatus

logger = logging.getLogger("agentd.worker")


class TaskWorker:
    """Consumes queued tasks and coordinates live approval signals & kill switches."""

    def __init__(
        self,
        db: DatabaseManager,
        roles_registry: RolesRegistry,
        llm_client: LLMClient,
        settings: Settings,
        sandbox_runner: SandboxRunner | None = None,
        browser_tester: BrowserTester | None = None,
    ) -> None:
        self.db = db
        self.roles_registry = roles_registry
        self.llm_client = llm_client
        self.settings = settings
        self.sandbox_runner = sandbox_runner
        self.browser_tester = browser_tester
        self._wake_event = asyncio.Event()
        self._stop_event = asyncio.Event()
        self._runner_task: asyncio.Task[None] | None = None
        self._active_coordinators: dict[str, TaskTreeCoordinator] = {}

    def notify(self) -> None:
        self._wake_event.set()

    def is_task_live(self, task_id: str) -> bool:
        return task_id in self._active_coordinators

    def notify_task_approved(self, task_id: str) -> bool:
        coord = self._active_coordinators.get(task_id)
        if coord is not None:
            coord.notify_approvals_granted()
            return True
        return False

    async def kill_active_task(self, task_id: str, reason: str) -> None:
        coord = self._active_coordinators.get(task_id)
        if coord is not None:
            await coord.kill_tree(reason=reason)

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
            sandbox_runner=self.sandbox_runner,
            browser_tester=self.browser_tester,
            on_coordinator_ready=lambda c: self._active_coordinators.__setitem__(task.id, c),
        )
        try:
            result = await runner.run_supervisor(task)
            async with self.db.session() as session:
                repo = AgentdRepository(session)
                refreshed = await repo.resolve_task(task.id)
                if refreshed and refreshed.status == TaskStatus.CANCELLED.value:
                    return
                total_tokens = refreshed.total_tokens if refreshed else result.tokens_used
                await repo.complete_task(
                    task_id=task.id,
                    summary=result.summary,
                    total_tokens=total_tokens,
                )
        except TaskKilledError:
            # Already transitioned to CANCELLED in DB by kill_task endpoint
            return
        except BudgetExceededError as exc:
            await self._fail_task_safely(task.id, str(exc), EventType.BUDGET_EXCEEDED)
        except Exception as exc:
            logger.exception("Task %s failed: %s", task.id, exc)
            await self._fail_task_safely(task.id, str(exc), EventType.ERROR)
        finally:
            self._active_coordinators.pop(task.id, None)

    async def _fail_task_safely(
        self,
        task_id: str,
        error_message: str,
        event_type: EventType,
    ) -> None:
        async with self.db.session() as session:
            repo = AgentdRepository(session)
            refreshed = await repo.resolve_task(task_id)
            if refreshed and refreshed.status == TaskStatus.CANCELLED.value:
                return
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
                continue

            self._wake_event.clear()
            try:
                await asyncio.wait_for(
                    self._wake_event.wait(),
                    timeout=self.settings.worker_poll_interval_seconds,
                )
            except TimeoutError:
                pass
