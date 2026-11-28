"""HTTP client wrapper for CLI-to-daemon communication (contains zero agent logic)."""

from __future__ import annotations

from typing import Any

import httpx

from agentd.schemas.agent import TaskTreeResponse
from agentd.schemas.event import EventResponse
from agentd.schemas.task import ApprovalResponse, TaskResponse


class DaemonClientError(RuntimeError):
    """Raised when the daemon cannot be reached or returns an API error."""


class DaemonHTTPClient:
    """Thin synchronous HTTP client used by Typer CLI commands."""

    def __init__(
        self,
        base_url: str,
        timeout: float = 10.0,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self._transport = transport

    def _request(self, method: str, path: str, **kwargs: Any) -> httpx.Response:
        try:
            with httpx.Client(
                base_url=self.base_url,
                timeout=self.timeout,
                transport=self._transport,
            ) as client:
                resp = client.request(method, path, **kwargs)
        except httpx.RequestError as exc:
            raise DaemonClientError(
                f"Cannot connect to agentd daemon at {self.base_url}. "
                "Start it first with 'agentd start'."
            ) from exc

        if resp.status_code >= 400:
            try:
                detail = resp.json().get("detail", resp.text)
            except Exception:
                detail = resp.text
            raise DaemonClientError(f"Daemon API error ({resp.status_code}): {detail}")
        return resp

    def health(self) -> dict[str, Any]:
        return dict(self._request("GET", "/health").json())

    def submit_task(self, goal: str, token_budget: int | None = None) -> TaskResponse:
        payload: dict[str, Any] = {"goal": goal}
        if token_budget is not None:
            payload["token_budget"] = token_budget
        data = self._request("POST", "/tasks", json=payload).json()
        return TaskResponse.model_validate(data)

    def list_tasks(self, limit: int = 20) -> list[TaskResponse]:
        data = self._request("GET", "/tasks", params={"limit": limit}).json()
        return [TaskResponse.model_validate(item) for item in data]

    def get_task(self, task_id: str) -> TaskResponse:
        data = self._request("GET", f"/tasks/{task_id}").json()
        return TaskResponse.model_validate(data)

    def get_task_logs(
        self,
        task_id: str,
        after_id: int = 0,
        limit: int = 500,
        run_id: str | None = None,
        event_type: str | None = None,
    ) -> tuple[TaskResponse, list[EventResponse]]:
        params: dict[str, Any] = {"after_id": after_id, "limit": limit}
        if run_id:
            params["run_id"] = run_id
        if event_type:
            params["event_type"] = event_type
        data = self._request(
            "GET",
            f"/tasks/{task_id}/logs",
            params=params,
        ).json()
        task = TaskResponse.model_validate(data["task"])
        events = [EventResponse.model_validate(e) for e in data["events"]]
        return task, events

    def get_run_events(
        self,
        run_id: str,
        after_id: int = 0,
        limit: int = 500,
    ) -> list[EventResponse]:
        data = self._request(
            "GET",
            f"/runs/{run_id}/events",
            params={"after_id": after_id, "limit": limit},
        ).json()
        return [EventResponse.model_validate(e) for e in data]

    def get_task_tree(self, task_id: str) -> TaskTreeResponse:
        data = self._request("GET", f"/tasks/{task_id}/tree").json()
        return TaskTreeResponse.model_validate(data)

    def list_approvals(self, task_id: str) -> list[ApprovalResponse]:
        data = self._request("GET", f"/tasks/{task_id}/approvals").json()
        return [ApprovalResponse.model_validate(item) for item in data]

    def approve_task(self, task_id: str) -> TaskResponse:
        data = self._request("POST", f"/tasks/{task_id}/approve").json()
        return TaskResponse.model_validate(data)

    def kill_task(self, task_id: str, reason: str = "Killed by operator via CLI") -> TaskResponse:
        data = self._request("POST", f"/tasks/{task_id}/kill", json={"reason": reason}).json()
        return TaskResponse.model_validate(data)

    def shutdown(self) -> dict[str, Any]:
        return dict(self._request("POST", "/admin/shutdown").json())
