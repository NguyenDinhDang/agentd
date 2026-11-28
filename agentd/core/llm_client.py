"""LLM client interfaces with structured tool-calling, call caps, and secret isolation."""

from __future__ import annotations

import asyncio
import json
import os
import time
import uuid
from collections.abc import Callable
from typing import Any, Literal, Protocol

import httpx
from pydantic import BaseModel, Field

from agentd.config import Settings
from agentd.schemas.agent import AgentMessage, ToolCallRequest

FINAL_PREFIX = "FINAL_ANSWER:"

AGENT_TOOLS_OPENAI_SCHEMA: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "spawn_agent",
            "description": (
                "Spawn an asynchronous sub-agent using a fixed role from roles.yaml "
                "with its own isolated workspace."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "role": {
                        "type": "string",
                        "description": "Role name from roles.yaml (e.g. researcher, coder, reviewer).",
                    },
                    "goal": {
                        "type": "string",
                        "description": "Specific sub-goal assigned to this sub-agent.",
                    },
                },
                "required": ["role", "goal"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "wait_for",
            "description": "Wait for spawned sub-agents to finish and retrieve structured results.",
            "parameters": {
                "type": "object",
                "properties": {
                    "agent_ids": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "List of spawned sub-agent IDs to await.",
                    }
                },
                "required": ["agent_ids"],
            },
        },
    },
]


class LLMCallLimitError(RuntimeError):
    """Raised when per-instance LLM call safety ceiling is exceeded (Part 0.4)."""


class LLMResponse(BaseModel):
    """Structured response from an LLM invocation (text and/or tool calls)."""

    content: str
    tool_calls: list[ToolCallRequest] = Field(default_factory=list)
    prompt_tokens: int = Field(ge=0)
    completion_tokens: int = Field(ge=0)
    total_tokens: int = Field(ge=0)
    finish_reason: Literal["stop", "final", "step", "tool_calls"] = "step"
    is_final: bool = False
    model: str
    latency_ms: float = Field(ge=0.0)


class LLMClient(Protocol):
    """Protocol implemented by deterministic mock, scripted, and real LLM providers."""

    async def generate(
        self,
        messages: list[AgentMessage],
        step: int,
        max_steps: int,
        role: str = "supervisor",
        depth: int = 0,
        tools_enabled: bool = False,
    ) -> LLMResponse: ...


class MockLLMClient:
    """Deterministic multi-step LLM stub supporting both single-agent and sub-agent delegation."""

    def __init__(
        self,
        steps_to_complete: int = 2,
        tokens_per_step: int = 120,
        simulated_delay_seconds: float = 0.02,
        max_calls: int = 20,
        model_name: str = "mock-supervisor-v1",
        delegate_roles: list[str] | None = None,
    ) -> None:
        self.steps_to_complete = steps_to_complete
        self.tokens_per_step = tokens_per_step
        self.simulated_delay_seconds = simulated_delay_seconds
        self.max_calls = max_calls
        self.model_name = model_name
        self.delegate_roles = list(delegate_roles) if delegate_roles else []
        self.calls_made = 0

    async def generate(
        self,
        messages: list[AgentMessage],
        step: int,
        max_steps: int,
        role: str = "supervisor",
        depth: int = 0,
        tools_enabled: bool = False,
    ) -> LLMResponse:
        if self.calls_made >= self.max_calls:
            raise LLMCallLimitError(
                f"Exceeded safety cap of {self.max_calls} LLM calls in a single test/run."
            )

        start = time.perf_counter()
        if self.simulated_delay_seconds > 0:
            await asyncio.sleep(self.simulated_delay_seconds)
        self.calls_made += 1

        user_goal = next((m.content for m in messages if m.role == "user"), "unspecified goal")
        prompt_tokens = max(20, self.tokens_per_step // 2)
        completion_tokens = max(10, self.tokens_per_step - prompt_tokens)
        total_tokens = prompt_tokens + completion_tokens
        latency_ms = round((time.perf_counter() - start) * 1000, 2)

        # Optional supervisor delegation workflow for G2+
        if tools_enabled and depth == 0 and role == "supervisor" and self.delegate_roles:
            if step == 1:
                tool_calls = [
                    ToolCallRequest(
                        id=f"call_{uuid.uuid4().hex[:8]}",
                        name="spawn_agent",
                        arguments={
                            "role": sub_role,
                            "goal": f"[{sub_role}] Handle sub-task for: {user_goal[:120]}",
                        },
                    )
                    for sub_role in self.delegate_roles
                ]
                return LLMResponse(
                    content=f"Delegating work to sub-agents: {', '.join(self.delegate_roles)}.",
                    tool_calls=tool_calls,
                    prompt_tokens=prompt_tokens,
                    completion_tokens=completion_tokens,
                    total_tokens=total_tokens,
                    finish_reason="tool_calls",
                    is_final=False,
                    model=self.model_name,
                    latency_ms=latency_ms,
                )

            if step == 2:
                spawned_ids: list[str] = []
                for msg in messages:
                    if msg.role == "tool":
                        try:
                            parsed = json.loads(msg.content)
                            aid = parsed.get("output", {}).get("agent_id")
                            if parsed.get("ok") and aid:
                                spawned_ids.append(aid)
                        except json.JSONDecodeError:
                            pass

                if spawned_ids:
                    return LLMResponse(
                        content=f"Waiting for {len(spawned_ids)} spawned sub-agents.",
                        tool_calls=[
                            ToolCallRequest(
                                id=f"call_{uuid.uuid4().hex[:8]}",
                                name="wait_for",
                                arguments={"agent_ids": spawned_ids},
                            )
                        ],
                        prompt_tokens=prompt_tokens,
                        completion_tokens=completion_tokens,
                        total_tokens=total_tokens,
                        finish_reason="tool_calls",
                        is_final=False,
                        model=self.model_name,
                        latency_ms=latency_ms,
                    )

            # Step >= 3: Synthesize structured sub-agent outputs
            sub_summaries: list[str] = []
            for msg in messages:
                if msg.role == "tool":
                    try:
                        parsed = json.loads(msg.content)
                        results_map = parsed.get("output", {}).get("results", {})
                        for aid, res in results_map.items():
                            sub_summaries.append(f"{aid[:8]}({res.get('status')}): {res.get('summary')}")
                    except json.JSONDecodeError:
                        pass

            joined = " | ".join(sub_summaries) if sub_summaries else "no sub-agent outputs"
            summary = (
                f"{FINAL_PREFIX} Synthesized {len(sub_summaries)} sub-agent results "
                f"for '{user_goal[:100]}' -> [{joined}]"
            )
            return LLMResponse(
                content=summary,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                total_tokens=total_tokens,
                finish_reason="final",
                is_final=True,
                model=self.model_name,
                latency_ms=latency_ms,
            )

        if step >= self.steps_to_complete:
            summary = (
                f"{FINAL_PREFIX} [{role}] Completed analysis and execution plan "
                f"for goal: '{user_goal[:160]}'"
            )
            return LLMResponse(
                content=summary,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                total_tokens=total_tokens,
                finish_reason="final",
                is_final=True,
                model=self.model_name,
                latency_ms=latency_ms,
            )

        thought = (
            f"Step {step}/{max_steps} ({role}): Decomposing requirements and validating constraints "
            f"for '{user_goal[:120]}'."
        )
        return LLMResponse(
            content=thought,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=total_tokens,
            finish_reason="step",
            is_final=False,
            model=self.model_name,
            latency_ms=latency_ms,
        )


DecisionFn = Callable[[list[AgentMessage], int, int, str, int], LLMResponse]


class ScriptedLLMClient:
    """Programmable LLM stub for deterministic multi-agent limit and edge-case tests."""

    def __init__(self, decision_fn: DecisionFn, max_calls: int = 20) -> None:
        self._decision_fn = decision_fn
        self._max_calls = max_calls
        self.calls_made = 0

    async def generate(
        self,
        messages: list[AgentMessage],
        step: int,
        max_steps: int,
        role: str = "supervisor",
        depth: int = 0,
        tools_enabled: bool = False,
    ) -> LLMResponse:
        if self.calls_made >= self._max_calls:
            raise LLMCallLimitError(f"Exceeded safety cap of {self._max_calls} LLM calls.")
        self.calls_made += 1
        await asyncio.sleep(0)
        return self._decision_fn(messages, step, max_steps, role, depth)


class OpenAICompatibleLLMClient:
    """OpenAI-compatible chat completions client with native tool calling."""

    def __init__(
        self,
        base_url: str,
        model: str,
        api_key: str,
        max_calls: int = 20,
        request_timeout_seconds: float = 30.0,
    ) -> None:
        if not api_key:
            raise ValueError("LLM API key must be provided via environment variable.")
        self._base_url = base_url.rstrip("/")
        self._model = model
        self._api_key = api_key
        self._max_calls = min(max_calls, 20)
        self._timeout = request_timeout_seconds
        self.calls_made = 0

    async def generate(
        self,
        messages: list[AgentMessage],
        step: int,
        max_steps: int,
        role: str = "supervisor",
        depth: int = 0,
        tools_enabled: bool = False,
    ) -> LLMResponse:
        if self.calls_made >= self._max_calls:
            raise LLMCallLimitError(
                f"Exceeded safety cap of {self._max_calls} LLM calls in this run."
            )

        payload_messages: list[dict[str, Any]] = []
        for m in messages:
            if m.role == "assistant" and m.tool_calls:
                payload_messages.append(
                    {
                        "role": "assistant",
                        "content": m.content or "",
                        "tool_calls": [
                            {
                                "id": tc.id,
                                "type": "function",
                                "function": {
                                    "name": tc.name,
                                    "arguments": json.dumps(tc.arguments),
                                },
                            }
                            for tc in m.tool_calls
                        ],
                    }
                )
            elif m.role == "tool":
                payload_messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": m.tool_call_id or "",
                        "content": m.content,
                    }
                )
            else:
                payload_messages.append({"role": m.role, "content": m.content})

        payload_messages.append(
            {
                "role": "system",
                "content": (
                    f"Current step {step} of {max_steps} (role={role}, depth={depth}). "
                    f"When ready to conclude, prefix your response with '{FINAL_PREFIX}'."
                ),
            }
        )

        req_body: dict[str, Any] = {
            "model": self._model,
            "messages": payload_messages,
            "max_tokens": 600,
            "temperature": 0.2,
        }
        if tools_enabled:
            req_body["tools"] = AGENT_TOOLS_OPENAI_SCHEMA

        start = time.perf_counter()
        async with httpx.AsyncClient(timeout=self._timeout) as client:
            resp = await client.post(
                f"{self._base_url}/chat/completions",
                headers={"Authorization": f"Bearer {self._api_key}"},
                json=req_body,
            )
            resp.raise_for_status()
            data = resp.json()

        self.calls_made += 1
        latency_ms = round((time.perf_counter() - start) * 1000, 2)
        msg_obj = data["choices"][0]["message"]
        content: str = (msg_obj.get("content") or "").strip()

        parsed_tool_calls: list[ToolCallRequest] = []
        for raw_tc in msg_obj.get("tool_calls") or []:
            fn = raw_tc.get("function") or {}
            try:
                args = json.loads(fn.get("arguments") or "{}")
            except json.JSONDecodeError:
                args = {}
            parsed_tool_calls.append(
                ToolCallRequest(
                    id=raw_tc.get("id") or f"call_{uuid.uuid4().hex[:8]}",
                    name=fn.get("name") or "",
                    arguments=args,
                )
            )

        usage = data.get("usage") or {}
        prompt_tokens = int(usage.get("prompt_tokens", 0))
        completion_tokens = int(usage.get("completion_tokens", 0))
        total_tokens = int(usage.get("total_tokens", prompt_tokens + completion_tokens))
        is_final = (not parsed_tool_calls) and (
            content.startswith(FINAL_PREFIX) or (step == max_steps)
        )

        return LLMResponse(
            content=content,
            tool_calls=parsed_tool_calls,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=total_tokens,
            finish_reason="tool_calls" if parsed_tool_calls else ("final" if is_final else "step"),
            is_final=is_final,
            model=self._model,
            latency_ms=latency_ms,
        )


def build_llm_client(settings: Settings) -> LLMClient:
    if settings.llm_provider == "openai":
        key = (
            settings.llm_api_key.get_secret_value()
            if settings.llm_api_key is not None
            else os.environ.get("OPENAI_API_KEY", "")
        )
        return OpenAICompatibleLLMClient(
            base_url=settings.llm_base_url,
            model=settings.llm_model,
            api_key=key,
            max_calls=settings.llm_max_calls_per_run,
        )
    return MockLLMClient(
        max_calls=settings.llm_max_calls_per_run,
        delegate_roles=["researcher", "coder"],
    )
