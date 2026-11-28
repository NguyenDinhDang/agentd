"""LLM client interfaces with strict call caps and secret isolation."""

from __future__ import annotations

import asyncio
import os
import time
from typing import Literal, Protocol

import httpx
from pydantic import BaseModel, Field

from agentd.config import Settings
from agentd.schemas.agent import AgentMessage

FINAL_PREFIX = "FINAL_ANSWER:"


class LLMCallLimitError(RuntimeError):
    """Raised when per-instance LLM call safety ceiling is exceeded (Part 0.4)."""


class LLMResponse(BaseModel):
    """Structured response from an LLM invocation."""

    content: str
    prompt_tokens: int = Field(ge=0)
    completion_tokens: int = Field(ge=0)
    total_tokens: int = Field(ge=0)
    finish_reason: Literal["stop", "final", "step"] = "step"
    is_final: bool = False
    model: str
    latency_ms: float = Field(ge=0.0)


class LLMClient(Protocol):
    """Protocol implemented by both deterministic mock and real LLM providers."""

    async def generate(
        self,
        messages: list[AgentMessage],
        step: int,
        max_steps: int,
    ) -> LLMResponse: ...


class MockLLMClient:
    """Deterministic multi-step LLM stub for local verification and automated tests."""

    def __init__(
        self,
        steps_to_complete: int = 2,
        tokens_per_step: int = 120,
        simulated_delay_seconds: float = 0.02,
        max_calls: int = 20,
        model_name: str = "mock-supervisor-v1",
    ) -> None:
        self.steps_to_complete = steps_to_complete
        self.tokens_per_step = tokens_per_step
        self.simulated_delay_seconds = simulated_delay_seconds
        self.max_calls = max_calls
        self.model_name = model_name
        self.calls_made = 0

    async def generate(
        self,
        messages: list[AgentMessage],
        step: int,
        max_steps: int,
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

        if step >= self.steps_to_complete:
            summary = f"{FINAL_PREFIX} Completed analysis and execution plan for goal: '{user_goal[:160]}'"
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
            f"Step {step}/{max_steps}: Decomposing requirements and validating constraints "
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


class OpenAICompatibleLLMClient:
    """OpenAI-compatible chat completions client. Secrets read strictly from env/SecretStr."""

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
    ) -> LLMResponse:
        if self.calls_made >= self._max_calls:
            raise LLMCallLimitError(
                f"Exceeded safety cap of {self._max_calls} LLM calls in this run."
            )

        payload_messages = [{"role": m.role, "content": m.content} for m in messages]
        payload_messages.append(
            {
                "role": "system",
                "content": (
                    f"Current step {step} of {max_steps}. "
                    f"When ready to conclude, prefix your response with '{FINAL_PREFIX}'."
                ),
            }
        )

        start = time.perf_counter()
        async with httpx.AsyncClient(timeout=self._timeout) as client:
            resp = await client.post(
                f"{self._base_url}/chat/completions",
                headers={"Authorization": f"Bearer {self._api_key}"},
                json={
                    "model": self._model,
                    "messages": payload_messages,
                    "max_tokens": 600,
                    "temperature": 0.2,
                },
            )
            resp.raise_for_status()
            data = resp.json()

        self.calls_made += 1
        latency_ms = round((time.perf_counter() - start) * 1000, 2)
        content: str = data["choices"][0]["message"]["content"].strip()
        usage = data.get("usage") or {}
        prompt_tokens = int(usage.get("prompt_tokens", 0))
        completion_tokens = int(usage.get("completion_tokens", 0))
        total_tokens = int(usage.get("total_tokens", prompt_tokens + completion_tokens))
        is_final = content.startswith(FINAL_PREFIX) or (step == max_steps)

        return LLMResponse(
            content=content,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=total_tokens,
            finish_reason="final" if is_final else "step",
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
    return MockLLMClient(max_calls=settings.llm_max_calls_per_run)
