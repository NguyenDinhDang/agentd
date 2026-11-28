"""LLM client interfaces supporting Mock, Antigravity CLI (`agy --print`), and OpenAI-compatible APIs."""

from __future__ import annotations

import asyncio
import json
import os
import shutil
import time
import uuid
from collections.abc import Callable
from pathlib import Path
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
                        "description": "Role name from roles.yaml (researcher, coder, reviewer).",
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
    {
        "type": "function",
        "function": {
            "name": "write_workspace_file",
            "description": "Write a text/code file inside this agent's isolated workspace directory.",
            "parameters": {
                "type": "object",
                "properties": {
                    "filename": {
                        "type": "string",
                        "description": "Relative filename inside workspace (e.g. 'login.html').",
                    },
                    "content": {
                        "type": "string",
                        "description": "Complete UTF-8 text content of the file.",
                    },
                },
                "required": ["filename", "content"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_shell",
            "description": "Execute a shell command inside a network-isolated Docker sandbox (requires approval).",
            "parameters": {
                "type": "object",
                "properties": {
                    "command": {"type": "string"},
                },
                "required": ["command"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "browser_test_login",
            "description": "Open Cốc Cốc browser on host screen (requires approval) to test a workspace HTML login page.",
            "parameters": {
                "type": "object",
                "properties": {
                    "html_path": {"type": "string"},
                    "email": {"type": "string"},
                    "password": {"type": "string"},
                },
                "required": ["html_path", "email", "password"],
            },
        },
    },
]

AGY_TURN_JSON_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "thought": {
            "type": "string",
            "description": "Concise reasoning for the current step.",
        },
        "tool_calls": {
            "type": "array",
            "description": "Zero or more daemon tools to invoke on this step. Leave empty when concluding.",
            "items": {
                "type": "object",
                "properties": {
                    "name": {
                        "type": "string",
                        "enum": [
                            "spawn_agent",
                            "wait_for",
                            "write_workspace_file",
                            "run_shell",
                            "browser_test_login",
                        ],
                    },
                    "role": {
                        "type": "string",
                        "description": "For spawn_agent: role name from [researcher, coder, tester, reviewer].",
                    },
                    "goal": {
                        "type": "string",
                        "description": "For spawn_agent: detailed goal for the sub-agent.",
                    },
                    "agent_ids": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "For wait_for: list of spawned sub-agent UUIDs.",
                    },
                    "filename": {
                        "type": "string",
                        "description": "For write_workspace_file: relative path like 'login.html'.",
                    },
                    "content": {
                        "type": "string",
                        "description": "For write_workspace_file: full file content.",
                    },
                    "command": {
                        "type": "string",
                        "description": "For run_shell: shell command inside sandbox.",
                    },
                    "html_path": {
                        "type": "string",
                        "description": "For browser_test_login: path or filename of login.html.",
                    },
                    "email": {
                        "type": "string",
                        "description": "For browser_test_login: email/username to type.",
                    },
                    "password": {
                        "type": "string",
                        "description": "For browser_test_login: password to type.",
                    },
                },
                "required": ["name"],
            },
        },
        "is_final": {
            "type": "boolean",
            "description": "Set true ONLY when tool_calls is empty and the goal is completely fulfilled.",
        },
        "final_summary": {
            "type": "string",
            "description": "Final structured summary when is_final is true (empty string otherwise).",
        },
    },
    "required": ["thought", "tool_calls", "is_final", "final_summary"],
}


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
    """Protocol implemented by deterministic mock, scripted, Antigravity CLI, and HTTP LLM providers."""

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


class AntigravityCLIClient:
    """Executes reasoning turns via local `agy --print --output-format json --json-schema`."""

    def __init__(
        self,
        data_dir: Path,
        model: str = "gemini-3.8-flash-low",
        agy_binary: str = "agy",
        effort: str | None = None,
        max_calls: int = 20,
        turn_timeout_seconds: int = 90,
    ) -> None:
        self._data_dir = data_dir
        self._model = model
        self._agy_bin = shutil.which(agy_binary) or agy_binary
        self._effort = effort
        self._max_calls = min(max_calls, 20)
        self._turn_timeout = turn_timeout_seconds
        self.calls_made = 0

    def _ensure_schema_file(self) -> Path:
        self._data_dir.mkdir(parents=True, exist_ok=True)
        schema_path = self._data_dir / "agy_turn_schema.json"
        schema_path.write_text(json.dumps(AGY_TURN_JSON_SCHEMA), encoding="utf-8")
        return schema_path

    @staticmethod
    def build_prompt(
        messages: list[AgentMessage],
        step: int,
        max_steps: int,
        role: str,
        depth: int,
        tools_enabled: bool,
    ) -> str:
        leaf_tools = (
            '1. write_workspace_file: {"name": "write_workspace_file", "filename": "login.html", "content": "<!DOCTYPE html>..."}\n'
            '2. browser_test_login: {"name": "browser_test_login", "html_path": "login.html", "email": "admin@example.com", "password": "Secret123!"}\n'
            '3. run_shell: {"name": "run_shell", "command": "ls -la"}\n'
        )
        allowed_tools = (
            '1. spawn_agent: {"name": "spawn_agent", "role": "coder", "goal": "..."}\n'
            "   (Allowed roles: researcher, coder, tester, reviewer)\n"
            '2. wait_for: {"name": "wait_for", "agent_ids": ["<spawned_agent_uuid>"]}\n'
            + leaf_tools.replace("1. ", "3. ").replace("2. ", "4. ").replace("3. run_shell", "5. run_shell")
            if tools_enabled
            else leaf_tools
        )

        lines: list[str] = [
            "You are running inside the `agentd` multi-agent daemon as a pure reasoning engine.",
            "IMPORTANT: Do NOT invoke any internal CLI/IDE tools or shell commands yourself.",
            "Respond DIRECTLY with the requested JSON schema object.",
            f"Current Agent Role: {role} | Tree Depth: {depth} | Step: {step}/{max_steps}",
            "",
            "Available Daemon Tools (specify in `tool_calls` array if needed):",
            allowed_tools.strip(),
            "",
            "Execution Rules:",
            "- If you emit `tool_calls`, set `is_final: false` and `final_summary: \"\"`.",
            "- When all work is complete (and any requested files have been written via `write_workspace_file` "
            "or sub-agents awaited via `wait_for`), emit `tool_calls: []`, `is_final: true`, and put your "
            "clear summary in `final_summary`.",
            "",
            "=== CONVERSATION & TOOL HISTORY ===",
        ]

        for m in messages:
            if m.role == "system":
                lines.append(f"[SYSTEM]: {m.content.strip()}")
            elif m.role == "user":
                lines.append(f"[USER]: {m.content.strip()}")
            elif m.role == "assistant":
                tc_desc = ""
                if m.tool_calls:
                    tc_desc = " | tool_calls=" + json.dumps(
                        [{"id": t.id, "name": t.name, "arguments": t.arguments} for t in m.tool_calls],
                        ensure_ascii=False,
                    )
                lines.append(f"[ASSISTANT step={m.step}]: {m.content.strip()}{tc_desc}")
            elif m.role == "tool":
                snippet = m.content if len(m.content) <= 3000 else m.content[:3000] + "...(truncated)"
                lines.append(f"[TOOL RESULT id={m.tool_call_id}]: {snippet}")

        prompt = "\n".join(lines)
        return prompt[-24000:] if len(prompt) > 24000 else prompt

    @staticmethod
    def parse_agy_json_output(raw_stdout: str, model: str, latency_ms: float, step: int, max_steps: int) -> LLMResponse:
        data = json.loads(raw_stdout)
        if data.get("status") not in (None, "SUCCESS"):
            raise RuntimeError(f"agy CLI returned non-success status: {data.get('status')}")

        structured = data.get("structured_output")
        if not isinstance(structured, dict):
            raw_resp = str(data.get("response") or "").strip()
            structured = json.loads(raw_resp)

        thought = str(structured.get("thought") or "").strip()
        final_summary = str(structured.get("final_summary") or "").strip()
        raw_calls = structured.get("tool_calls") or []

        parsed_calls: list[ToolCallRequest] = []
        for item in raw_calls:
            if not isinstance(item, dict) or not item.get("name"):
                continue
            tname = str(item["name"])
            args: dict[str, Any] = {}
            if tname == "spawn_agent":
                args = {
                    "role": str(item.get("role") or ""),
                    "goal": str(item.get("goal") or ""),
                }
            elif tname == "wait_for":
                args = {"agent_ids": list(item.get("agent_ids") or [])}
            elif tname == "write_workspace_file":
                args = {
                    "filename": str(item.get("filename") or ""),
                    "content": str(item.get("content") or ""),
                }
            elif tname == "run_shell":
                args = {"command": str(item.get("command") or "")}
            elif tname == "browser_test_login":
                args = {
                    "html_path": str(item.get("html_path") or "login.html"),
                    "email": str(item.get("email") or "admin@example.com"),
                    "password": str(item.get("password") or "Secret123!"),
                }
            parsed_calls.append(
                ToolCallRequest(
                    id=f"call_{uuid.uuid4().hex[:8]}",
                    name=tname,
                    arguments=args,
                )
            )

        usage = data.get("usage") or {}
        # Use non-cached + output tokens when cache_read_tokens is reported so cached CLI prompt doesn't skew budget
        raw_in = int(usage.get("input_tokens", 0))
        cached_in = int(usage.get("cache_read_tokens", 0))
        effective_prompt_tokens = max(0, raw_in - cached_in) if cached_in else raw_in
        completion_tokens = int(usage.get("output_tokens", 0)) + int(usage.get("thinking_tokens", 0))
        total_tokens = effective_prompt_tokens + completion_tokens

        is_final_flag = bool(structured.get("is_final"))
        is_final = (not parsed_calls) and (is_final_flag or step == max_steps)

        if is_final:
            body = final_summary or thought or "Task completed."
            content = f"{FINAL_PREFIX} {body}"
            reason: Literal["stop", "final", "step", "tool_calls"] = "final"
        elif parsed_calls:
            content = thought or f"Invoking {len(parsed_calls)} tool(s)."
            reason = "tool_calls"
        else:
            content = thought or f"Step {step} reasoning completed."
            reason = "step"

        return LLMResponse(
            content=content,
            tool_calls=parsed_calls,
            prompt_tokens=effective_prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=total_tokens,
            finish_reason=reason,
            is_final=is_final,
            model=model,
            latency_ms=latency_ms,
        )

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
                f"Exceeded safety cap of {self._max_calls} agy calls in this run."
            )

        schema_path = self._ensure_schema_file()
        prompt = self.build_prompt(
            messages=messages,
            step=step,
            max_steps=max_steps,
            role=role,
            depth=depth,
            tools_enabled=tools_enabled,
        )

        cmd = [
            self._agy_bin,
            "--print",
            prompt,
            "--output-format",
            "json",
            "--mode",
            "plan",
            "--disable-slash-commands",
            "--print-timeout",
            f"{self._turn_timeout}s",
            "--json-schema",
            str(schema_path),
        ]
        if self._model:
            cmd.extend(["--model", self._model])
        if self._effort:
            cmd.extend(["--effort", self._effort])

        start = time.perf_counter()
        stdout_text, stderr_text, returncode = await self._invoke_agy_subprocess(cmd)
        if returncode != 0 and "invalid model selection" in (stderr_text + stdout_text).lower():
            # Fallback to agy's active user-configured model without --model / --effort overrides
            fallback_cmd = [
                self._agy_bin,
                "--print",
                prompt,
                "--output-format",
                "json",
                "--mode",
                "plan",
                "--disable-slash-commands",
                "--print-timeout",
                f"{self._turn_timeout}s",
                "--json-schema",
                str(schema_path),
            ]
            stdout_text, stderr_text, returncode = await self._invoke_agy_subprocess(fallback_cmd)

        self.calls_made += 1
        latency_ms = round((time.perf_counter() - start) * 1000, 2)

        if returncode != 0:
            raise RuntimeError(
                f"agy CLI exited with code {returncode}: {stderr_text or stdout_text[:300]}"
            )

        return self.parse_agy_json_output(
            raw_stdout=stdout_text,
            model=self._model or "agy-default",
            latency_ms=latency_ms,
            step=step,
            max_steps=max_steps,
        )

    async def _invoke_agy_subprocess(self, cmd: list[str]) -> tuple[str, str, int]:
        proc = await asyncio.create_subprocess_exec(
            *cmd,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            cwd=str(self._data_dir.parent),
        )
        try:
            stdout_bytes, stderr_bytes = await asyncio.wait_for(
                proc.communicate(),
                timeout=self._turn_timeout + 10,
            )
        except TimeoutError:
            proc.kill()
            await proc.communicate()
            raise
        return (
            stdout_bytes.decode("utf-8", errors="replace").strip(),
            stderr_bytes.decode("utf-8", errors="replace").strip(),
            int(proc.returncode or 0),
        )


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
    if settings.llm_provider == "antigravity":
        return AntigravityCLIClient(
            data_dir=settings.data_dir,
            model=settings.llm_model,
            agy_binary=settings.agy_binary,
            effort=settings.agy_effort,
            max_calls=settings.llm_max_calls_per_run,
            turn_timeout_seconds=settings.agy_turn_timeout_seconds,
        )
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
