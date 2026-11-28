"""Centralized configuration and role registry loader for agentd."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


PROJECT_ROOT = Path(__file__).resolve().parent.parent


class RoleSpec(BaseModel):
    """Fixed role specification loaded from roles.yaml."""

    name: str
    description: str
    system_prompt: str
    max_steps: int = Field(default=8, ge=1, le=50)
    timeout_seconds: float = Field(default=60.0, gt=0.0, le=600.0)


class RolesRegistry(BaseModel):
    """Validated registry of allowed agent roles."""

    roles: dict[str, RoleSpec]

    def get(self, role_name: str) -> RoleSpec:
        if role_name not in self.roles:
            allowed = ", ".join(sorted(self.roles.keys()))
            raise ValueError(f"Unknown role '{role_name}'. Allowed roles: {allowed}")
        return self.roles[role_name]


class Settings(BaseSettings):
    """Daemon & CLI settings loaded from environment variables (never hardcoded secrets)."""

    model_config = SettingsConfigDict(
        env_prefix="AGENTD_",
        env_file=str(PROJECT_ROOT / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    host: str = "127.0.0.1"
    port: int = 8765
    data_dir: Path = Field(default=PROJECT_ROOT / ".data")
    db_url: str | None = None
    roles_file: Path = Field(default=PROJECT_ROOT / "roles.yaml")

    # Hard daemon limits (Part 2 & Part 0.4)
    max_depth: int = Field(default=2, ge=0, le=5)
    max_children: int = Field(default=4, ge=1, le=20)
    max_total_agents: int = Field(default=10, ge=1, le=50)
    default_task_token_budget: int = Field(default=8000, ge=100, le=2000000)
    default_agent_max_steps: int = Field(default=10, ge=1, le=20)
    default_agent_timeout_seconds: float = Field(default=180.0, gt=0.0, le=600.0)
    worker_poll_interval_seconds: float = Field(default=0.25, gt=0.01, le=10.0)

    # LLM configuration (secrets strictly from env via SecretStr)
    llm_provider: Literal["mock", "openai", "antigravity"] = "mock"
    llm_model: str = "gemini-3.8-flash-low"
    agy_binary: str = "agy"
    agy_effort: Literal["low", "medium", "high"] | None = None
    agy_turn_timeout_seconds: int = Field(default=90, ge=5, le=300)
    llm_base_url: str = "https://api.openai.com/v1"
    llm_api_key: SecretStr | None = None
    llm_max_calls_per_run: int = Field(default=20, ge=1, le=20)

    # G4: Sandbox, Approval & Browser QA settings
    approval_timeout_seconds: float = Field(default=1800.0, gt=0.1, le=86400.0)
    docker_image: str = "alpine:3.20"
    sandbox_timeout_seconds: float = Field(default=30.0, gt=0.5, le=300.0)
    coccoc_path: str | None = None
    browser_headless: bool = False
    browser_slow_mo_ms: int = Field(default=450, ge=0, le=5000)
    browser_hold_open_seconds: float = Field(default=6.0, ge=0.0, le=30.0)
    max_task_resumes: int = Field(default=3, ge=1, le=20)

    @property
    def resolved_db_url(self) -> str:
        if self.db_url:
            return self.db_url
        self.data_dir.mkdir(parents=True, exist_ok=True)
        db_path = (self.data_dir / "agentd.db").resolve().as_posix()
        return f"sqlite+aiosqlite:///{db_path}"

    @property
    def pid_file(self) -> Path:
        self.data_dir.mkdir(parents=True, exist_ok=True)
        return self.data_dir / "daemon.pid"

    @property
    def daemon_log_file(self) -> Path:
        self.data_dir.mkdir(parents=True, exist_ok=True)
        return self.data_dir / "daemon.log"

    @property
    def base_api_url(self) -> str:
        return f"http://{self.host}:{self.port}"


def load_roles_registry(path: Path | None = None) -> RolesRegistry:
    target = path or (PROJECT_ROOT / "roles.yaml")
    raw = yaml.safe_load(target.read_text(encoding="utf-8"))
    return RolesRegistry.model_validate(raw)


def get_settings() -> Settings:
    return Settings()
