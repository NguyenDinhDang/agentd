"""Secret and API-key redaction filter applied to all TUI-displayed strings and payloads."""

from __future__ import annotations

import re
from typing import Any

REDACTED = "***REDACTED***"

_SECRET_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    # OpenAI / Anthropic / Stripe style keys
    (re.compile(r"\bsk-[A-Za-z0-9_\-]{12,}\b"), REDACTED),
    # Google API keys
    (re.compile(r"\bAIza[0-9A-Za-z_\-]{20,}\b"), REDACTED),
    # GitHub Personal / OAuth / Fine-grained tokens
    (re.compile(r"\b(?:ghp|gho|ghu|ghs|ghr|github_pat)_[A-Za-z0-9_]{16,}\b"), REDACTED),
    # JWT tokens
    (re.compile(r"\beyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\b"), REDACTED),
    # Authorization: Bearer <token>
    (re.compile(r"(?i)(bearer\s+)[A-Za-z0-9\-._~+/]{10,}=*"), rf"\1{REDACTED}"),
    # Explicit secret key=value assignments in strings
    (
        re.compile(
            r"(?i)\b(api[_-]?key|access[_-]?token|auth[_-]?token|refresh[_-]?token|"
            r"bearer[_-]?token|client[_-]?secret|secret|password|passwd|authorization)"
            r'(\s*[:=]\s*["\']?)([^"\'\s,}\]]+)'
        ),
        rf"\1\2{REDACTED}",
    ),
    # Generic token=<non-numeric-secret> (leaves numeric counters untouched)
    (
        re.compile(r'(?i)\b(token)(\s*[:=]\s*["\']?)(?![0-9]+\b)([A-Za-z0-9_\-\.]{8,})'),
        rf"\1\2{REDACTED}",
    ),
]

_SENSITIVE_DICT_KEYS = {
    "api_key",
    "apikey",
    "access_token",
    "auth_token",
    "refresh_token",
    "bearer_token",
    "client_secret",
    "secret",
    "password",
    "passwd",
    "authorization",
}


def redact_secrets(text: str) -> str:
    """Replaces any API key, bearer token, JWT, or secret assignment with `***REDACTED***`."""
    if not text:
        return text
    cleaned = text
    for pattern, replacement in _SECRET_PATTERNS:
        cleaned = pattern.sub(replacement, cleaned)
    return cleaned


def redact_payload(value: Any) -> Any:
    """Recursively scrubs secrets from event payloads before storing or displaying in TUI."""
    if isinstance(value, str):
        return redact_secrets(value)
    if isinstance(value, dict):
        scrubbed: dict[str, Any] = {}
        for k, v in value.items():
            key_lower = str(k).lower()
            if key_lower in _SENSITIVE_DICT_KEYS:
                scrubbed[k] = REDACTED
            elif key_lower == "token" and isinstance(v, str) and not v.isdigit():
                scrubbed[k] = REDACTED
            else:
                scrubbed[k] = redact_payload(v)
        return scrubbed
    if isinstance(value, list):
        return [redact_payload(item) for item in value]
    return value
