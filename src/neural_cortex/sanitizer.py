"""UTF-8 safety and strict secret/credential redaction before memory storage."""

from __future__ import annotations

import os
import re
import sys

MAX_MEMORY_CHARS = 6000

_SECRET_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    # PEM private keys
    (
        re.compile(r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----[\s\S]*?-----END [A-Z0-9 ]*PRIVATE KEY-----"),
        "[REDACTED_PRIVATE_KEY]",
    ),
    # Bearer tokens
    (re.compile(r"(?i)(Bearer\s+)[A-Za-z0-9._\-+/=]{12,}"), r"\1[REDACTED]"),
    # Well-known API key & token prefixes (Anthropic, OpenAI, Google, GitHub, HF, Replicate, Slack, AWS, Stripe, etc.)
    (
        re.compile(
            r"\b(?:sk-ant-[A-Za-z0-9_\-]{16,}|sk-[A-Za-z0-9_\-]{16,}"
            r"|AIza[0-9A-Za-z_\-]{30,}|gh[pousr]_[A-Za-z0-9]{20,}"
            r"|github_pat_[A-Za-z0-9_]{20,}|hf_[A-Za-z0-9]{20,}|r8_[A-Za-z0-9]{20,}"
            r"|m0-[A-Za-z0-9_\-]{16,}|sonatype_pat_[A-Za-z0-9_\-]{16,}"
            r"|AKIA[0-9A-Z]{16}|xox[baprs]-[A-Za-z0-9\-]{10,}"
            r"|[rs]k_(?:live|test)_[A-Za-z0-9]{16,})\b"
        ),
        "[REDACTED_KEY]",
    ),
    # Basic auth in URLs: https://user:pass@host
    (re.compile(r"(https?://[^/\s:@]+:)([^@\s/]+)(@)"), r"\1[REDACTED]\3"),
    # Key-value secret assignments in JSON, .env, CLI flags, headers
    (
        re.compile(
            r'(?i)(["\']?(?:api[_-]?key|secret[_-]?key|client[_-]?secret|access[_-]?token'
            r'|refresh[_-]?token|auth[_-]?token|private[_-]?key|password|passwd|app[_-]?password'
            r'|anthropic_api_key|openai_api_key|aws_secret_access_key'
            r'|mem0_api_key|elevenlabs_api_key|replicate_api_token|composio_api_key)["\']?'
            r'\s*[:=]\s*["\']?)([^\s"\',;}\]\n]{6,})'
        ),
        r"\1[REDACTED]",
    ),
]


def ensure_utf8_io() -> None:
    """Guarantee UTF-8 stdio on Windows regardless of console codepage."""
    import warnings

    warnings.filterwarnings("ignore", category=UserWarning)
    os.environ.setdefault("PYTHONUTF8", "1")
    os.environ.setdefault("PYTHONIOENCODING", "utf-8")
    os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    for stream_name in ("stdin", "stdout", "stderr"):
        stream = getattr(sys, stream_name, None)
        if stream is not None and hasattr(stream, "reconfigure"):
            try:
                stream.reconfigure(encoding="utf-8", errors="replace")
            except Exception:
                pass


def redact_secrets(text: str) -> str:
    """Strip API keys, tokens, private keys, and passwords before persisting."""
    if not text:
        return ""
    cleaned = text.replace("\x00", "")
    for pattern, replacement in _SECRET_PATTERNS:
        cleaned = pattern.sub(replacement, cleaned)
    cleaned = re.sub(r"\n{4,}", "\n\n\n", cleaned).strip()
    if len(cleaned) > MAX_MEMORY_CHARS:
        cleaned = cleaned[:MAX_MEMORY_CHARS] + " …[truncated]"
    return cleaned
