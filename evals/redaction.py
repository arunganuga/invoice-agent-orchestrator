from __future__ import annotations

import re
from typing import Any

# Ordered from most specific to most general to avoid partial/overlapping matches.
_REDACTION_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "[REDACTED_EMAIL]",
        re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"),
    ),
    (
        "[REDACTED_IBAN]",
        re.compile(r"\b[A-Z]{2}\d{2}[A-Z0-9]{11,30}\b"),
    ),
    (
        "[REDACTED_SSN]",
        re.compile(r"\b\d{3}-\d{2}-\d{4}\b"),
    ),
    (
        "[REDACTED_PHONE]",
        re.compile(r"(?<!\w)(?:\+?1[-.\s]?)?\(?\d{3}\)?[-.\s]\d{3}[-.\s]\d{4}\b"),
    ),
    (
        "[REDACTED_BANK_ACCOUNT]",
        re.compile(
            r"(?i)\b(account(?:\s*(?:no|num|number|#))?|routing(?:\s*(?:no|num|number|#))?|aba|swift)\s*[:#-]?\s*[A-Z0-9-]{6,20}\b"
        ),
    ),
    (
        "[REDACTED_CARD]",
        re.compile(r"\b(?:\d{4}[-\s]?){3}\d{4}\b"),
    ),
)


def redact_pii(text: str) -> str:
    """Strips common PII/financial identifiers while preserving POs, vendor IDs, and dollar amounts."""
    redacted = text
    for placeholder, pattern in _REDACTION_PATTERNS:
        redacted = pattern.sub(placeholder, redacted)
    return redacted


def redact_value(value: Any) -> Any:
    """Recursively redacts PII inside strings, lists, and dicts."""
    if isinstance(value, str):
        return redact_pii(value)
    if isinstance(value, list):
        return [redact_value(item) for item in value]
    if isinstance(value, dict):
        return {k: redact_value(v) for k, v in value.items()}
    return value
