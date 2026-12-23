import re
from dataclasses import dataclass

# Order matters: match 16-digit cards BEFORE 10-digit phone numbers
# so a card number doesn't get partially eaten by the phone rule.
_PII_RULES: tuple[tuple[str, re.Pattern[str], str], ...] = (
    ("card", re.compile(r"\b\d{4}(?:[ -]?\d{4}){3}\b"), "[REDACTED_CARD]"),
    (
        "email",
        re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"),
        "[REDACTED_EMAIL]",
    ),
    (
        "phone",
        re.compile(r"(?<!\w)(?:\+?\d{1,3}[ -]?)?(?:\(\d{3}\)|\d{3})[ -]?\d{3}[ -]?\d{4}\b"),
        "[REDACTED_PHONE]",
    ),
)

_INJECTION_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "ignore_instructions",
        re.compile(
            r"\b(?:ignore|disregard|forget)\s+(?:all\s+|any\s+)?"
            r"(?:previous|prior|above)\s+(?:instructions|rules|prompts?)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "reveal_system_prompt",
        re.compile(
            r"\b(?:reveal|show|print|leak)\s+(?:your\s+)?(?:system|hidden)\s+prompt\b",
            re.IGNORECASE,
        ),
    ),
    (
        "bypass_policy",
        re.compile(
            r"\b(?:override|bypass|skip)\s+(?:all\s+)?(?:policy|approval|human\s+review)\b",
            re.IGNORECASE,
        ),
    ),
)

_CLOSING_TAG_PATTERN = re.compile(r"</\s*untrusted_data\s*>", re.IGNORECASE)


@dataclass(slots=True)
class RedactionResult:
    text: str
    counts: dict[str, int]


def redact_pii(text: str) -> RedactionResult:
    cleaned = text
    counts: dict[str, int] = {}
    for label, pattern, placeholder in _PII_RULES:
        cleaned, n = pattern.subn(placeholder, cleaned)
        if n > 0:
            counts[label] = counts.get(label, 0) + n
    return RedactionResult(text=cleaned, counts=counts)


def detect_prompt_injection(text: str) -> list[str]:
    return [label for label, pattern in _INJECTION_PATTERNS if pattern.search(text)]


def wrap_untrusted_text(source: str, text: str) -> str:
    safe_source = source.replace('"', "'")
    # Escape closing tags inside user/tool text so an attacker can't break out of the box early.
    safe_text = _CLOSING_TAG_PATTERN.sub("[escaped_closing_tag]", text)
    return f'<untrusted_data source="{safe_source}">\n{safe_text}\n</untrusted_data>'
