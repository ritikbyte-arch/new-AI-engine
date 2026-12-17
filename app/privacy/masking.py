"""Replaces direct identifiers with tokens before text leaves for a cloud model."""

import re
from collections.abc import Callable

_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("EMAIL", re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")),
    ("ABHA", re.compile(r"(?<![\w])\d{2}-?\d{4}-?\d{4}-?\d{4}(?![\w])")),
    ("AADHAAR", re.compile(r"(?<![\w])\d{4}[ -]?\d{4}[ -]?\d{4}(?![\w])")),
    ("PHONE", re.compile(r"(?<![\w])(?:\+?91[ -]?|0)?[6-9]\d{4}[ -]?\d{5}(?![\w])")),
    ("UHID", re.compile(r"(?i)(?<=uhid[ :#-])\s*[A-Z0-9/-]*\d[A-Z0-9/-]*")),
]
_TOKEN = re.compile(r"\[(?:EMAIL|ABHA|AADHAAR|PHONE|UHID)_\d+\]")


class Masker:
    """One per conversation: the same value always gets the same token."""

    def __init__(self, table: dict[str, str] | None = None, enabled: bool = True) -> None:
        self.table = table if table is not None else {}
        self.enabled = enabled

    def _token(self, kind: str, value: str) -> str:
        for token, known in self.table.items():
            if known == value:
                return token
        token = f"[{kind}_{sum(t.startswith(f'[{kind}_') for t in self.table) + 1}]"
        self.table[token] = value
        return token

    def _replacer(self, kind: str) -> Callable[[re.Match[str]], str]:
        return lambda m: self._token(kind, m.group(0).strip())

    def mask(self, text: str) -> str:
        if not self.enabled:
            return text
        for kind, pattern in _PATTERNS:
            text = pattern.sub(self._replacer(kind), text)
        return text

    def unmask(self, text: str) -> str:
        return _TOKEN.sub(lambda m: self.table.get(m.group(0), m.group(0)), text)


def redact(text: str) -> str:
    """One-way masking for logs and audit rows."""
    for kind, pattern in _PATTERNS:
        text = pattern.sub(f"[{kind}]", text)
    return text
