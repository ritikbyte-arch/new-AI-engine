"""Asks Claude to rewrite a seed in the many ways staff really type. The key comes from the AI Admin store."""

import asyncio
import json
import re
from typing import Any

import anthropic

from app.providers.store import Chosen

STYLES = ("clear English", "plain Hindi in Devanagari", "Hinglish (Hindi in Roman letters) with typing mistakes",
          "very short, lowercase, hurried Hinglish", "polite English with a typo or two",
          "Hinglish mixed with English words, no punctuation")
SYSTEM = (
    "You write realistic messages that hospital staff (receptionists, pharmacists, store keepers, nurses, doctors) "
    "type to a chat assistant inside their hospital software. Rewrite the given conversation in the requested style. "
    "Rules: keep the same intent and the same number of messages; keep every name, number, code, date and "
    "quantity EXACTLY as given (do not translate or alter them); do not add facts; do not answer for the assistant. "
    'Reply with JSON only: {"turns": ["message 1", "message 2"]}.'
)
_KEEP = re.compile(r"[A-Za-z]*\d[\w\-/.]*|\b[A-Z][a-z]+(?:\s[A-Z][A-Za-z]+)*\b")


def must_keep(turns: list[str]) -> set[str]:
    """Numbers, codes and capitalised names that must survive a rewrite (a sentence's first word is skipped)."""
    kept: set[str] = set()
    for turn in turns:
        for match in _KEEP.finditer(turn):
            word = match.group(0)
            if match.start() == 0 and not any(ch.isdigit() for ch in word):
                continue
            kept.add(word.lower())
    return kept


def acceptable(original: list[str], variant: Any) -> list[str] | None:
    if not isinstance(variant, list) or len(variant) != len(original) or not all(isinstance(t, str) and t.strip() for t in variant):
        return None
    joined = " ".join(variant).lower()
    return variant if all(word in joined for word in must_keep(original)) else None


class Writer:
    def __init__(self, chosen: Chosen, model: str = "claude-haiku-5-5", concurrency: int = 4) -> None:
        self.client = anthropic.AsyncAnthropic(api_key=chosen.key, max_retries=4)
        self.model, self.gate = model, asyncio.Semaphore(concurrency)
        self.input_tokens = self.output_tokens = 0

    async def rewrite(self, turns: list[str], style: str) -> list[str] | None:
        async with self.gate:
            reply = await self.client.messages.create(
                model=self.model, max_tokens=600, system=SYSTEM, thinking={"type": "disabled"},
                messages=[{"role": "user", "content": f"Style: {style}\nConversation: {json.dumps(turns, ensure_ascii=False)}"}],
            )
        self.input_tokens += reply.usage.input_tokens
        self.output_tokens += reply.usage.output_tokens
        text = next((b.text for b in reply.content if b.type == "text"), "")
        found = re.search(r"\{.*\}", text, re.DOTALL)
        try:
            return acceptable(turns, json.loads(found.group(0))["turns"]) if found else None
        except (ValueError, KeyError, TypeError):
            return None
