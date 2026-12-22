"""Knowledge agent toolset: reviewed help text and the declared limits of the software."""

import json

from pydantic_ai import RunContext

from app.agents.context import Turn
from app.core.settings import ROOT
from app.knowledge.search import Section, search

# things staff ask for that the software's help may not cover: with none of these words in the pages found, the
# nearest article is about something else and must not be presented as the answer
_ONLY_IF_WRITTEN = ("print", "pdf", "download", "export", "excel", "whatsapp", "sms", "email")


def has_answer(query: str, found: list[Section]) -> bool:
    asked = [w for w in _ONLY_IF_WRITTEN if w in query.lower()]
    text = " ".join(f"{s.title} {s.body}" for s in found).lower()
    return all(w in text for w in asked)


async def search_help(ctx: RunContext[Turn], query: str) -> str:
    """How-to and error help for this software ("kaise karte hain", "ye error kyun").

    Args:
        query: the question in English keywords.
    """
    found = search(query)
    if not found or not has_answer(query, found):
        return "NO_ARTICLE: there is no reviewed help for this. Do not invent steps; say so."
    ctx.deps.sources = [s.title for s in found]
    return ctx.deps.note("\n\n".join(f"[{s.source} · {s.title}]\n{s.body}" for s in found))


def software_limits() -> str:
    registry = json.loads((ROOT / "registry" / "capabilities.json").read_text(encoding="utf-8"))
    can = "; ".join(c["description"] for c in registry["capabilities"] if c["enabled"])
    later = "; ".join(f"{n['feature']} -> {n['steps']}" for n in registry["notIntegrated"])
    return f"The assistant can: {can}.\nIn the software but NOT connected to the assistant yet: {later}"
