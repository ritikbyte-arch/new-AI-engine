"""Questions from an outside synthetic HIS dataset, used as routing practice and never as teaching text.

The set (generic hospital-administration answers: "the exact screens depend on the HIS version") has no tool calls and
no knowledge of this software, so its answers would teach the model to explain from memory. Its questions are still
how staff ask. A question that our reviewed help cannot answer becomes a `search_help` call and the plain reply that
there is no reviewed help; one our help answers is left to our own help seeds. `test.jsonl` becomes a held-out check.

uv run python -m training.build_flows --external C:/path/to/India_HIS_AI_Dataset ...
"""

import hashlib
import json
import re
from pathlib import Path
from typing import Any

from app.knowledge.search import search
from app.orchestration.orchestrator import HINGLISH
from training.flows import _case

MAX_QUESTION = 140
# standards-profile and demo-catalogue questions are about other products' data, not how staff use this software
_OTHER_PRODUCT = re.compile(r"NRCeS|NHCX|FHIR|ABDM v\d|Composition\.|mustSupport|StructureDefinition|Bahmni|OpenMRS demo", re.IGNORECASE)
_TAG = re.compile(r"\s*\(Workflow:[^)]*\)\s*$")  # the set labels some questions with the template they came from
_NO_HELP = {
    "en": "There is no reviewed help for this yet. Please ask your HIS administrator.",
    "hinglish": "Iske liye abhi koi reviewed help nahi hai. Apne HIS administrator se poochhiye.",
}


def _questions(path: Path) -> list[str]:
    if not path.exists():
        return []
    seen: dict[str, None] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        user = next((m["content"] for m in json.loads(line)["messages"] if m["role"] == "user"), "").strip()
        user = _TAG.sub("", user)
        if 8 <= len(user) <= MAX_QUESTION and not _OTHER_PRODUCT.search(user):
            seen[user] = None
    return list(seen)


def _order(question: str) -> str:
    return hashlib.sha256(question.encode()).hexdigest()


def cases(folder: Path, limit: int = 300) -> list[dict[str, Any]]:
    """Training cases: the same sample every time, half English and half Hinglish where there is enough of each."""
    held = {q.lower() for q in _questions(folder / "test.jsonl")}
    pool = [q for q in sorted(_questions(folder / "train_core.jsonl"), key=_order)
            if q.lower() not in held and not search(q)]
    by_lang: dict[str, list[str]] = {"en": [], "hinglish": []}
    for question in pool:
        by_lang["hinglish" if HINGLISH.search(question) else "en"].append(question)
    chosen = [*by_lang["en"][: limit // 2], *by_lang["hinglish"][: limit - limit // 2]]
    chosen = (chosen + [q for q in pool if q not in chosen])[:limit]
    out = []
    for i, question in enumerate(chosen):
        lang = "hinglish" if HINGLISH.search(question) else "en"
        out.append(_case(f"ext-{i}", [question], [[("search_help", {"query": question})]], _NO_HELP[lang], lang,
                         tool="search_help", scope="supported", world=True))
    return out


def held_out(folder: Path, limit: int = 200) -> list[dict[str, Any]]:
    """Questions the model never trained on, for `python -m evals.run --cases`: each must route to help or decline."""
    trained = {q.lower() for q in _questions(folder / "train_core.jsonl")}
    fresh = [q for q in sorted(_questions(folder / "test.jsonl"), key=_order) if q.lower() not in trained][:limit]
    return [{"id": f"ext-test-{i}", "turns": [q], "tool_any": ["search_help", "decline", "mark_not_integrated"],
             "no_save_claim": True} for i, q in enumerate(fresh)]
