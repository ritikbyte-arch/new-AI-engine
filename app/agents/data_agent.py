"""Data agent toolset: read-only lookups on any master module. Every value shown comes from HIS."""

import re
from collections.abc import Callable
from typing import Any

from pydantic_ai import RunContext

from app.agents.context import Turn
from app.forms.matching import match, normalise
from app.forms.module import Module, modules
from app.orchestration.state import RecordRef
from app.responses import schemas as s

NO_PERMISSION = "NO_PERMISSION: this user's role has no access to this. Say so politely."


def status_word(record: dict[str, Any]) -> str:
    return "Active" if int(record.get("isActive") or 0) == 1 else "Inactive"


def ref_of(module: Module, record: dict[str, Any]) -> RecordRef:
    return RecordRef(
        module=module.key, record_id=record[module.id_field], name=str(record[module.name_field])
    )


def record_card(module: Module, record: dict[str, Any]) -> s.RecordCard:
    rows = []
    for label, key in module.card:
        value = str(record.get(key) if record.get(key) is not None else "")
        if key == "fullAddress":  # HIS joins empty parts into ", , ,"
            value = ", ".join(part.strip() for part in value.split(",") if part.strip())
        if value:
            rows.append(s.Row(label=label, value=value))
    return s.RecordCard(title=str(record[module.name_field]), rows=rows, status=status_word(record))


def summary(module: Module, record: dict[str, Any]) -> str:
    card = record_card(module, record)
    body = "; ".join(
        [*(f"{r.label}: {r.value}" for r in card.rows), *(f"{e}: not recorded" for e in empty_fields(module, record))]
    )
    return (
        f"{module.noun.title()} '{card.title}' (ref {record[module.id_field]}), "
        f"Status: {card.status}; {body}"
    )


# "iska number badlo": the model sometimes sends the pointing word itself as the record's name
_POINTING = frozenset(
    [
        "iska", "iski", "iske", "isko", "uska", "uski", "uske", "usko", "is", "us", "ye", "yeh", "wahi", "this", "that", "it",
        "its", "same", "the", "इसका", "इसकी", "इसके", "इसको",
        "उसका", "उसकी", "उसके", "उसको", "इस", "उस", "वही",
    ]
)


def is_pointing(value: str, module: Module) -> bool:
    words = [w.strip(".,!") for w in value.lower().split()]
    return any(w in _POINTING for w in words) and all(w in _POINTING or w in (module.noun, "वेंडर") for w in words)


async def find(turn: Turn, module: Module, name_or_ref: str) -> list[dict[str, Any]]:
    records = await turn.his.records(module.key)
    wanted = turn.masker.unmask(name_or_ref).strip()
    wanted = "" if is_pointing(wanted, module) else wanted
    selected = turn.state.selected
    refs = [*turn.state.last_shown, *([selected] if selected else [])]
    known = {r.record_id for r in refs if r.module == module.key}
    if wanted.isdigit() and int(wanted) in known:
        return [r for r in records if r[module.id_field] == int(wanted)]
    if not wanted:
        if not selected or selected.module != module.key:
            return []
        return [r for r in records if r[module.id_field] == selected.record_id]
    found, near = match(wanted, records, lambda r: str(r[module.name_field]))
    return found or near


def offer(turn: Turn, module: Module, found: list[dict[str, Any]], action: str) -> str:
    turn.state.last_shown = [ref_of(module, r) for r in found[:8]]
    turn.show(
        s.PickList(
            title=f"Which {module.noun}?",
            options=[
                s.Option(
                    label=f"{r[module.name_field]} · {r.get(module.pick.field) or module.pick.empty}"
                    f" · {status_word(r)}",
                    action=action,
                    value=str(r[module.id_field]),
                )
                for r in found[:8]
            ],
        )
    )
    names = "; ".join(f"{r[module.name_field]} (ref {r[module.id_field]})" for r in found[:8])
    return turn.note(
        f"{len(found)} {module.noun}s match, a pick-list is shown. Ask which one, do not choose. {names}"
    )


_DEVANAGARI = re.compile("[\u0900-\u097f]")


def language(turn: Turn, message: str) -> str:
    """The language a code-written reply should use."""
    return "hi" if _DEVANAGARI.search(message) else "hinglish" if turn.state.hinglish else "en"


_NO_RECORD = {
    "en": "{what}: no record found.",
    "hinglish": "{what}: koi record nahi mila.",
    "hi": "{what}: कोई रिकॉर्ड नहीं मिला।",
}


def no_record(turn: Turn, what: str) -> str:
    return _NO_RECORD[language(turn, turn.message)].format(what=what)


_NOT_FILLED = {
    "en": "I could not fill the screen: {why}",
    "hinglish": "Screen par nahi bhar paya: {why}",
    "hi": "स्क्रीन पर नहीं भर पाया: {why}",
}


def not_filled(turn: Turn, problems: list[str]) -> str:
    """A draft tool put nothing on the screen. HIS's own reason is shown as written, because a small model
    once answered "the draft is on the screen" here. Returns the note the model gets."""
    if problems:
        turn.fixed_text = _NOT_FILLED[language(turn, turn.message)].format(why=" | ".join(problems))
    return turn.note("Nothing was put on the screen. Ask the user: " + " | ".join(problems))


_EMPTY_FIELD = {
    "en": "{name}: no {labels} is recorded in HIS.",
    "hinglish": "{name} ka {labels} darj nahi hai.",
    "hi": "{name} का {labels} दर्ज नहीं है।",
}


def empty_fields(module: Module, record: dict[str, Any]) -> list[str]:
    """Details the card leaves out because the record has none."""
    shown = {row.label for row in record_card(module, record).rows}
    return [label for label, _ in module.card if label not in shown]


async def search(turn: Turn, module: Module, name: str) -> str:
    if not turn.can(f"{module.key}.read"):
        turn.scope = "no_permission"
        return NO_PERMISSION
    found = await find(turn, module, name)
    if not found:
        create = f"They cannot create {module.noun}s; do not offer it."
        if turn.can(f"{module.key}.create") and name.strip():
            create = f"Ask if they want to add it as a new {module.noun}."
            option = s.Option(
                label=f"Add this {module.noun}", action=f"new_{module.key}", value=name[:256]
            )
            turn.show(s.Buttons(options=[option]))
        turn.nothing = no_record(turn, turn.masker.unmask(name).strip() or module.noun.title())
        return turn.note(
            f"NOT_FOUND: no {module.noun} matches '{turn.masker.unmask(name)}' in this branch. {create}"
        )
    if len(found) > 1:
        return offer(turn, module, found, f"show_{module.key}")
    record = found[0]
    ref = ref_of(module, record)
    turn.state.selected, turn.state.last_shown = ref, [ref]
    turn.show(record_card(module, record))
    # asked for a detail the record does not have: a small model fills the gap with any number it saw
    said = f" {normalise(turn.message)} "
    asked = [label for label in empty_fields(module, record) if f" {normalise(label)} " in said]
    if asked:
        turn.fixed_text = _EMPTY_FIELD[language(turn, turn.message)].format(
            name=record[module.name_field], labels=", ".join(asked)
        )
    return turn.note("Found, details card is shown. " + summary(module, record))


async def list_records(turn: Turn, module: Module, status: str) -> str:
    if not turn.can(f"{module.key}.read"):
        turn.scope = "no_permission"
        return NO_PERMISSION
    records = await turn.his.records(module.key)
    if status in ("active", "inactive"):
        records = [r for r in records if status_word(r).lower() == status]
    if not records:
        turn.nothing = no_record(turn, f"{module.noun.title()}s")
        return turn.note(f"No {status} {module.noun}s in this branch.")
    shown = records[:20]
    turn.show(
        s.Table(
            title=f"{module.noun.title()}s",
            columns=[*(label for label, _ in module.columns), "Status"],
            rows=[
                [*(str(r.get(key) or "") for _, key in module.columns), status_word(r)] for r in shown
            ],
            total=len(records),
        )
    )
    turn.state.last_shown = [ref_of(module, r) for r in shown[:8]]
    names = "; ".join(f"{r[module.name_field]} (ref {r[module.id_field]})" for r in shown[:8])
    return turn.note(
        f"{len(records)} {status} {module.noun}s, a table is shown (first {len(shown)}). "
        f"First ones: {names}"
    )


def _tools(module: Module) -> list[Callable[..., Any]]:
    async def search_tool(ctx: RunContext[Turn], name: str) -> str:
        return await search(ctx.deps, module, name)

    async def list_tool(ctx: RunContext[Turn], status: str = "all") -> str:
        return await list_records(ctx.deps, module, status)

    search_tool.__name__ = f"search_{module.key}"
    search_tool.__doc__ = f"""Find {module.noun}s by name (or a ref from an earlier result) and show the details.

    Only for looking. To change a detail, call change_{module.key} even if several may match: it shows the list.

    Args:
        name: {module.noun} name as the user said it, or a ref number, or empty for "this {module.noun}".
    """
    list_tool.__name__ = f"list_{module.key}s"
    list_tool.__doc__ = f"""List or count {module.noun}s.

    Args:
        status: "all", "active" or "inactive".
    """
    return [search_tool, list_tool]


def tools() -> list[Callable[..., Any]]:
    # a master HIS cannot list completely is never searched: "not found" would be a guess
    return [tool for module in modules().values() if not module.create_only for tool in _tools(module)]
