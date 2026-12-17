"""Action agent toolset: fills a master draft and asks HIS to prepare a change. It cannot save."""

import inspect
from collections.abc import Callable
from typing import Any, Literal

from pydantic import BaseModel, create_model
from pydantic_ai import RunContext

from app.agents.context import Turn
from app.agents.data_agent import NO_PERMISSION, find, offer, ref_of
from app.forms import form
from app.forms.matching import normalise
from app.forms.module import LOCATION_KEYS, Module, modules
from app.responses import schemas as s
from app.tools.his_client import HisDenied, HisRejected

_RULES = """Only what the user actually said. Keep tokens like [PHONE_1] unchanged.

Write country, state, district and city in English letters, even if the user wrote them in Hindi.
"""


def _model(name: str, args: list[str]) -> type[BaseModel]:
    # a fixed list in the schema, or the model guesses codes for it ("N", "false")
    types = {a: (Literal["Active", "Inactive"] if a == "isActive" else str) for a in args}
    model: type[BaseModel] = create_model(name, **{a: (t | None, None) for a, t in types.items()})  # type: ignore[call-overload]
    model.__doc__ = _RULES
    return model


FIELDS = {key: _model(f"{key.title()}Fields", m.args()) for key, m in modules().items()}
# set_fields corrects whichever form is open, so it takes the union of every module's arguments
ANY_FIELDS = _model("FormFields", list(dict.fromkeys(a for m in modules().values() for a in m.args())))


def draft_from_record(module: Module, record: dict[str, Any]) -> form.Draft:
    draft = form.Draft(
        module=module.key,
        mode="update",
        record_id=record[module.id_field],
        record_version=str(record.get("version", "")),
    )
    skip = (*LOCATION_KEYS, "mappingBranch", "isActive")
    for field in module.fields:
        if field.key not in skip and record.get(field.key) not in (None, ""):
            draft.put(field.key, str(record[field.key]))
    active = int(record.get("isActive") or 0)
    draft.put("isActive", str(active), "Active" if active else "Inactive")
    if module.has("mappingBranch") and record.get("mappingBranch"):
        draft.put("mappingBranch", str(record["mappingBranch"]))
    for key in LOCATION_KEYS:
        if module.has(key) and record.get(key):
            draft.put(key, str(record[key]), str(record.get(key.replace("Id", "Name")) or record[key]))
    return draft


async def fill(turn: Turn, fields: BaseModel) -> str:
    draft = turn.state.draft
    assert draft is not None
    data = {
        k: turn.masker.unmask(v) for k, v in fields.model_dump(exclude_none=True).items() if str(v).strip()
    }
    changed, problems = form.set_simple_fields(draft, data)
    if "branches" in data and draft.spec.has("mappingBranch"):
        found = await form.set_branches(draft, data["branches"], turn.his, turn.identity.branch_id)
        problems += found
        changed += [] if found else ["mappingBranch"]
    where = ("country", "state", "district", "city")
    location = await form.resolve_location(
        draft, turn.his, *(data.get(k, "") if draft.spec.has("cityId") else "" for k in where)
    )
    changed += location.changed
    if location.problem:
        problems.append(location.problem)
    turn.state.choices = location.choices
    if location.choices:
        options = [
            s.Option(label=c.title, action="pick_place", value=str(i)) for i, c in enumerate(location.choices)
        ]
        turn.show(s.PickList(title="Which place?", options=options))
        problems.append("Several places match; a pick-list is shown, ask the user to choose.")
    turn.push_draft(draft, changed)
    filled = "; ".join(f"{a}: {b}" for a, b in draft.filled())
    missing = ", ".join(draft.missing())
    result = f"Draft ({draft.mode}) now: {filled}. Missing required: {missing or 'none'}."
    if problems:
        result += f" Problems: {' '.join(problems)}"
    elif not missing:
        result += " All required fields are filled: call request_save if the user wants to save."
    return turn.note(result)


async def start_new(turn: Turn, module: Module) -> form.Draft:
    turn.state.park()
    draft = form.Draft(module=module.key)
    draft.put("isActive", "1", "Active")
    if module.has("mappingBranch"):
        await form.set_branches(draft, "current", turn.his, turn.identity.branch_id)
    turn.state.draft, turn.state.selected = draft, None
    return draft


async def start_edit(turn: Turn, module: Module, record: dict[str, Any]) -> form.Draft:
    draft = turn.state.draft
    record_id = record[module.id_field]
    if not (draft and draft.module == module.key and draft.record_id == record_id):
        turn.state.park()
        draft = draft_from_record(module, record)
        if module.has("mappingBranch"):
            await form.label_branches(draft, turn.his)
        turn.state.draft = draft
    turn.state.selected = ref_of(module, record)
    return draft


async def new_record(turn: Turn, module: Module, fields: BaseModel) -> str:
    if not turn.can(f"{module.key}.create"):
        turn.scope = "no_permission"
        return NO_PERMISSION
    # the model sometimes says "new" again for the next detail: that must not drop what is filled
    draft = turn.state.draft
    name = str(getattr(fields, module.name_field, None) or "")
    same = draft and draft.module == module.key and draft.mode == "create"
    if not (same and draft and normalise(name) in ("", normalise(draft.values.get(module.name_field, "")))):
        await start_new(turn, module)
    return await fill(turn, fields)


async def change_record(turn: Turn, module: Module, record: str, fields: BaseModel) -> str:
    if not turn.can(f"{module.key}.update"):
        turn.scope = "no_permission"
        return NO_PERMISSION
    found = await find(turn, module, record)
    if not found:
        return turn.note(
            f"NOT_FOUND: no {module.noun} matches '{turn.masker.unmask(record)}'. Ask for the correct name."
        )
    if len(found) > 1:
        offered = offer(turn, module, found, f"edit_{module.key}")
        return offered + f" Ask which one; then call change_{module.key} again."
    await start_edit(turn, module, found[0])
    return await fill(turn, fields)


async def set_fields(ctx: RunContext[Turn], fields: BaseModel) -> str:
    """Add or correct values in the form being filled now ("nahi, 45 kar do").

    Args:
        fields: only the values to set.
    """
    turn = ctx.deps
    if turn.state.draft is None:
        return "NO_DRAFT: nothing is being filled. Start a new record or change an existing one."
    return await fill(turn, fields)


async def resume_draft(ctx: RunContext[Turn], name: str = "") -> str:
    """Go back to an unfinished form ("naya wala complete karo").

    Args:
        name: the record name in that draft, or empty for the latest one.
    """
    turn = ctx.deps
    drafts = [d for d in [*turn.state.parked, turn.state.draft] if d]
    wanted = turn.masker.unmask(name).lower()
    chosen = next(
        (d for d in reversed(drafts) if wanted in d.labels.get(d.spec.name_field, "").lower()),
        drafts[-1] if drafts else None,
    )
    if chosen is None:
        return "There is no unfinished form."
    turn.state.parked = [d for d in turn.state.parked if d.draft_id != chosen.draft_id]
    if turn.state.draft and turn.state.draft.draft_id != chosen.draft_id:
        turn.state.park()
    turn.state.draft = chosen
    return await fill(turn, ANY_FIELDS())


async def cancel_task(ctx: RunContext[Turn]) -> str:
    """Drop the form being filled ("rehne do", "cancel")."""
    turn = ctx.deps
    if turn.state.draft is None:
        return "Nothing was being filled."
    turn.state.draft, turn.state.choices = None, []
    return "Draft cancelled. Nothing was saved."


set_fields.__annotations__["fields"] = ANY_FIELDS


async def request_save(ctx: RunContext[Turn]) -> str:
    """Ask HIS to prepare the change and show the Confirm card. This does NOT save."""
    return await prepare(ctx.deps)


async def prepare(turn: Turn) -> str:
    draft = turn.state.draft
    if draft is None:
        return "NO_DRAFT: nothing to save."
    capability = f"{draft.module}.{'create' if draft.mode == 'create' else 'update'}"
    if not turn.can(capability):
        turn.scope = "no_permission"
        return NO_PERMISSION
    if draft.missing():
        return f"Cannot save yet. Missing required: {', '.join(draft.missing())}."
    try:
        card = await turn.his.prepare(
            {
                "operation": capability,
                "conversationId": turn.identity.conversation_id,
                "recordId": draft.record_id,
                "expectedVersion": draft.record_version,
                "values": draft.values,
            }
        )
    except HisRejected as exc:
        if exc.status == 409 and draft.mode == "update":
            turn.state.draft = None  # stale record: it must be reopened
        return turn.note(f"HIS rejected it: {exc.message} Nothing was saved.")
    except HisDenied:
        turn.scope = "no_permission"
        return NO_PERMISSION
    turn.show(
        s.ConfirmCard(
            action_id=card["actionId"],
            title=card["title"],
            rows=[s.DiffRow(**r) for r in card["rows"]],
            expires_at=card["expiresAt"],
        )
    )
    return turn.note(
        "Confirm card is shown. Nothing is saved until the user presses Confirm. Ask them to check it."
    )


def _tools(module: Module) -> list[Callable[..., Any]]:
    async def new_tool(ctx: RunContext[Turn], fields: BaseModel) -> str:
        return await new_record(ctx.deps, module, fields)

    async def change_tool(ctx: RunContext[Turn], **arguments: Any) -> str:
        return await change_record(ctx.deps, module, arguments[module.key], arguments["fields"])

    async def open_tool(ctx: RunContext[Turn]) -> str:
        if not ctx.deps.can(f"{module.key}.read"):
            ctx.deps.scope = "no_permission"
            return NO_PERMISSION
        ctx.deps.open_screen(module)
        return f"Opening the {module.screen_title} screen (the app confirms when it is open)."

    new_tool.__name__ = f"new_{module.key}"
    new_tool.__doc__ = f"""Start adding a NEW {module.noun} and fill what the user already said. An unfinished draft is kept.

    Args:
        fields: values the user gave.
    """
    change_tool.__name__ = f"change_{module.key}"
    change_tool.__doc__ = f"""Change an EXISTING {module.noun}. Use only when the user wants to change one.

    Args:
        {module.key}: its name or ref; empty for "this {module.noun} / iska".
        fields: only the values to change.
    """
    open_tool.__name__ = f"open_{module.key}_screen"
    open_tool.__doc__ = f"Open the {module.screen_title} screen without changing anything."
    new_tool.__annotations__["fields"] = FIELDS[module.key]
    # the record argument is named after the module ("vendor"), which the model reads in the schema
    types = {"ctx": RunContext[Turn], module.key: str, "fields": FIELDS[module.key]}
    change_tool.__signature__ = inspect.Signature(  # type: ignore[attr-defined]
        [inspect.Parameter(n, inspect.Parameter.POSITIONAL_OR_KEYWORD, annotation=t) for n, t in types.items()],
        return_annotation=str,
    )
    change_tool.__annotations__ = {**types, "return": str}
    return [new_tool, change_tool, open_tool]


def tools() -> list[Callable[..., Any]]:
    own = [tool for module in modules().values() for tool in _tools(module)]
    return [*own, set_fields, resume_draft, cancel_task, request_save]
