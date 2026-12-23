"""Action agent toolset: fills a master draft and asks HIS to prepare a change. It cannot save."""

import inspect
import re
from collections.abc import Callable
from typing import Any, Literal

from pydantic import BaseModel, create_model, model_validator
from pydantic_ai import RunContext

from app.agents.context import Turn
from app.agents.data_agent import NO_PERMISSION, find, language, offer, ref_of
from app.forms import form
from app.forms.matching import normalise
from app.forms.module import LOCATION_KEYS, Module, modules
from app.orchestration.state import State
from app.responses import schemas as s
from app.tools.his_client import HisDenied, HisRejected

_RULES = """Only what the user actually said. Keep tokens like [PHONE_1] unchanged.

Write country, state, district and city in English letters, even if the user wrote them in Hindi.
"""


def _plain(name: str) -> str:
    return "".join(c for c in name.lower() if c.isalnum())


# what the screen calls a field ("Drug Licence No.") -> the argument it goes in ("dlno")
_BY_LABEL = {_plain(f.label): f.arg or f.key for m in modules().values() for f in m.fields}
_YES_NO = {f.key for m in modules().values() for f in m.fields if f.check == "yesno"}


class _Fields(BaseModel):
    @model_validator(mode="before")
    @classmethod
    def by_label(cls, data: Any) -> Any:
        """A small model may name an argument after the label; unknown names are otherwise dropped in silence."""
        if not isinstance(data, dict):
            return data
        renamed = dict(data)
        for name, value in data.items():
            key = _BY_LABEL.get(_plain(name))
            if name not in cls.model_fields and key in cls.model_fields and not renamed.get(key):
                renamed[key] = value
        return renamed


def _model(name: str, args: list[str]) -> type[BaseModel]:
    # a fixed list in the schema, or the model guesses codes for it ("N", "false")
    types = {
        a: (Literal["Active", "Inactive"] if a == "isActive" else Literal["Yes", "No"] if a in _YES_NO else str)
        for a in args
    }
    model: type[BaseModel] = create_model(
        name, __base__=_Fields, **{a: (t | None, None) for a, t in types.items()}
    )  # type: ignore[call-overload]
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


_CITY_WORDS = re.compile(r"\b(city|town|village|shehar|shahar|sheher|gaon)\b|शहर|सिटी|गाँव|गांव", re.IGNORECASE)


def _city_copied_from_address(turn: Turn, draft: form.Draft, data: dict[str, str]) -> bool:
    """A small model also sends a new street as the city, and a real city may carry that street's name.

    A city already on the form is only moved when the user speaks of the city.
    """
    city, address = normalise(data.get("city", "")), normalise(data.get("address", ""))
    if not (city and draft.values.get("cityId")) or _CITY_WORDS.search(turn.message):
        return False
    return f" {city} " in f" {address} "


async def fill(turn: Turn, fields: BaseModel) -> str:
    draft = turn.state.draft
    assert draft is not None
    data = {
        k: turn.masker.unmask(v) for k, v in fields.model_dump(exclude_none=True).items() if str(v).strip()
    }
    if _city_copied_from_address(turn, draft, data):
        del data["city"]
    changed, problems = form.set_simple_fields(draft, data)
    picked, not_picked = await form.set_lookups(draft, data, turn.his)
    changed, problems = changed + picked, problems + not_picked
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
    turn.form_blocked = turn.form_blocked or bool(problems)
    turn.form_problems = [*problems, *([location.note] if location.note else [])]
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
    if location.note:
        result += f" Note: {location.note}"
    if problems:
        result += f" Problems: {' '.join(problems)}"
    elif not missing:
        result += " All required fields are filled: call request_save if the user wants to save."
    return turn.note(result)


_FORM_REPLY = {
    "en": (
        "I filled the {noun} form. Nothing is saved yet.",
        "Still empty: {missing}.",
        "Pick the place from the list below.",
        'All required fields are filled. Type "save karo" to review and save.',
    ),
    "hinglish": (
        "{noun} form mein bhar diya hai, abhi save nahi hua.",
        "Ye bharna baaki hai: {missing}.",
        "Jagah neeche list se chuniye.",
        'Sab zaroori fields bhar gaye. Check karke "save karo" likhiye.',
    ),
    "hi": (
        "{noun} फ़ॉर्म में भर दिया है, अभी सेव नहीं हुआ।",
        "ये भरना बाकी है: {missing}।",
        "जगह नीचे सूची से चुनिए।",
        'सभी ज़रूरी फ़ील्ड भर गए। जाँच कर "save karo" लिखिए।',
    ),
}
_CARD_REPLY = {
    "en": "I filled the {noun} form. Check the Confirm card: nothing is saved until you press Confirm.",
    "hinglish": "{noun} form bhar diya hai. Confirm card check karein: Confirm dabane par hi save hoga.",
    "hi": "{noun} फ़ॉर्म भर दिया है। Confirm कार्ड जाँच लें: Confirm दबाने पर ही सेव होगा।",
}


async def save_if_asked(turn: Turn, message: str) -> None:
    """The user asked to save in the same message and the model only filled the form: ask HIS for the card.

    This prepares; only the user's own Confirm saves.
    """
    draft = turn.state.draft
    if draft is None or draft.missing() or turn.state.choices or turn.form_blocked:
        return
    if "request_save" in turn.tools or not any(c.type == "form_progress" for c in turn.components):
        return
    notes = turn.form_problems or []
    turn.tools.append("request_save")
    result = await prepare(turn)
    if any(c.type == "confirm_card" for c in turn.components):
        reply = _CARD_REPLY[language(turn, message)].format(noun=draft.spec.noun.title())
        turn.fixed_text = " ".join([*notes, reply])
    else:
        turn.fixed_text = result  # HIS's own reason for refusing


_CITY_REPLY = {
    "en": ("Cities in {district}: {count}. Click one to fill it.", "Choose the district first, then ask for the cities.",
           "HIS has no city for {district}."),
    "hinglish": ("{district} ki {count} city neeche hain. Click karke chuniye.", "Pehle district chuniye, phir city poochhiye.",
                 "{district} ke liye HIS mein koi city nahi hai."),
    "hi": ("{district} के {count} शहर नीचे हैं। क्लिक करके चुनिए।", "पहले जिला चुनिए, फिर शहर पूछिए।",
           "{district} के लिए HIS में कोई शहर नहीं है।"),
}


async def list_cities(turn: Turn, message: str) -> str:
    """Every city of the district on the form, straight from HIS, each one click away. No model."""
    draft = turn.state.draft
    assert draft is not None
    shown, no_district, none = _CITY_REPLY[language(turn, message)]
    if not draft.values.get("districtId"):
        return no_district
    district = draft.labels["districtId"]
    rows = await turn.his.places("cities", int(draft.values["districtId"]))
    if not rows:
        return none.format(district=district)
    parents = [k for k in LOCATION_KEYS[:-1] if draft.values.get(k)]
    turn.state.choices = [
        form.Choice(
            ids={**{k: int(draft.values[k]) for k in parents}, "cityId": int(row["id"])},
            names={**{k: draft.labels[k] for k in parents}, "cityId": str(row["name"])},
        )
        for row in sorted(rows, key=lambda r: str(r["name"]).lower())
    ]
    options = [
        s.Option(label=c.names["cityId"], action="pick_place", value=str(i)) for i, c in enumerate(turn.state.choices)
    ]
    turn.show(s.PickList(title=f"Cities in {district}", options=options))
    return shown.format(district=district, count=len(options))


def picked_place(state: State, message: str) -> str | None:
    """A typed name that is exactly one of the places on offer counts as a click on it."""
    wanted = normalise(message)
    hits = [i for i, c in enumerate(state.choices) if normalise(c.names.get("cityId", "")) == wanted]
    return str(hits[0]) if state.draft and wanted and len(hits) == 1 else None


def form_reply(turn: Turn, message: str) -> str:
    """What happened to the form, read from the form itself: a small model may claim values that are not in it.

    Empty when the turn filled no form, or also shows something the model has to explain (a table, a card).
    """
    draft = turn.state.draft
    if turn.form_problems is None or draft is None:
        return ""
    if any(c.type not in ("form_progress", "pick_list") for c in turn.components):
        return ""
    filled, empty, pick, complete = _FORM_REPLY[language(turn, message)]
    lines = [filled.format(noun=draft.spec.noun.capitalize()), *turn.form_problems]
    if turn.state.choices:
        lines.append(pick)
    missing = draft.missing()
    if missing:
        lines.append(empty.format(missing=", ".join(missing)))
    elif not turn.form_problems and not turn.state.choices:
        lines.append(complete)
    return " ".join(lines)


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
    name = "" if form.is_request_words(name) else name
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
    name = str(found[0][module.name_field])
    if turn.changing and turn.changing != name:
        # "A aur B dono mein se kiska...": undo what the first call put on the screen and ask
        turn.commands = [c for c in turn.commands if c.type not in ("navigate", "patch_fields", "highlight_field")]
        turn.components = [c for c in turn.components if c.type != "form_progress"]
        turn.state.draft, turn.form_problems = None, None
        turn.fixed_text = _WHICH_ONE[language(turn, turn.message)].format(a=turn.changing, b=name)
        return turn.note("Two records were named. Nothing was filled. Ask the user which one.")
    turn.changing = name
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


_CANCELLED = {
    "en": "I cancelled the {noun} draft. Nothing was saved.",
    "hinglish": "{noun} ka draft cancel kar diya. Kuch save nahi hua.",
    "hi": "{noun} का ड्राफ़्ट रद्द कर दिया। कुछ सेव नहीं हुआ।",
}
_NO_DRAFT = {
    "en": "No draft was open, so there is nothing to cancel. Anything already done can only be changed on its own screen.",
    "hinglish": "Koi draft khula nahi tha, isliye cancel karne ko kuch nahi hai. Jo pehle ho chuka hai wo uski apni screen se hi badlega.",
    "hi": "कोई ड्राफ़्ट खुला नहीं था, इसलिए रद्द करने को कुछ नहीं है। जो पहले हो चुका है वह उसकी अपनी स्क्रीन से ही बदलेगा।",
}
_WHICH_ONE = {
    "en": "You named two vendors: {a} and {b}. Which one should I change? Send one name.",
    "hinglish": "Aapne do naam bataye: {a} aur {b}. Kisme badlav karna hai? Ek naam likhiye.",
    "hi": "आपने दो नाम बताए: {a} और {b}। किसमें बदलाव करना है? एक नाम लिखिए।",
}


async def cancel_task(ctx: RunContext[Turn]) -> str:
    """Drop the form being filled ("rehne do", "cancel", "undo")."""
    turn = ctx.deps
    lang = language(turn, turn.message)
    if turn.state.draft is None:
        turn.fixed_text = _NO_DRAFT[lang]
        return "Nothing was being filled."
    noun = turn.state.draft.spec.noun
    turn.state.draft, turn.state.choices = None, []
    turn.fixed_text = _CANCELLED[lang].format(noun=noun.capitalize() if lang == "hinglish" else noun)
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
    turn.form_problems = None  # HIS answers now: a Confirm card or its reason for refusing is the news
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
    return [new_tool, open_tool] if module.create_only else [new_tool, change_tool, open_tool]


def tools() -> list[Callable[..., Any]]:
    own = [tool for module in modules().values() for tool in _tools(module)]
    return [*own, set_fields, resume_draft, cancel_task, request_save]
