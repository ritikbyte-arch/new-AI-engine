"""The generic master form: draft, validation, branches and the location cascade."""

import re
import uuid
from typing import Any

from pydantic import BaseModel, Field

from app.forms import validators as v
from app.forms.matching import match, normalise
from app.forms.module import LOCATION_KEYS, FieldSpec, Module, modules
from app.tools.his_client import HisClient

LEVELS = ("countries", "states", "districts", "cities")


class Draft(BaseModel):
    """Keys are the screen's react-hook-form names and the HIS DTO names, so values flow 1:1."""

    module: str = "vendor"
    draft_id: str = Field(default_factory=lambda: uuid.uuid4().hex)
    version: int = 1
    mode: str = "create"
    record_id: int = 0
    record_version: str = ""
    values: dict[str, str] = Field(default_factory=dict)
    labels: dict[str, str] = Field(default_factory=dict)

    def put(self, key: str, value: str, label: str | None = None) -> None:
        self.values[key] = value
        self.labels[key] = label if label is not None else value

    @property
    def spec(self) -> Module:
        return modules()[self.module]

    def clear_below(self, key: str) -> None:
        for child in LOCATION_KEYS[LOCATION_KEYS.index(key) + 1 :]:
            self.values.pop(child, None)
            self.labels.pop(child, None)

    def missing(self) -> list[str]:
        return [f.label for f in self.spec.fields if f.required and not self.values.get(f.key)]

    def filled(self) -> list[tuple[str, str]]:
        return [
            (f.label, self.labels.get(f.key, self.values[f.key]))
            for f in self.spec.fields
            if self.values.get(f.key)
        ]


_CHECKS = {
    "phone": v.phone,
    "email": v.email,
    "gstin": v.gstin,
    "pincode": v.pincode,
    "credit_days": v.credit_days,
    "status": v.status,
    "yesno": v.yes_no,
    "gst": v.gst_percent,
    "packing": v.packing,
    "snomed": v.snomed,
}


# the words of the request itself, which a small model sometimes sends as the record's name
_REQUEST_WORDS = frozenset(
    ["a", "an", "add", "banao", "company", "create", "item", "karo", "manufacturer", "medicine", "naya", "naye", "nayi", "new", "plz", "pls", "please", "rack", "supplier", "the", "vendor", "नया", "नयी", "वेंडर", "सप्लायर", "जोड़ो"]
)


def is_request_words(value: str) -> bool:
    words = value.lower().split()
    return bool(words) and all(w.strip(".,!") in _REQUEST_WORDS for w in words)


# "Paracetamol + Caffeine", "paracetamol aur caffeine"
_LIST_SPLIT = re.compile(r",|\+|&|\band\b|\baur\b| और ", re.IGNORECASE)


def _problem(field: FieldSpec, typed: str, found: list[dict[str, Any]], near: list[dict[str, Any]]) -> str:
    """Why the words did not pick exactly one entry of the list."""
    if found:
        names = ", ".join(str(o["name"]) for o in found[:MAX_NAMED])
        more = f" and {len(found) - MAX_NAMED} more" if len(found) > MAX_NAMED else ""
        return f"{field.label} '{typed}' fits several: {names}{more}. Tell me which one."
    hint = f" Did you mean: {', '.join(str(o['name']) for o in near)}?" if near else ""
    return f"{field.label} '{typed}' is not in HIS masters.{hint}"


def _pick_several(
    field: FieldSpec, raw: str, hint: str, options: list[dict[str, Any]]
) -> tuple[list[dict[str, Any]], list[str]]:
    """Every entry the words name, or nothing: a list with one of them missing would be saved as if complete."""
    whole = [o for o in options if normalise(str(o["name"])) == normalise(raw)]
    parts = [raw] if len(whole) == 1 else [p.strip() for p in _LIST_SPLIT.split(raw) if p.strip()]
    chosen: dict[int, dict[str, Any]] = {}
    problems = []
    wanted = normalise(hint).replace(" ", "")
    for part in parts:
        found, near = match(part, options, lambda o: str(o["name"]))
        if len(found) > 1 and wanted:
            found = [o for o in found if wanted in normalise(str(o["name"])).replace(" ", "")] or found
        if len(found) == 1:
            chosen[int(found[0]["id"])] = found[0]
        else:
            problems.append(_problem(field, part, found, near))
    return ([] if problems else [chosen[i] for i in sorted(chosen)]), problems


def set_simple_fields(draft: Draft, fields: dict[str, str]) -> tuple[list[str], list[str]]:
    """Validates and stores plain fields. Returns (changed keys, problems)."""
    changed, problems = [], []
    for field in draft.spec.fields:
        key = field.key
        raw = fields.get(key)
        if raw is None or key in LOCATION_KEYS or key == "mappingBranch" or field.lookup:
            continue
        if key == draft.spec.name_field and is_request_words(raw):
            continue
        check = _CHECKS.get(field.check)
        if field.choices:
            result = v.choice(raw, field.choices, field.label)
        else:
            result = check(raw) if check else v.text(raw, field.max_length, field.label)
        if not result.ok:
            problems.append(result.message)
            continue
        shown = None
        if key == "isActive":
            shown = "Active" if result.value == "1" else "Inactive"
        elif field.check == "yesno":
            shown = "Yes" if result.value == "1" else "No"
        draft.put(key, result.value, shown)
        changed.append(key)
    return changed, problems


async def set_branches(draft: Draft, wanted: str, his: HisClient, current_branch: int) -> list[str]:
    branches = await his.branches()
    if wanted.strip().lower() in {"all", "sab", "sabhi", "सभी"}:
        chosen = branches
    elif wanted.strip().lower() in {"current", "this", "yahi", "ye"}:
        chosen = [b for b in branches if b["id"] == current_branch]
    else:
        chosen = []
        for part in filter(None, (p.strip() for p in wanted.replace(" and ", ",").split(","))):
            found, _ = match(part, branches, lambda b: str(b["name"]))
            if len(found) != 1:
                names = ", ".join(str(b["name"]) for b in branches)
                return [f"Branch '{part}' is not a single match. Available branches: {names}."]
            chosen.append(found[0])
    if not chosen:
        return ["No branch is available for this user."]
    draft.put("mappingBranch", ",".join(str(b["id"]) for b in chosen), ", ".join(str(b["name"]) for b in chosen))
    return []


async def label_branches(draft: Draft, his: HisClient) -> None:
    """A saved record holds branch ids; people need the names. Unknown ids stay as they are."""
    ids = draft.values.get("mappingBranch", "")
    if ids:
        names = {str(b["id"]): str(b["name"]) for b in await his.branches()}
        draft.labels["mappingBranch"] = ", ".join(names.get(i.strip(), i.strip()) for i in ids.split(","))


MAX_NAMED = 6  # how many names of a list are written out when asking which one is meant


async def set_lookups(draft: Draft, fields: dict[str, str], his: HisClient) -> tuple[list[str], list[str]]:
    """Dropdown fields filled from a HIS list: the user's words become the list's id, never a guessed one.

    The fields come in the module file's order, so a parent is set before the list that depends on it.
    Choosing another parent clears a child that may not fit it any more. Returns (changed keys, problems).
    """
    changed: list[str] = []
    problems: list[str] = []
    specs = {f.key: f for f in draft.spec.fields}
    for field in draft.spec.fields:
        raw = fields.get(field.arg) if field.lookup else None
        if not raw:
            continue
        parent = specs.get(field.parent)
        if parent and not draft.values.get(parent.key):
            problems.append(f"Choose the {parent.label} first, then the {field.label}.")
            continue
        options = await his.lookup(field.lookup, int(draft.values[parent.key]) if parent else 0)
        if field.multiple:
            several, unclear = _pick_several(field, raw, fields.get(field.hint_arg, ""), options)
            problems += unclear
            if several:
                draft.put(
                    field.key,
                    ",".join(str(o["id"]) for o in several),
                    " + ".join(str(o["name"]) for o in several),
                )
                changed.append(field.key)
            continue
        found, near = match(raw, options, lambda o: str(o["name"]))
        if len(found) != 1:
            problems.append(_problem(field, raw.strip(), found, near))
            continue
        chosen = found[0]
        if draft.values.get(field.key) != str(chosen["id"]):
            for child in draft.spec.fields:
                if child.parent == field.key and draft.values.pop(child.key, None) is not None:
                    draft.labels.pop(child.key, None)
        draft.put(field.key, str(chosen["id"]), str(chosen["name"]))
        changed.append(field.key)
    return changed, problems


class Choice(BaseModel):
    """One pickable place with its whole parent path, so a click fills every level."""

    ids: dict[str, int]
    names: dict[str, str]

    @property
    def title(self) -> str:
        return ", ".join(self.names[k] for k in reversed(LOCATION_KEYS) if k in self.names)


def apply_choice(draft: Draft, choice: Choice) -> list[str]:
    deepest = max(LOCATION_KEYS.index(k) for k in choice.ids)
    for key in LOCATION_KEYS[: deepest + 1]:
        if key in choice.ids:
            if draft.values.get(key) != str(choice.ids[key]):
                draft.clear_below(key)
            draft.put(key, str(choice.ids[key]), choice.names[key])
    return list(choice.ids)


class LocationResult(BaseModel):
    changed: list[str] = Field(default_factory=list)
    choices: list[Choice] = Field(default_factory=list)
    problem: str = ""
    note: str = ""  # something the user should see that does not stop a save


def _with(base: Choice, key: str, row: dict[str, Any]) -> Choice:
    return Choice(ids={**base.ids, key: int(row["id"])}, names={**base.names, key: str(row["name"])})


async def resolve_location(
    draft: Draft, his: HisClient, country: str = "", state: str = "", district: str = "", city: str = ""
) -> LocationResult:
    """Walks Country -> State -> District -> City over real HIS options. Never invents one."""
    if not any((country, state, district, city)):
        return LocationResult()
    countries = await his.places("countries")
    current_country = draft.values.get("countryId")
    if country:
        found, near = match(country, countries, lambda r: str(r["name"]))
    else:
        found = [r for r in countries if str(r["id"]) == current_country] or [
            r for r in countries if str(r["name"]).lower() == draft.spec.default_country.lower()
        ]
        near = []
    if len(found) != 1:
        return _unmatched("Country", country, near, Choice(ids={}, names={}), "countryId")
    path = _with(Choice(ids={}, names={}), "countryId", found[0])
    same_country = str(path.ids["countryId"]) == current_country

    states = await his.places("states", path.ids["countryId"])
    state_row: dict[str, Any] | None = None
    if state:
        found, near = match(state, states, lambda r: str(r["name"]))
        if len(found) != 1:
            return _unmatched("State", state, near, path, "stateId")
        state_row = found[0]
    elif same_country and draft.values.get("stateId") and not (district or city):
        state_row = next((r for r in states if str(r["id"]) == draft.values["stateId"]), None)

    # districts to search: the named/known state first, else every state of the country
    search_states = [state_row] if state_row else states
    if not state and not district and draft.values.get("stateId") and same_country:
        search_states = [r for r in states if str(r["id"]) == draft.values["stateId"]] or states

    if not district and not city:
        if state_row:
            return LocationResult(changed=apply_choice(draft, _with(path, "stateId", state_row)))
        return LocationResult(changed=apply_choice(draft, path))

    wanted_district = district
    if not wanted_district and state_row is None and draft.values.get("districtId") and same_country:
        cities = await his.places("cities", int(draft.values["districtId"]))
        found, _ = match(city, cities, lambda r: str(r["name"]))
        if len(found) == 1:
            draft.put("cityId", str(found[0]["id"]), str(found[0]["name"]))
            return LocationResult(changed=["cityId"])
        if found:  # several in the district already on the form: ask, never look elsewhere
            ids = {k: int(draft.values[k]) for k in LOCATION_KEYS[:3] if draft.values.get(k)}
            names = {k: draft.labels[k] for k in ids}
            return LocationResult(
                choices=[_with(Choice(ids=ids, names=names), "cityId", c) for c in found]
            )

    candidates: list[tuple[Choice, str]] = []
    for row in search_states:
        parent = _with(path, "stateId", row)
        for d in await his.places("districts", int(row["id"])):
            candidates.append((_with(parent, "districtId", d), str(d["name"])))

    # a city usually sits in the district of the same name (Jaipur city, Jaipur district)
    found_d, near_d = match(wanted_district or city, candidates, lambda c: c[1])
    if not found_d and city and state_row:
        found_d = candidates  # scan every district of the named state for this city
    if not found_d:
        field = "District" if district else "City"
        hint = "" if district else " Tell me its district."
        return LocationResult(
            problem=f"{field} '{district or city}' was not found in HIS masters.{hint}"
            + (f" Did you mean: {', '.join(c[1] for c in near_d)}?" if near_d else "")
        )
    if not city:
        if len(found_d) == 1:
            return LocationResult(changed=apply_choice(draft, found_d[0][0]))
        return LocationResult(choices=[c[0] for c in found_d[:8]])

    matches: list[Choice] = []
    near_cities: list[str] = []
    for choice, _name in found_d[:80]:
        cities = await his.places("cities", choice.ids["districtId"])
        found, near = match(city, cities, lambda r: str(r["name"]))
        matches += [_with(choice, "cityId", c) for c in found]
        near_cities += [str(c["name"]) for c in near]
    exact = [m for m in matches if m.names["cityId"].lower() == city.strip().lower()]
    matches = exact or matches
    if not exact:
        # masters name the town itself "Jaipur City" beside its areas, "Shyam Nagar (Jaipur)"
        own = {f"{normalise(city)} city", f"{normalise(city)} city so"}
        town = [m for m in matches if normalise(m.names["cityId"]) in own]
        if len(town) == 1:
            return LocationResult(
                changed=apply_choice(draft, town[0]),
                note=f"Filled '{town[0].names['cityId']}' for '{city.strip()}'.",
            )
    if len(matches) == 1:
        return LocationResult(changed=apply_choice(draft, matches[0]))
    if matches:
        # the city is still the user's choice, but what every match agrees on is already known
        first = matches[0]
        shared = [k for k in first.ids if all(m.ids[k] == first.ids[k] for m in matches)]
        known = Choice(ids={k: first.ids[k] for k in shared}, names={k: first.names[k] for k in shared})
        note = "" if exact else f"No city is named exactly '{city.strip()}'. These contain that name."
        # every one is offered: the right place must not be cut off a short list
        return LocationResult(changed=apply_choice(draft, known), choices=matches, problem=note)
    changed = apply_choice(draft, found_d[0][0]) if len(found_d) == 1 else []
    return LocationResult(
        changed=changed,
        problem=f"City '{city}' does not exist in HIS. Type \"saari city dikhao\" to see every city."
        + (f" Did you mean: {', '.join(dict.fromkeys(near_cities))}?" if near_cities else ""),
    )


def _unmatched(label: str, typed: str, near: list[dict[str, Any]], base: Choice, key: str) -> LocationResult:
    if near:
        return LocationResult(choices=[_with(base, key, r) for r in near])
    return LocationResult(problem=f"{label} '{typed}' was not found in HIS masters.")
