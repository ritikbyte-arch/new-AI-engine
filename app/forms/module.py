"""Master modules the assistant knows, each described by one file in registry/modules."""

from functools import lru_cache

from pydantic import BaseModel, Field

from app.core.settings import ROOT

LOCATION_KEYS = ("countryId", "stateId", "districtId", "cityId")


class FieldSpec(BaseModel):
    key: str
    label: str
    required: bool = False
    max_length: int = Field(default=500, alias="maxLength")
    check: str = ""
    # a dropdown filled from a HIS list (connector lookups/{kind}): the model names it in `arg`, the draft holds the id
    lookup: str = ""
    arg: str = ""
    parent: str = ""  # the field whose chosen value this list depends on (sub-sub group <- sub group)
    multiple: bool = False  # several entries of the list; the draft holds their ids as "3,7"
    # a second argument that only narrows the list, never stored (a salt's strength is part of its name)
    hint_arg: str = Field(default="", alias="hintArg")
    # a dropdown with a fixed list on the screen
    choices: list[str] = Field(default_factory=list)


class Pick(BaseModel):
    field: str
    empty: str


class Module(BaseModel):
    key: str
    enabled: bool = False  # a generated file does nothing until a developer has reviewed it
    # HIS cannot list this master completely (Item Master lists 500 rows at most), so nothing is searched or changed
    # from chat: only new records are added
    create_only: bool = Field(default=False, alias="createOnly")
    noun: str
    screen_title: str = Field(alias="screenTitle")
    screen: str
    form_id: str = Field(alias="formId")
    id_field: str = Field(alias="idField")
    name_field: str = Field(alias="nameField")
    default_country: str = Field(default="", alias="defaultCountry")
    open_phrases: list[str] = Field(default_factory=list, alias="openPhrases")
    pick: Pick
    columns: list[tuple[str, str]]
    card: list[tuple[str, str]]
    fields: list[FieldSpec]

    def has(self, key: str) -> bool:
        return any(f.key == key for f in self.fields)

    def args(self) -> list[str]:
        """The argument names a tool takes for this module (ids become the names people say)."""
        plain = [f.arg or f.key for f in self.fields if f.key not in (*LOCATION_KEYS, "mappingBranch")]
        plain += [f.hint_arg for f in self.fields if f.hint_arg]
        if self.has("mappingBranch"):
            plain.append("branches")
        if self.has("cityId"):
            plain += ["country", "state", "district", "city"]
        return plain


@lru_cache
def modules() -> dict[str, Module]:
    loaded = (
        Module.model_validate_json(path.read_text(encoding="utf-8"))
        for path in sorted((ROOT / "registry" / "modules").glob("*.json"), reverse=True)
    )
    return {m.key: m for m in loaded if m.enabled}
