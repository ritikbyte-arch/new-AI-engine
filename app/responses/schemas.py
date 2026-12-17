"""Typed response the React app renders. Mirrored in the frontend's aiTypes.ts. No model HTML ever."""

from typing import Annotated, Literal

from pydantic import BaseModel, Field

Scope = Literal[
    "supported", "no_permission", "not_integrated", "not_in_software", "temporary_failure", "off_topic", "clinical"
]


class Row(BaseModel):
    label: str
    value: str


class Option(BaseModel):
    label: str
    action: str
    value: str = ""


class RecordCard(BaseModel):
    type: Literal["record_card"] = "record_card"
    title: str
    rows: list[Row]
    status: str = ""


class Table(BaseModel):
    type: Literal["table"] = "table"
    title: str
    columns: list[str]
    rows: list[list[str]]
    total: int


class PickList(BaseModel):
    type: Literal["pick_list"] = "pick_list"
    title: str
    options: list[Option]


class FormProgress(BaseModel):
    type: Literal["form_progress"] = "form_progress"
    title: str
    filled: list[Row]
    missing: list[str]


class DiffRow(BaseModel):
    label: str
    old: str | None = None
    new: str


class ConfirmCard(BaseModel):
    type: Literal["confirm_card"] = "confirm_card"
    action_id: str = Field(serialization_alias="actionId")
    title: str
    rows: list[DiffRow]
    expires_at: str = Field(serialization_alias="expiresAt")


class Buttons(BaseModel):
    type: Literal["buttons"] = "buttons"
    options: list[Option]


class ErrorCard(BaseModel):
    type: Literal["error_card"] = "error_card"
    message: str


Component = Annotated[
    RecordCard | Table | PickList | FormProgress | ConfirmCard | Buttons | ErrorCard,
    Field(discriminator="type"),
]


class Command(BaseModel):
    """Allowlisted UI command; the app returns an acknowledgement for each commandId."""

    command_id: str = Field(serialization_alias="commandId")
    context_version: int = Field(serialization_alias="contextVersion")
    type: Literal["navigate", "patch_fields", "highlight_field"]
    route: str = ""
    form_id: str = Field(default="", serialization_alias="formId")
    draft_id: str = Field(default="", serialization_alias="draftId")
    version: int = 0
    mode: str = ""
    record_id: int | None = Field(default=None, serialization_alias="recordId")
    values: dict[str, str] = Field(default_factory=dict)
    labels: dict[str, str] = Field(default_factory=dict)
    fields: list[str] = Field(default_factory=list)


class AssistantReply(BaseModel):
    text: str
    scope: Scope = "supported"
    components: list[Component] = Field(default_factory=list)
    commands: list[Command] = Field(default_factory=list)
    suggestions: list[str] = Field(default_factory=list)
    meta: dict[str, object] = Field(default_factory=dict)
