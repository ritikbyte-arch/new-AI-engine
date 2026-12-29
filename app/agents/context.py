"""Per-turn context shared by the tools: what they learned and what the UI must show."""

import uuid
from dataclasses import dataclass, field

from app.core.security import Identity
from app.core.settings import Settings
from app.forms.form import Draft
from app.forms.module import Module
from app.orchestration.state import State
from app.privacy.masking import Masker
from app.responses import schemas as s
from app.tools.his_client import HisClient


@dataclass
class Turn:
    identity: Identity
    his: HisClient
    settings: Settings
    state: State
    masker: Masker
    said: str = ""  # everything the user wrote, to check values a model passes on
    message: str = ""  # this turn's words only
    uhid: str = ""  # read from the message by code; the model never sees it
    scope: s.Scope = "supported"
    fixed_text: str = ""  # code-written reply that replaces the model's text
    nothing: str = ""  # what to say when a tool found nothing and the model still points at "details below"
    form_problems: list[str] | None = None  # set when a form was filled: what could not go in
    changing: str = ""  # the record a change_* call opened this turn: one per message
    form_blocked: bool = False  # something the user gave did not go in: do not offer to save yet
    components: list[s.Component] = field(default_factory=list)
    commands: list[s.Command] = field(default_factory=list)
    evidence: list[str] = field(default_factory=list)  # everything a number in the reply may come from
    tools: list[str] = field(default_factory=list)
    sources: list[str] = field(default_factory=list)  # help articles the answer used
    blocked: set[str] = field(default_factory=set)  # datasets HIS lists but this model may not report on
    dataset: str = ""  # the report that was run, for the related questions under the answer

    def can(self, capability: str) -> bool:
        return capability in self.identity.capabilities and capability not in self.settings.disabled_capabilities

    def show(self, component: s.Component) -> None:
        # one card of a kind, except tables: "PO aur GRN dono batao" must show both
        def replaced(old: s.Component) -> bool:
            if old.type != component.type:
                return False
            return not isinstance(old, s.Table) or old.title == getattr(component, "title", None)

        self.components = [c for c in self.components if not replaced(c)] + [component]

    def note(self, text: str) -> str:
        """Tool results go to the model masked and are remembered as evidence."""
        self.evidence.append(text)
        return self.masker.mask(text)

    def command(self, **data: object) -> None:
        command = s.Command(
            command_id=uuid.uuid4().hex,
            context_version=self.state.draft.version if self.state.draft else 0,
            **data,  # type: ignore[arg-type]
        )
        self.commands.append(command)
        self.state.unacknowledged = [*self.state.unacknowledged, command.command_id][-10:]

    def open_screen(self, module: Module) -> None:
        if not any(c.type == "navigate" for c in self.commands):
            self.command(type="navigate", route=module.screen)

    def push_draft(self, draft: Draft, changed: list[str]) -> None:
        """Opens the existing screen and fills it; the app acknowledges each command."""
        draft.version += 1
        module = draft.spec
        self.open_screen(module)
        self.commands = [c for c in self.commands if c.type == "navigate"]
        form_id = module.form_id
        self.command(
            type="patch_fields",
            form_id=form_id,
            draft_id=draft.draft_id,
            version=draft.version,
            mode="edit" if draft.mode == "update" else "create",
            record_id=draft.record_id or None,
            values=dict(draft.values),
            labels=dict(draft.labels),
        )
        if changed:
            self.command(type="highlight_field", form_id=form_id, fields=changed)
        name = draft.labels.get(module.name_field, module.noun)
        title = f"New {module.noun}" if draft.mode == "create" else f"Update {name}"
        self.show(
            s.FormProgress(
                title=title,
                filled=[s.Row(label=a, value=b) for a, b in draft.filled()],
                missing=draft.missing(),
            )
        )
