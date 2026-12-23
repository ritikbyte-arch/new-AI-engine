"""Model providers an administrator set up from the AI Admin screen, per hospital. Keys are encrypted."""

import ipaddress
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from cryptography.fernet import Fernet, InvalidToken

# cloud addresses are fixed here, so a typed address can never receive a cloud key
CLOUD = {
    "anthropic": None,
    "openai": None,
    "gemini": None,
    "groq": "https://api.groq.com/openai/v1",
    "nvidia": "https://integrate.api.nvidia.com/v1",
}
NAMES = (*CLOUD, "local")
# one question costs about 7,000 tokens; the top stops a typing mistake from removing the spending cap
MIN_DAILY, MAX_DAILY = 10_000, 100_000_000
INVOICE_MODEL = "claude-sonnet-5-6"  # the one that read all three sample bills correctly
INVOICE_SOURCES = ("claude", "local")


class BadProvider(ValueError):
    pass


@dataclass(frozen=True)
class Chosen:
    provider: str
    model: str
    key: str = ""
    base_url: str = ""


def local_url(url: str) -> str:
    """Only an address on this machine or the hospital network: patient text must not leave through it."""
    parts = urlsplit(url.strip())
    host = parts.hostname or ""
    if parts.scheme not in ("http", "https") or parts.username or parts.password:
        raise BadProvider("Use an http or https address without a user name.")
    if host != "localhost":
        try:
            address = ipaddress.ip_address(host)
        except ValueError:
            raise BadProvider("Use localhost or the server's network IP address.") from None
        if not address.is_private or address.is_link_local or address.is_unspecified:
            raise BadProvider("The local model must be on this computer or the hospital network.")
    return url.strip().rstrip("/")


class ProviderStore:
    def __init__(self, path: Path, key_file: Path) -> None:
        self.path, self.key_file = path, key_file

    def _cipher(self) -> Fernet:
        if not self.key_file.exists():
            self.key_file.parent.mkdir(parents=True, exist_ok=True)
            self.key_file.write_bytes(Fernet.generate_key())
            os.chmod(self.key_file, 0o600)
        return Fernet(self.key_file.read_bytes())

    def _read(self) -> dict[str, Any]:
        if not self.path.exists():
            return {}
        data: dict[str, Any] = json.loads(self.path.read_text(encoding="utf-8"))
        return data

    def _write(self, data: dict[str, Any]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        draft = self.path.with_suffix(".tmp")
        draft.write_text(json.dumps(data, indent=1), encoding="utf-8")
        draft.replace(self.path)  # never a half written file

    def _chosen(self, provider: str, row: dict[str, str]) -> Chosen:
        key = ""
        if row.get("key"):
            try:
                key = self._cipher().decrypt(row["key"].encode()).decode()
            except InvalidToken:
                key = ""  # the key file changed: the admin enters the key again
        return Chosen(provider, row.get("model", ""), key, row.get("baseUrl", ""))

    def get(self, hosp_id: int, provider: str) -> Chosen | None:
        row = self._read().get(str(hosp_id), {}).get("providers", {}).get(provider)
        return self._chosen(provider, row) if row else None

    def active(self, hosp_id: int) -> Chosen | None:
        name = self._read().get(str(hosp_id), {}).get("active", "")
        return self.get(hosp_id, name) if name else None

    def save(self, hosp_id: int, provider: str, model: str, key: str, base_url: str) -> None:
        model = model.strip()
        if not model:
            raise BadProvider("Enter the model name.")
        data = self._read()
        tenant = data.setdefault(str(hosp_id), {"providers": {}, "active": ""})
        row = dict(tenant["providers"].get(provider, {}))
        if provider == "local":
            url = local_url(base_url)
            if url != row.get("baseUrl"):
                row.pop("key", None)  # a key belongs to the address it was typed for
            row["baseUrl"] = url
        if key.strip():
            row["key"] = self._cipher().encrypt(key.strip().encode()).decode()
        elif provider != "local" and not row.get("key"):
            raise BadProvider("Enter the API key.")
        row["model"] = model
        tenant["providers"][provider] = row
        self._write(data)

    def use(self, hosp_id: int, provider: str) -> None:
        """An empty name goes back to the server's own configuration."""
        data = self._read()
        tenant = data.setdefault(str(hosp_id), {"providers": {}, "active": ""})
        if provider and provider not in tenant["providers"]:
            raise BadProvider("Save this provider first.")
        tenant["active"] = provider
        self._write(data)

    def remove(self, hosp_id: int, provider: str) -> None:
        data = self._read()
        tenant = data.get(str(hosp_id))
        if not tenant:
            return
        tenant["providers"].pop(provider, None)
        if tenant.get("active") == provider:
            tenant["active"] = ""
        self._write(data)

    def limits(self, hosp_id: int) -> tuple[int, int] | None:
        """(per user, whole hospital) daily tokens, if the administrator set them."""
        row = self._read().get(str(hosp_id), {}).get("limits")
        return (row["user"], row["tenant"]) if row else None

    def set_limits(self, hosp_id: int, user: int, tenant: int) -> None:
        if not MIN_DAILY <= user <= tenant <= MAX_DAILY:
            raise BadProvider(
                f"Enter {MIN_DAILY:,} to {MAX_DAILY:,} tokens; one user's limit cannot exceed the hospital's."
            )
        data = self._read()
        tenant_row = data.setdefault(str(hosp_id), {"providers": {}, "active": ""})
        tenant_row["limits"] = {"user": user, "tenant": tenant}
        self._write(data)

    def invoice(self, hosp_id: int) -> tuple[bool, str]:
        """(on, model) for reading supplier invoices. Off until the administrator turns it on: the photo goes to
        the Anthropic account saved here, so it is an explicit choice."""
        row = self._read().get(str(hosp_id), {}).get("invoice", {})
        return bool(row.get("on")), str(row.get("model") or INVOICE_MODEL)

    def invoice_source(self, hosp_id: int) -> str:
        """Who reads the picture: "claude" (the photo goes to Anthropic) or "local" (the hospital's OCR reads it and
        only its text goes to Claude)."""
        row = self._read().get(str(hosp_id), {}).get("invoice", {})
        return "local" if row.get("source") == "local" else "claude"

    def set_invoice(self, hosp_id: int, on: bool, model: str, source: str = "claude") -> None:
        model = model.strip() or INVOICE_MODEL
        if source not in INVOICE_SOURCES:
            raise BadProvider("Choose Claude or the local OCR.")
        if on:
            saved = self.get(hosp_id, "anthropic")
            if saved is None or not saved.key:
                raise BadProvider("Save an Anthropic API key first: invoices are read with it.")
            if source == "local":
                local = self.get(hosp_id, "local")
                if local is None or not local.base_url or not local.key:
                    raise BadProvider("Save the local model (address and key) first: the local OCR runs beside it.")
        data = self._read()
        tenant = data.setdefault(str(hosp_id), {"providers": {}, "active": ""})
        tenant["invoice"] = {"on": on, "model": model, "source": source}
        self._write(data)

    def listing(self, hosp_id: int) -> list[dict[str, object]]:
        """For the screen: never a key, only its last four characters."""
        rows = []
        active = self._read().get(str(hosp_id), {}).get("active", "")
        for name in NAMES:
            saved = self.get(hosp_id, name)
            rows.append(
                {
                    "provider": name,
                    "model": saved.model if saved else "",
                    "baseUrl": saved.base_url if saved else "",
                    "hasKey": bool(saved and saved.key),
                    "keyHint": saved.key[-4:] if saved and len(saved.key) >= 12 else "",
                    "saved": saved is not None,
                    "active": name == active,
                }
            )
        return rows
