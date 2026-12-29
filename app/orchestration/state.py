"""Dialogue state: active task, drafts, resolved references, short masked history."""

import asyncio
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any, Protocol
from weakref import WeakValueDictionary

from pydantic import BaseModel, Field

from app.forms.form import Choice, Draft


class RecordRef(BaseModel):
    module: str
    record_id: int
    name: str


class Order(BaseModel):
    """The purchase order last put on the screen, so a correction updates it."""

    draft_id: str
    version: int
    store_type: str
    vendor: str
    lines: list[str]


class Requisition(BaseModel):
    """The purchase request last put on the screen."""

    draft_id: str
    version: int
    store_type: str
    to_department: str
    lines: list[str]


class Receipt(BaseModel):
    """The goods received last put on the screen."""

    draft_id: str
    version: int
    vendor: str
    invoice_no: str
    lines: list[str]


class Registration(BaseModel):
    """A patient registration on screen. Only the draft's number: the patient's details are never kept."""

    draft_id: str
    version: int


class Bill(BaseModel):
    """The OPD bill on screen: doctor and services only, never the patient."""

    draft_id: str
    version: int
    doctor: str
    services: list[str]


class State(BaseModel):
    order: Order | None = None
    bill: Bill | None = None
    registration: Registration | None = None
    receipt: Receipt | None = None
    requisition: Requisition | None = None
    draft: Draft | None = None
    parked: list[Draft] = Field(default_factory=list)
    last_shown: list[RecordRef] = Field(default_factory=list)  # "iska" resolves to these
    selected: RecordRef | None = None
    choices: list[Choice] = Field(default_factory=list)
    history: list[tuple[str, str]] = Field(default_factory=list)  # (user, assistant), masked
    mask_table: dict[str, str] = Field(default_factory=dict)
    unacknowledged: list[str] = Field(default_factory=list)
    failed_commands: list[str] = Field(default_factory=list)
    hinglish: bool = False
    later: list[str] = Field(default_factory=list)  # the other tasks of a message with several, masked
    invoice_vendor: dict[str, str] = Field(default_factory=dict)  # the seller on the last bill HIS did not know
    # items of the last bill that Item Master lacks, by printed name: what the bill says, for the Item form
    invoice_items: dict[str, dict[str, str]] = Field(default_factory=dict)

    def park(self) -> None:
        if self.draft:
            self.parked = [*self.parked, self.draft][-3:]
            self.draft = None

    def remember(self, user: str, reply: str, keep: int = 6) -> None:
        self.history = [*self.history, (user[:600], reply[:600])][-keep:]


class Store(Protocol):
    async def load(self, key: str) -> State: ...
    async def save(self, key: str, state: State) -> None: ...
    async def add_usage(self, key: str, tokens: int) -> int: ...


class MemoryStore:
    def __init__(self) -> None:
        self.states: dict[str, str] = {}
        self.usage: dict[str, int] = {}

    async def load(self, key: str) -> State:
        raw = self.states.get(key)
        return State.model_validate_json(raw) if raw else State()

    async def save(self, key: str, state: State) -> None:
        self.states[key] = state.model_dump_json()

    async def add_usage(self, key: str, tokens: int) -> int:
        self.usage[key] = self.usage.get(key, 0) + tokens
        return self.usage[key]


class RedisStore:
    def __init__(self, client: Any, ttl: int) -> None:
        self.client, self.ttl = client, ttl

    async def load(self, key: str) -> State:
        raw = await self.client.get(f"hisai:state:{key}")
        return State.model_validate_json(raw) if raw else State()

    async def save(self, key: str, state: State) -> None:
        await self.client.set(f"hisai:state:{key}", state.model_dump_json(), ex=self.ttl)

    async def add_usage(self, key: str, tokens: int) -> int:
        name = f"hisai:usage:{key}"
        total = int(await self.client.incrby(name, tokens))
        await self.client.expire(name, 172800)
        return total


def redis_client(url: str) -> Any:
    """A full pool queues the caller for a few seconds; the default pool raises at once under load."""
    from redis.asyncio import BlockingConnectionPool, Redis

    pool = BlockingConnectionPool.from_url(url, max_connections=50, timeout=5, decode_responses=True)
    return Redis(connection_pool=pool)


class Locks:
    """One turn at a time per conversation (single AI server process)."""

    def __init__(self) -> None:
        # weak: a lock lives only while a turn holds or waits for it, so conversations do not pile up
        self._locks: WeakValueDictionary[str, asyncio.Lock] = WeakValueDictionary()

    def __len__(self) -> int:
        return len(self._locks)

    @asynccontextmanager
    async def hold(self, key: str) -> AsyncIterator[None]:
        lock = self._locks.get(key)
        if lock is None:
            lock = self._locks[key] = asyncio.Lock()
        async with lock:
            yield
