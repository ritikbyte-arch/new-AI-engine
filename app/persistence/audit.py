"""Audit and usage rows. Only masked text is ever stored."""

import asyncio
import json
import math
from collections import Counter
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any

from sqlalchemy import DateTime, Integer, String, Text, delete, func, select
from sqlalchemy.ext.asyncio import AsyncEngine, async_sessionmaker, create_async_engine
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column

from app.privacy.masking import redact


class Base(DeclarativeBase):
    pass


class AuditRow(Base):
    __tablename__ = "ai_audit"
    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=lambda: datetime.now(UTC))
    correlation_id: Mapped[str] = mapped_column(String(64), index=True)
    hosp_id: Mapped[int] = mapped_column(Integer, index=True)
    user_id: Mapped[int] = mapped_column(Integer)
    event: Mapped[str] = mapped_column(String(32))
    detail: Mapped[str] = mapped_column(Text, default="")
    provider: Mapped[str] = mapped_column(String(64), default="")
    input_tokens: Mapped[int] = mapped_column(Integer, default=0)
    output_tokens: Mapped[int] = mapped_column(Integer, default=0)
    cached_tokens: Mapped[int] = mapped_column(Integer, default=0)
    duration_ms: Mapped[int] = mapped_column(Integer, default=0)


class Audit:
    def __init__(self, url: str, keep_days: int = 90) -> None:
        self.keep_days = keep_days
        self.purged_on: date | None = None
        if url.startswith("sqlite") and ":memory:" not in url:
            Path(url.split("///", 1)[1]).parent.mkdir(parents=True, exist_ok=True)
        self.engine: AsyncEngine = create_async_engine(url)
        self.session = async_sessionmaker(self.engine, expire_on_commit=False)
        self._writing = asyncio.Lock()  # SQLite takes one writer; queue here instead of failing there

    async def start(self) -> None:
        async with self.engine.begin() as connection:
            await connection.run_sync(Base.metadata.create_all)
            if connection.dialect.name == "sqlite":
                await connection.exec_driver_sql("PRAGMA journal_mode=WAL")  # readers do not block writers
        await self.purge()

    async def purge(self) -> None:
        """Rows are kept for the hospital's retention period only (owner 2026-12-16: 90 days)."""
        today = datetime.now(UTC)
        async with self._writing, self.session() as session:
            await session.execute(delete(AuditRow).where(AuditRow.at < today - timedelta(days=self.keep_days)))
            await session.commit()
        self.purged_on = today.date()

    async def write(self, **row: object) -> None:
        row["detail"] = redact(str(row.get("detail", "")))[:4000]
        async with self._writing, self.session() as session:
            session.add(AuditRow(**row))
            await session.commit()
        if self.purged_on != datetime.now(UTC).date():  # once a day, without a scheduler
            await self.purge()

    async def usage(self, hosp_id: int) -> list[dict[str, object]]:
        query = (
            select(
                AuditRow.provider,
                func.count(),
                func.sum(AuditRow.input_tokens),
                func.sum(AuditRow.output_tokens),
                func.sum(AuditRow.cached_tokens),
                func.avg(AuditRow.duration_ms),
            )
            .where(AuditRow.hosp_id == hosp_id, AuditRow.event == "turn")
            .group_by(AuditRow.provider)
        )
        async with self.session() as session:
            rows = (await session.execute(query)).all()
        keys = ("provider", "turns", "inputTokens", "outputTokens", "cachedTokens", "avgMs")
        return [dict(zip(keys, r, strict=True)) for r in rows]

    async def overview(self, hosp_id: int, days: int = 7) -> dict[str, Any]:
        """What an administrator reviews each week. Every stored text is already masked."""
        since = datetime.now(UTC) - timedelta(days=days)
        query = (
            select(AuditRow)
            .where(AuditRow.hosp_id == hosp_id, AuditRow.at >= since)
            .order_by(AuditRow.id.desc())
            .limit(5000)
        )
        async with self.session() as session:
            rows = list((await session.execute(query)).scalars())
        turns = [r for r in rows if r.event == "turn"]
        times = sorted(r.duration_ms for r in turns)

        def percentile(share: float) -> int:
            return times[max(0, math.ceil(share * len(times)) - 1)] if times else 0

        details = [(r, _json(r.detail)) for r in turns]
        ratings = [_json(r.detail) for r in rows if r.event == "feedback"]
        tools = Counter(t for _, d in details for t in d.get("tools", []))
        users = Counter(r.user_id for r in turns)
        return {
            "days": days,
            "turns": len(turns),
            "users": len(users),
            "errors": sum(r.event == "error" for r in rows),
            "inputTokens": sum(r.input_tokens for r in turns),
            "outputTokens": sum(r.output_tokens for r in turns),
            "p50Ms": percentile(0.5),
            "p95Ms": percentile(0.95),
            "tools": [{"name": n, "count": c} for n, c in tools.most_common(12)],
            "topUsers": [{"userId": u, "turns": c} for u, c in users.most_common(8)],
            "feedback": {
                "up": sum(f.get("rating") == "up" for f in ratings),
                "down": sum(f.get("rating") == "down" for f in ratings),
                "recent": ratings[:10],
            },
            "recent": [
                {
                    "at": r.at.isoformat(),
                    "userId": r.user_id,
                    "question": str(d.get("user", ""))[:200],
                    "reply": str(d.get("reply", ""))[:200],
                    "tools": d.get("tools", []),
                    "scope": d.get("scope", ""),
                    "ms": r.duration_ms,
                }
                for r, d in details[:25]
            ],
        }


def _json(text: str) -> dict[str, Any]:
    """A detail cut at the column limit is no longer valid JSON; it is then left out."""
    try:
        value = json.loads(text)
    except ValueError:
        return {}
    return value if isinstance(value, dict) else {}
