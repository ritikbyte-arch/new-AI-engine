"""Client for the HIS connector. Every call carries the user's delegated token; HIS re-checks rights."""

import time
from typing import Any

import httpx
from tenacity import AsyncRetrying, retry_if_exception_type, stop_after_attempt, wait_fixed

from app.core.settings import Settings


class HisError(Exception):
    def __init__(self, message: str, status: int = 0) -> None:
        super().__init__(message)
        self.message = message
        self.status = status


class HisDenied(HisError):
    """HIS refused this user (401/403)."""


class HisRejected(HisError):
    """HIS understood the request and refused the data (400/404/409)."""


class HisUnavailable(HisError):
    """HIS could not be reached or failed: never report this as 'not found'."""


class CircuitBreaker:
    def __init__(self, threshold: int = 5, cooldown: float = 20.0) -> None:
        self.threshold, self.cooldown = threshold, cooldown
        self.failures, self.open_until = 0, 0.0

    def check(self) -> None:
        if time.monotonic() < self.open_until:
            raise HisUnavailable("HIS is not responding")

    def record(self, ok: bool) -> None:
        self.failures = 0 if ok else self.failures + 1
        if self.failures >= self.threshold:
            self.open_until, self.failures = time.monotonic() + self.cooldown, 0


def build_http(settings: Settings) -> httpx.AsyncClient:
    verify: Any = settings.his_ca_file or True
    cert = None
    if settings.his_client_cert and settings.his_client_key:
        cert = (settings.his_client_cert, settings.his_client_key)
    return httpx.AsyncClient(
        base_url=settings.his_base_url,
        timeout=settings.his_timeout_seconds,
        verify=verify,
        cert=cert,
        follow_redirects=False,
    )


class HisClient:
    def __init__(self, http: httpx.AsyncClient, breaker: CircuitBreaker, token: str, correlation_id: str) -> None:
        self._http, self._breaker = http, breaker
        self._headers = {"Authorization": f"Bearer {token}", "X-Correlation-Id": correlation_id}

    async def _send(self, method: str, path: str, **kwargs: Any) -> Any:
        self._breaker.check()
        try:
            response = await self._http.request(method, path, headers=self._headers, **kwargs)
        except httpx.HTTPError as exc:
            self._breaker.record(False)
            raise HisUnavailable(type(exc).__name__) from exc
        self._breaker.record(response.status_code < 500)
        try:
            body = response.json()
        except ValueError:
            body = {}
        message = str(body.get("message") or f"HIS answered {response.status_code}")
        if response.status_code in (401, 403):
            raise HisDenied(message, response.status_code)
        if response.status_code >= 500:
            raise HisUnavailable(message, response.status_code)
        if response.status_code >= 400 or not body.get("result"):
            raise HisRejected(message, response.status_code)
        return body.get("data")

    async def get(self, path: str, **params: Any) -> Any:
        async for attempt in AsyncRetrying(
            retry=retry_if_exception_type(HisUnavailable),
            stop=stop_after_attempt(2),
            wait=wait_fixed(0.3),
            reraise=True,
        ):
            with attempt:
                return await self._send("GET", path, params=params)

    async def records(self, module: str) -> list[dict[str, Any]]:
        return list(await self.get(f"records/{module}") or [])

    async def datasets(self) -> list[dict[str, Any]]:
        return list(await self.get("reports/datasets") or [])

    async def report(self, query: dict[str, Any]) -> dict[str, Any]:
        return dict(await self._send("POST", "reports/query", json=query))

    async def branches(self) -> list[dict[str, Any]]:
        return list(await self.get("branches") or [])

    async def lookup(self, kind: str, parent_id: int = 0) -> list[dict[str, Any]]:
        """One dropdown list of a master screen (Item Master): id and name of each entry."""
        return list(await self.get(f"lookups/{kind}", parentId=parent_id) or [])

    async def places(self, level: str, parent_id: int = 0) -> list[dict[str, Any]]:
        return list(await self.get(f"places/{level}", parentId=parent_id) or [])

    async def order(self, payload: dict[str, Any]) -> dict[str, Any]:
        return dict(await self._send("POST", "purchase/draft", json=payload))

    async def opd_bill(self, payload: dict[str, Any]) -> dict[str, Any]:
        return dict(await self._send("POST", "opd/billDraft", json=payload))

    async def admission(self, payload: dict[str, Any]) -> dict[str, Any]:
        return dict(await self._send("POST", "ipd/admissionDraft", json=payload))

    async def receipt(self, payload: dict[str, Any]) -> dict[str, Any]:
        return dict(await self._send("POST", "purchase/receivingDraft", json=payload))

    async def requisition(self, payload: dict[str, Any]) -> dict[str, Any]:
        return dict(await self._send("POST", "purchase/requestDraft", json=payload))

    async def prepare(self, payload: dict[str, Any]) -> dict[str, Any]:
        # never retried: HIS owns idempotency and a retry could create a second card
        return dict(await self._send("POST", "actions/prepare", json=payload))
