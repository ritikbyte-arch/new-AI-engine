"""The HIS to AI server link with certificates: a real TLS server, not a setting on paper."""

import socket
import ssl
import tempfile
import threading
import time
from collections.abc import Iterator
from pathlib import Path

import httpx
import pytest
import uvicorn

from scripts.dev_certs import make


async def app(scope, receive, send):  # type: ignore[no-untyped-def]
    await send({"type": "http.response.start", "status": 200, "headers": []})
    await send({"type": "http.response.body", "body": b"ok"})


@pytest.fixture(scope="module")
def server() -> Iterator[tuple[str, Path]]:
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
        certs = Path(folder)
        make(certs)
        with socket.socket() as probe:
            probe.bind(("127.0.0.1", 0))
            port = probe.getsockname()[1]
        config = uvicorn.Config(
            app, host="127.0.0.1", port=port, log_level="critical", lifespan="off",
            ssl_certfile=str(certs / "ai.pem"), ssl_keyfile=str(certs / "ai.key"),
            ssl_ca_certs=str(certs / "ca.pem"), ssl_cert_reqs=ssl.CERT_REQUIRED,
        )
        running = uvicorn.Server(config)
        thread = threading.Thread(target=running.run, daemon=True)
        thread.start()
        deadline = time.monotonic() + 10
        while not running.started and time.monotonic() < deadline:
            time.sleep(0.05)
        assert running.started
        yield f"https://127.0.0.1:{port}/", certs
        running.should_exit = True
        thread.join(5)


def client(certs: Path, name: str | None, ca: str = "ca.pem") -> httpx.Client:
    context = ssl.create_default_context(cafile=str(certs / ca))
    if name:
        context.load_cert_chain(certs / f"{name}.pem", certs / f"{name}.key")
    return httpx.Client(verify=context, timeout=5)


def test_a_caller_with_the_hospitals_certificate_is_served(server: tuple[str, Path]) -> None:
    url, certs = server
    with client(certs, "his") as http:
        assert http.get(url).text == "ok"


def test_a_caller_without_a_certificate_is_refused(server: tuple[str, Path]) -> None:
    url, certs = server
    with client(certs, None) as http, pytest.raises(httpx.HTTPError):
        http.get(url)


def test_a_certificate_from_another_authority_is_refused(server: tuple[str, Path]) -> None:
    url, certs = server
    other = certs / "other"
    make(other)
    context = ssl.create_default_context(cafile=str(certs / "ca.pem"))
    context.load_cert_chain(other / "his.pem", other / "his.key")
    with httpx.Client(verify=context, timeout=5) as http, pytest.raises(httpx.HTTPError):
        http.get(url)
