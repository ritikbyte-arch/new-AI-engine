"""Reading an invoice picture with a vision model on the hospital's own server, and the test server that stands in for it."""

import hashlib
import json
import tempfile
import threading
from collections.abc import Iterator
from http.server import ThreadingHTTPServer
from pathlib import Path

import httpx
import pytest
from sqlalchemy import select

from app.agents import invoice_vision as iv
from app.orchestration.orchestrator import Orchestrator
from app.persistence.audit import AuditRow
from app.providers.check import check_reader
from app.providers.store import BadProvider, Chosen, ProviderStore
from tests.conftest import identity
from tests.test_invoice import PHARMA, PHOTO, RECEIVER
from training import patram_serve

KEY = "vision-key-not-real-0000"
PICTURE = b"\xff\xd8\xff\xe0 a made-up picture"
BILL = {"vendor_name": "NARMADA TRADING", "invoice_no": "PC01", "grand_total": 118,
        "table": {"columns": ["Item", "Qty", "Batch", "Rate", "GST%"], "rows": [["PYLOFLUSH CAPS", 10, "<illegible></illegible>", "10.00", "18"]]}}


class Reader:
    def __init__(self) -> None:
        self.pieces: list[str] = [json.dumps(BILL)]
        self.fail = False
        self.asked: list[tuple[bytes, str, int]] = []

    def __call__(self, picture: bytes, prompt: str, most: int) -> Iterator[str]:
        self.asked.append((picture, prompt, most))
        yield from self.pieces
        if self.fail:
            raise RuntimeError("CUDA out of memory: secret bill text")


@pytest.fixture
def server() -> Iterator[tuple[str, Reader]]:
    reader = Reader()
    running = ThreadingHTTPServer(("127.0.0.1", 0), patram_serve.gate(KEY, reader))
    threading.Thread(target=running.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{running.server_address[1]}/v1", reader
    running.shutdown()


async def read(url: str, key: str = KEY) -> iv.Invoice:
    async with httpx.AsyncClient() as http:
        return await iv.read_picture(http, url, key, "patram", PICTURE, "image/jpeg")


async def test_a_picture_becomes_an_invoice_of_text_values(server: tuple[str, Reader]) -> None:
    url, reader = server
    reader.pieces = ["```json\n", json.dumps(BILL)[:40], json.dumps(BILL)[40:], "\n```"]
    bill = await read(url)
    assert (bill.vendor_name, bill.grand_total, bill.lines[0].qty) == ("NARMADA TRADING", "118", "10")
    assert bill.lines[0].unreadable == ["batch"]
    assert reader.asked[0][0] == PICTURE


async def test_a_wrong_key_reads_nothing(server: tuple[str, Reader]) -> None:
    with pytest.raises(iv.VisionFailed):
        await read(server[0], "another-key")
    assert server[1].asked == []


async def test_a_failure_on_the_way_is_never_a_shorter_bill(server: tuple[str, Reader], capsys: pytest.CaptureFixture[str]) -> None:
    server[1].fail = True
    with pytest.raises(iv.VisionFailed, match="error"):
        await read(server[0])
    assert "secret" not in capsys.readouterr().out


@pytest.mark.parametrize("answer", ["", "I cannot read this.", "[1, 2]", '{"vendor_name": "A"', "{'a': 1}", '{"vendor_name": "A"}', '{"table": {"columns": "x", "rows": []}}'])
def test_an_answer_that_is_not_one_json_object_is_refused(answer: str) -> None:
    with pytest.raises(iv.VisionFailed):
        iv.parse(answer)


def test_strange_values_become_empty_not_a_crash() -> None:
    bill = iv.parse('{"invoice_no": null, "vendor_name": {"a": 1}, "buyer_name": "M/s CITY", "table": {"columns": ["Item", 5], "rows": ["x", ["ABC TAB", [1]], null]}}')
    assert (bill.invoice_no, bill.vendor_name, bill.buyer_name, [line.name for line in bill.lines]) == ("", "", "CITY", ["ABC TAB"])


async def test_a_cut_answer_is_refused() -> None:
    said = {"choices": [{"delta": {"content": json.dumps(BILL)}, "finish_reason": "length"}]}
    transport = httpx.MockTransport(lambda _: httpx.Response(200, text=f"data: {json.dumps(said)}\n\ndata: [DONE]\n\n"))
    async with httpx.AsyncClient(transport=transport) as http:
        with pytest.raises(iv.VisionFailed, match="length"):
            await iv.read_picture(http, "http://localhost:1/v1", KEY, "patram", PICTURE, "image/jpeg")


@pytest.mark.parametrize("url", ["https://example.com/a.jpg", "file:///etc/passwd", "data:text/html;base64,AAAA"])
def test_the_test_server_never_fetches_an_address(url: str) -> None:
    body = {"messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": url}}]}]}
    with pytest.raises(ValueError):
        patram_serve.question(json.dumps(body).encode())


def test_a_changed_model_file_is_noticed() -> None:
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as name:
        path = Path(name) / "modeling.py"
        path.write_bytes(b"print('hi')\n")
        official = {"rfilename": "modeling.py", "blobId": hashlib.sha1(b"blob 12\0print('hi')\n").hexdigest()}
        assert patram_serve.checksum(path, official)
        path.write_bytes(b"print('no')\n")
        assert not patram_serve.checksum(path, official)


# ---------------------------------------------------------------- the administrator's choice and the chat turn

VISION_URL = "http://localhost:11520/v1"


@pytest.fixture
def store() -> Iterator[ProviderStore]:
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as name:
        yield ProviderStore(Path(name) / "providers.json", Path(name) / "store.key")


def test_the_picture_reader_needs_its_own_address_and_no_claude_key(store: ProviderStore) -> None:
    with pytest.raises(BadProvider, match="picture reader"):
        store.set_invoice(1, True, "", "vision")
    store.save(1, "vision", "patram", KEY, VISION_URL)
    store.set_invoice(1, True, "", "vision")
    assert store.invoice_source(1) == "vision"


@pytest.mark.parametrize("url", ["https://example.com/v1", "http://8.8.8.8/v1", "https://abc.trycloudflare.com/v1"])
def test_the_picture_reader_must_be_in_the_hospital(store: ProviderStore, url: str) -> None:
    with pytest.raises(BadProvider):
        store.save(1, "vision", "patram", KEY, url)


def test_the_picture_reader_can_never_become_the_chat_model(store: ProviderStore) -> None:
    store.save(1, "vision", "patram", KEY, VISION_URL)
    with pytest.raises(BadProvider, match="only reads pictures"):
        store.use(1, "vision")
    assert store.active(1) is None


def as_printed(bill: iv.Invoice) -> str:
    """What the model answers for this bill: its table with the usual headings."""
    names = {"name": "Item", "hsn": "HSN", "pack": "Pack", "qty": "Qty", "free": "Free", "batch": "Batch", "expiry": "Exp", "mrp": "MRP",
             "rate": "Rate", "disc_pct": "Dis%", "gst_pct": "GST%", "amount": "Amount"}
    rows = [[getattr(line, key) for key in names] for line in bill.lines]
    return json.dumps({**bill.model_dump(exclude={"lines", "unreadable"}), "table": {"columns": list(names.values()), "rows": rows}})


def choose_vision(engine: Orchestrator, url: str) -> None:
    engine.providers.save(1, "vision", "patram", KEY, url)
    engine.providers.set_invoice(1, True, "", "vision")


async def test_the_whole_turn_fills_the_screen_without_any_cloud_key(engine: Orchestrator, server: tuple[str, Reader]) -> None:
    server[1].pieces = [as_printed(PHARMA)]
    choose_vision(engine, server[0])
    engine.http = httpx.AsyncClient(transport=Split(engine.http), base_url=engine.http.base_url)
    reply = await engine.handle_invoice(identity(RECEIVER), PHOTO, "image/jpeg")
    assert [c.type for c in reply.commands] == ["navigate", "patch_fields"]
    async with engine.audit.session() as session:
        rows = list((await session.execute(select(AuditRow))).scalars())
    assert rows[-1].provider == "vision" and '"reader": "vision"' in rows[-1].detail and '"model": "patram"' in rows[-1].detail
    assert "NARMADA" not in rows[-1].detail


async def test_a_failed_reading_fills_nothing_and_asks_no_cloud_model(engine: Orchestrator, server: tuple[str, Reader]) -> None:
    server[1].fail = True
    choose_vision(engine, server[0])
    engine.providers.save(1, "anthropic", "claude-haiku-5-5", "sk-ant-test-0000000000", "")
    asked = Split(engine.http)
    engine.http = httpx.AsyncClient(transport=asked, base_url=asked.his.base_url)
    reply = await engine.handle_invoice(identity(RECEIVER), PHOTO, "image/jpeg")
    assert reply.commands == [] and reply.scope == "temporary_failure"
    assert not [host for host in asked.hosts if "anthropic" in host]


async def test_a_pdf_is_refused_not_sent_elsewhere(engine: Orchestrator, server: tuple[str, Reader]) -> None:
    choose_vision(engine, server[0])
    reply = await engine.handle_invoice(identity(RECEIVER), b"%PDF-1.7\n/Type /Page\n", "application/pdf")
    assert reply.commands == [] and "photo" in reply.text.lower() and server[1].asked == []


async def test_the_test_button_says_whether_the_reader_answers(server: tuple[str, Reader]) -> None:
    async with httpx.AsyncClient() as http:
        assert (await check_reader(http, Chosen("vision", "patram", KEY, server[0])))["ok"] is True
        assert (await check_reader(http, Chosen("vision", "patram", "wrong-key", server[0])))["ok"] is False
        assert (await check_reader(http, Chosen("vision", "another", KEY, server[0])))["ok"] is False
        assert (await check_reader(http, Chosen("vision", "patram", KEY, "http://127.0.0.1:9/v1")))["ok"] is False


class Split(httpx.AsyncBaseTransport):
    """The made-up HIS answers its own calls; the picture reader on 127.0.0.1 is really called."""

    def __init__(self, his: httpx.AsyncClient) -> None:
        self.his, self.real, self.hosts = his, httpx.AsyncHTTPTransport(), list[str]()

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        self.hosts.append(request.url.host)
        if request.url.path.endswith("/chat/completions"):
            return await self.real.handle_async_request(request)
        return await self.his._transport.handle_async_request(request)


def test_a_forgotten_closing_bracket_does_not_lose_the_bill() -> None:
    """Really answered for a made-up bill: the table's last "]" was missing."""
    bill = iv.parse('{"vendor_name": "A ] } B", "table": {"columns": ["Item", "Qty"], "rows": [["ABC TAB", "5"], ["XYZ \\"CAP\\"", "2"]}, "grand_total": "9.00"}')
    assert (bill.vendor_name, [line.name for line in bill.lines], bill.grand_total) == ("A ] } B", ["ABC TAB", 'XYZ "CAP"'], "9.00")


@pytest.mark.parametrize("answer", ['{"table": {"columns": ["Item"], "rows": [["ABC TAB"', '{"table": {"columns": ["Item"], "rows": [["ABC" "TAB"]]}}'])
def test_an_answer_that_is_cut_or_broken_otherwise_still_fails(answer: str) -> None:
    with pytest.raises(iv.VisionFailed):
        iv.parse(answer)
