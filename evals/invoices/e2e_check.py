"""Real photos through the real reader, checks and fill, with a fake HIS and a throwaway provider store.
Your AI Admin settings are only read (the key is copied in memory, never printed) and never changed.

    uv run --no-sync python -m evals.invoices.e2e_check [file in samples/ ...]
"""

import asyncio
import json
import sys
import tempfile
from pathlib import Path

from app.agents import invoice_reader as ir
from app.core.settings import Settings, get_settings
from app.orchestration.invoice_turn import read_with_saved_key
from app.orchestration.orchestrator import Orchestrator
from app.orchestration.state import MemoryStore
from app.persistence.audit import Audit
from app.providers.store import ProviderStore
from tests.conftest import identity
from tests.fake_his import FakeHis

HERE = Path(__file__).parent


async def main() -> None:
    real = get_settings()
    chosen = ProviderStore(real.provider_store_file, real.provider_store_key_file).get(1, "anthropic")
    if not chosen or not chosen.key:
        raise SystemExit("No Anthropic key saved in AI Admin.")
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
        store = ProviderStore(Path(folder) / "p.json", Path(folder) / "k.key")
        store.save(1, "anthropic", chosen.model, chosen.key, "")
        store.set_invoice(1, True, "claude-sonnet-5-6")
        his = FakeHis()
        audit = Audit("sqlite+aiosqlite:///:memory:")
        await audit.start()
        http = his.client()
        engine = Orchestrator(Settings(_env_file=None), MemoryStore(), audit, http, providers=store)
        async def reader(hosp: int, data: bytes, media: str) -> ir.Invoice:
            invoice = await read_with_saved_key(engine, hosp, data, media)
            print("   RAW:", invoice.vendor_name, "|", invoice.invoice_no, "|", invoice.invoice_date, "|",
                  [x.name for x in invoice.lines], "|", invoice.grand_total)
            return invoice

        engine.invoice_reader = reader
        who = identity(frozenset({"stockReceiving.create"}))
        names = sys.argv[1:] or ["sri_balaji.jpg", "pharma_trading.jpg", "rajput.jpg"]  # file names in samples/
        for name in names:
            data = (HERE / "samples" / name).read_bytes()
            reply = await engine.handle_invoice(who, data, ir.media_type(data))
            print(f"\n=== {name}  scope={reply.scope}")
            print(reply.text)
            patch = next((c for c in reply.commands if c.type == "patch_fields"), None)
            if patch:
                print("   vendor/invoice/date:", patch.values["vendorId"], patch.values["invoiceNo"], patch.values["invoiceDate"])
                for item in json.loads(patch.values["items"]):
                    print("   ", {k: v for k, v in item.items() if k not in ("itemId", "name")})
        await http.aclose()
        await audit.engine.dispose()


asyncio.run(main())
