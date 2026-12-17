"""Monitoring says how a turn went, never what was said or by whom."""

from opentelemetry.sdk.metrics.export import InMemoryMetricReader
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from app.core import telemetry
from app.core.settings import Settings
from app.orchestration.orchestrator import Orchestrator, Request
from tests.conftest import Script, identity

SECRET = "mera vendor Zxqv Traders 9876543210 dikhao"


def test_nothing_is_sent_without_a_collector_address() -> None:
    assert telemetry.build(Settings(_env_file=None)).enabled is False


async def test_a_turn_is_timed_and_counted_without_its_words(engine: Orchestrator, script: Script) -> None:
    spans, metrics = InMemorySpanExporter(), InMemoryMetricReader()
    engine.telemetry = telemetry.Telemetry(spans, metrics)
    script.steps = ["Zxqv ka jawab."]

    await engine.handle(identity(), Request(SECRET, route="vendor-master/secret-77"))

    (span,) = spans.get_finished_spans()
    assert span.name == "assistant.turn" and span.attributes is not None
    assert span.attributes["scope"] == "supported" and span.attributes["screen"] == "vendor-master"
    data = metrics.get_metrics_data()
    assert data is not None
    names = {m.name for r in data.resource_metrics for s in r.scope_metrics for m in s.metrics}
    assert {"assistant.turns", "assistant.turn.duration", "assistant.tokens"} <= names
    sent = str(span.attributes) + str(span.events) + data.to_json()
    assert not any(word in sent for word in ("Zxqv", "9876543210", "secret-77", "jawab", "token_"))


async def test_a_failed_turn_reports_only_the_kind_of_error(engine: Orchestrator) -> None:
    spans = InMemorySpanExporter()
    engine.telemetry = telemetry.Telemetry(spans, InMemoryMetricReader())

    def broken(_hosp: int) -> None:
        raise TimeoutError("Zxqv patient 9876543210")

    engine.model_factory = broken  # type: ignore[assignment]

    await engine.handle(identity(), Request(SECRET))

    (span,) = spans.get_finished_spans()
    assert span.attributes is not None and span.attributes["error"] == "TimeoutError"
    assert "Zxqv" not in str(span.attributes) + str(span.events) + str(span.status.description)


async def test_a_broken_collector_never_breaks_the_chat(engine: Orchestrator, script: Script) -> None:
    class Down(InMemorySpanExporter):
        def export(self, spans):  # type: ignore[no-untyped-def]
            raise ConnectionError("collector is down")

    engine.telemetry = telemetry.Telemetry(Down(), InMemoryMetricReader())
    script.steps = ["Theek hai."]

    reply = await engine.handle(identity(), Request("hello"))

    assert reply.scope == "supported"
