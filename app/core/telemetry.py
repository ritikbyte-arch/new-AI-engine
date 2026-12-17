"""OpenTelemetry: how long turns take, how they end and what they cost.

Off until HISAI_OTEL_ENDPOINT names the hospital's collector. Only fixed labels and numbers are recorded:
never message text, replies, user ids or anything from a record.
"""

from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from typing import Any

from opentelemetry.exporter.otlp.proto.http.metric_exporter import OTLPMetricExporter
from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
from opentelemetry.sdk.metrics import MeterProvider
from opentelemetry.sdk.metrics.export import MetricReader, PeriodicExportingMetricReader
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor, SimpleSpanProcessor, SpanExporter

from app.core.settings import Settings


class Telemetry:
    """Own providers, not the global ones: nothing else in the process can add text to what is sent."""

    def __init__(
        self,
        spans: SpanExporter | None = None,
        metrics: MetricReader | None = None,
        batch: bool = False,
    ) -> None:
        self.enabled = spans is not None or metrics is not None
        resource = Resource.create({"service.name": "his-ai"})
        self._traces = TracerProvider(resource=resource)
        if spans:
            self._traces.add_span_processor((BatchSpanProcessor if batch else SimpleSpanProcessor)(spans))
        self._meters = MeterProvider(resource=resource, metric_readers=[metrics] if metrics else [])
        self._tracer = self._traces.get_tracer("his_ai")
        meter = self._meters.get_meter("his_ai")
        self._turns = meter.create_counter("assistant.turns")
        self._duration = meter.create_histogram("assistant.turn.duration", unit="ms")
        self._tokens = meter.create_counter("assistant.tokens")

    @contextmanager
    def turn(self) -> Iterator[dict[str, Any]]:
        """Fill the dict while the turn runs; it is recorded when the turn ends."""
        facts: dict[str, Any] = {}
        # an exception's message can quote what the user typed, so only its class is kept
        with self._tracer.start_as_current_span(
            "assistant.turn", record_exception=False, set_status_on_exception=False
        ) as span:
            try:
                yield facts
            except BaseException as error:
                facts["error"] = type(error).__name__
                raise
            finally:
                span.set_attributes(facts)
                self._record(facts)

    def _record(self, facts: Mapping[str, Any]) -> None:
        labels = {k: facts[k] for k in ("scope", "provider", "error") if facts.get(k)}
        self._turns.add(1, labels)
        if "duration_ms" in facts:
            self._duration.record(facts["duration_ms"], labels)
        for kind in ("input", "output", "cached"):
            if facts.get(f"{kind}_tokens"):
                self._tokens.add(facts[f"{kind}_tokens"], {**labels, "kind": kind})

    def close(self) -> None:
        self._traces.shutdown()
        self._meters.shutdown()


def build(settings: Settings) -> Telemetry:
    base = (settings.otel_endpoint or "").rstrip("/")
    if not base:
        return Telemetry()
    return Telemetry(
        OTLPSpanExporter(endpoint=f"{base}/v1/traces", timeout=5),
        PeriodicExportingMetricReader(OTLPMetricExporter(endpoint=f"{base}/v1/metrics", timeout=5)),
        batch=True,
    )
