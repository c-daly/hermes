"""Verify telemetry lifecycle and locally correlated Redis delivery spans."""

from contextlib import asynccontextmanager
from datetime import UTC, datetime
import asyncio

import pytest
from fastapi import FastAPI
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from hermes import experience_delivery, main
from hermes.experience_delivery import DeliveryQueue, TurnIdentity


@pytest.mark.asyncio
@pytest.mark.parametrize("fail", [False, True])
async def test_lifespan_flushes_after_services(monkeypatch, fail):
    events = []

    @asynccontextmanager
    async def service_lifespan(app):
        events.append("start")
        if fail:
            raise RuntimeError("startup failure")
        yield
        events.append("stop")

    monkeypatch.setattr(main, "_service_lifespan", service_lifespan)
    monkeypatch.setattr(main, "_OTEL_AVAILABLE", True)
    monkeypatch.setattr(
        main, "setup_service_telemetry", lambda name: events.append(name)
    )
    monkeypatch.setattr(main, "flush_telemetry", lambda: events.append("flush"))

    async def run():
        async with main.lifespan(FastAPI()):
            events.append("run")

    if fail:
        with pytest.raises(RuntimeError, match="startup failure"):
            await run()
        assert events == ["hermes", "start", "flush"]
    else:
        await run()
        assert events == ["hermes", "start", "run", "stop", "flush"]


@pytest.mark.asyncio
async def test_background_delivery_retains_request_trace(monkeypatch):
    exporter = InMemorySpanExporter()
    provider = TracerProvider(shutdown_on_exit=False)
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    tracer = provider.get_tracer("qualification")
    monkeypatch.setattr(experience_delivery, "tracer", tracer)
    sent = []

    async def send(serialized):
        sent.append(serialized)
        return 1

    queue = DeliveryQueue(send)
    queue.start()
    turn = TurnIdentity.create("request", {"conversation_id": "conversation"})
    envelope = turn.envelope(
        "user",
        "observation",
        "user",
        {"text": "private material"},
        occurred_at=datetime.now(UTC),
    )
    try:
        with tracer.start_as_current_span("request") as parent:
            assert queue.submit(envelope)
        await asyncio.wait_for(queue.join(), timeout=3)
    finally:
        await queue.close(timeout=1)
        provider.shutdown()

    assert sent == [envelope.serialize()]
    span = next(
        item
        for item in exporter.get_finished_spans()
        if item.name == "hermes.delivery.enqueue"
    )
    assert span.parent.span_id == parent.get_span_context().span_id
    assert span.attributes["logos.event_id"] == envelope.event_id
    assert span.attributes["logos.request_id"] == "request"
    assert "private material" not in str(span.attributes)
