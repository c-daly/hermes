"""Producer-local evidence, bounded capture, cursors and access control."""

import asyncio
from datetime import UTC, datetime
from types import SimpleNamespace

import httpx
import pytest
from opentelemetry.trace import NonRecordingSpan, SpanContext, TraceFlags, use_span
from redis.exceptions import ConnectionError

from hermes import main
from hermes.cognitive_inspection import CognitiveInspection, DeliveryIdentity
from hermes.experience_delivery import DeliveryQueue, TurnIdentity


def observation(request_id, *, conversation_id="conversation"):
    turn = TurnIdentity.create(request_id, {"conversation_id": conversation_id})
    return turn.envelope(
        "user-observation",
        "observation",
        "user",
        {"text": "input"},
        occurred_at=datetime.now(UTC),
    )


@pytest.mark.asyncio
async def test_producer_records_actual_retry_ack_and_shutdown():
    capture = CognitiveInspection()
    first = observation("first")
    second = observation("second")
    calls = 0
    blocked = asyncio.Event()

    async def send(_serialized):
        nonlocal calls
        calls += 1
        if calls == 1:
            raise ConnectionError("private error detail")
        if calls == 2:
            return 1
        blocked.set()
        await asyncio.Future()

    queue = DeliveryQueue(
        send, retry_delay=0.001, max_retry_delay=0.002, inspection=capture
    )
    queue.start()
    try:
        assert queue.submit(first)
        assert queue.submit(first)
        assert queue.submit(second)
        await asyncio.wait_for(blocked.wait(), 1)
        assert await queue.close(0.001) == [second.event_id]
        first_records = capture.timeline(
            conversation_id="conversation", request_id="first", cursor=None, limit=20
        ).records
        assert [record.outcome for record in first_records] == [
            "queued",
            "already_pending",
            "retry",
            "redis_acknowledged",
        ]
        retry, ack = first_records[-2:]
        assert retry.reason == "ConnectionError"
        assert retry.correlation.attempt == 1
        assert ack.correlation.attempt == 2
        assert ack.correlation.event_id == first.event_id
        assert ack.correlation.occurred_at.isoformat() == first.occurred_at
        assert ack.correlation.observed_at >= retry.correlation.observed_at
        assert ack.detail.queue_event_id == first.id
        assert ack.correlation.life_id is None
        assert ack.correlation.sequence is None
        second_records = capture.timeline(
            conversation_id="conversation", request_id="second", cursor=None, limit=20
        ).records
        assert [record.outcome for record in second_records] == [
            "queued",
            "shutdown_unacknowledged",
        ]
    finally:
        if queue._task is not None and not queue._task.done():
            await queue.close(0.001)


def test_snapshot_cursor_is_scope_bound_and_reports_eviction():
    capture = CognitiveInspection(max_records=3)
    for name in ("first", "second", "third"):
        capture.capture_delivery(
            DeliveryIdentity.from_envelope(observation(name)), "queued"
        )
    page = capture.timeline(
        conversation_id="conversation", request_id=None, cursor=None, limit=1
    )
    assert page.next_cursor
    assert page.records[0].correlation.request_id == "first"
    capture.capture_delivery(
        DeliveryIdentity.from_envelope(observation("fourth")), "queued"
    )
    # The new row is outside the previous snapshot even after its first row was evicted.
    remaining = capture.timeline(
        conversation_id="conversation",
        request_id=None,
        cursor=page.next_cursor,
        limit=20,
    )
    assert remaining.availability == "partial"
    assert [record.correlation.request_id for record in remaining.records] == [
        "second",
        "third",
    ]
    assert remaining.next_cursor is None
    assert capture.event(page.records[0].record_id) is None
    with pytest.raises(ValueError):
        capture.timeline(
            conversation_id="other", request_id=None, cursor=page.next_cursor, limit=20
        )
    with pytest.raises(ValueError):
        CognitiveInspection().timeline(
            conversation_id="conversation",
            request_id=None,
            cursor=page.next_cursor,
            limit=20,
        )


def test_oversized_provider_content_leaves_explicit_partial_record():
    capture = CognitiveInspection(max_bytes=4096, max_record_bytes=2048)
    turn = TurnIdentity.create("req", {})
    context = turn.envelope(
        "provider-context",
        "context",
        "system",
        {"context_status": "hit", "context_generation": "one"},
        occurred_at=datetime.now(UTC),
    )
    capture.capture_context(
        context, {"messages": [{"role": "user", "content": "x" * 10000}]}
    )
    page = capture.timeline(
        conversation_id=None, request_id=None, cursor=None, limit=10
    )
    (record,) = page.records
    assert record.availability == "partial"
    assert record.detail.generation == "one"
    assert capture.event(record.record_id).detail.prepared_input is None
    assert "limit" in record.reason


def test_correlation_retains_the_originating_trace_context():
    span = NonRecordingSpan(
        SpanContext(
            trace_id=123, span_id=456, is_remote=False, trace_flags=TraceFlags.SAMPLED
        )
    )
    with use_span(span):
        identity = DeliveryIdentity.from_envelope(observation("trace request"))
    capture = CognitiveInspection()
    capture.capture_delivery(identity, "redis_acknowledged", attempt=1)
    (record,) = capture.timeline(
        conversation_id=None, request_id=None, cursor=None, limit=10
    ).records
    assert record.correlation.trace_id == f"{123:032x}"
    assert record.correlation.span_id == f"{456:016x}"


@pytest.mark.asyncio
@pytest.mark.parametrize("token_variable", ("HERMES_API_KEY", "HERMES_API_TOKEN"))
async def test_authenticated_read_routes_without_sophia(monkeypatch, token_variable):
    capture = CognitiveInspection()
    capture.capture_delivery(
        DeliveryIdentity.from_envelope(observation("request")),
        "rejected",
        reason="queue unavailable",
    )
    monkeypatch.delenv("HERMES_API_KEY", raising=False)
    monkeypatch.delenv("HERMES_API_TOKEN", raising=False)
    monkeypatch.setenv(token_variable, "local-inspection-secret")
    monkeypatch.setattr(
        main.app.state,
        "experience_producer",
        SimpleNamespace(inspection=capture),
        raising=False,
    )
    path = "/diagnostics/cognition/timeline"
    auth = {"Authorization": "Bearer local-inspection-secret"}
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=main.app), base_url="http://test"
    ) as client:
        assert (await client.get(path)).status_code == 401
        assert (
            await client.get(path, headers={"Authorization": "Bearer wrong"})
        ).status_code == 403
        response = await client.get(
            path,
            params={"request_id": "request", "conversation_id": "conversation"},
            headers=auth,
        )
        assert response.status_code == 200
        (record,) = response.json()["records"]
        assert record["outcome"] == "rejected"
        assert record["reason"] == "queue unavailable"
        event_path = f"/diagnostics/cognition/events/{record['record_id']}"
        assert (await client.get(event_path, headers=auth)).json() == record
        assert (await client.get(event_path)).status_code == 401
        assert (
            await client.get(path, params={"life_id": "sophia"}, headers=auth)
        ).status_code == 422
        assert (
            await client.get(path, params={"after_sequence": 1}, headers=auth)
        ).status_code == 422
        assert (
            await client.get(path, params={"cursor": "bad"}, headers=auth)
        ).status_code == 422
        monkeypatch.setattr(main.app.state, "experience_producer", None)
        assert (await client.get(path, headers=auth)).json()[
            "availability"
        ] == "unavailable"
        assert (await client.get(event_path, headers=auth)).status_code == 503
