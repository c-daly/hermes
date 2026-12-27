"""Transport ordering, ambiguous acknowledgements and bounded shutdown."""

import asyncio
import json
import re
from datetime import UTC, datetime
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from redis.exceptions import ConnectionError

from hermes.experience_delivery import (
    DeliveryQueue,
    ExperienceProducer,
    TurnIdentity,
    normalize_conversation_id,
)
from hermes.extraction_outcomes import (
    capture_extraction_failures,
    record_extraction_failure,
)


def event(turn, stage):
    return turn.envelope(
        stage, "observation", "user", {"text": stage}, occurred_at=datetime.now(UTC)
    )


@pytest.mark.parametrize(
    "metadata, expected",
    [
        ({"conversation_id": " first ", "session_id": "second"}, "first"),
        ({"conversation_id": "  ", "session_id": " second "}, "second"),
        ({"conversation_id": 123, "session_id": "second"}, "second"),
        ({"conversation_id": "", "session_id": {}}, "request"),
        ({}, "request"),
    ],
)
def test_conversation_id_normalization(metadata, expected):
    assert normalize_conversation_id(metadata, "request") == expected


def test_stable_logical_ids_and_sortable_generations():
    turn = TurnIdentity.create("req-1", {"conversation_id": "c1"}, 100)
    same = TurnIdentity.create("req-1", {"conversation_id": "c1"}, 101)
    different = TurnIdentity.create("req-1", {"conversation_id": "c2"}, 100)
    later = TurnIdentity.create("req-2", {"conversation_id": "c1"}, 101)
    assert turn.event_id("user") == same.event_id("user")
    assert turn.event_id("user") != turn.event_id("assistant")
    assert turn.event_id("user") != different.event_id("user")
    assert turn.event_id("user") != later.event_id("user")
    assert re.fullmatch(r"\d{20}:[0-9a-f]{64}:00", turn.generation("user"))
    assert (
        turn.generation("user")
        < turn.generation("assistant")
        < later.generation("user")
    )


@pytest.mark.asyncio
async def test_retries_exact_envelope_after_lost_acknowledgement_and_keeps_fifo():
    wire = []
    attempts = 0

    async def send(serialized):
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise ConnectionError("not accepted")
        wire.append(serialized)
        if attempts == 2:
            raise ConnectionError("Redis accepted but acknowledgement lost")
        return len(wire)

    queue = DeliveryQueue(send, retry_delay=0.001, max_retry_delay=0.002)
    queue.start()
    turn = TurnIdentity.create("req", {"conversation_id": "c1"})
    first = event(turn, "first")
    second = event(turn, "second")
    assert queue.submit(first)
    assert queue.submit(second)
    assert await queue.close(timeout=1) == []
    assert wire[0] == wire[1] == first.serialize()
    assert wire[2] == second.serialize()
    assert [json.loads(item)["event_id"] for item in wire] == [
        first.event_id,
        first.event_id,
        second.event_id,
    ]


@pytest.mark.asyncio
async def test_bounded_shutdown_surfaces_all_unacknowledged_ids(monkeypatch):
    log_error = Mock()
    monkeypatch.setattr("hermes.experience_delivery.logger.error", log_error)
    started = asyncio.Event()

    async def unavailable(serialized):
        started.set()
        await asyncio.Future()

    queue = DeliveryQueue(unavailable, send_timeout=10)
    queue.start()
    turn = TurnIdentity.create("req", {})
    events = [event(turn, "first"), event(turn, "second")]
    assert all(queue.submit(item) for item in events)
    await started.wait()
    unresolved = await asyncio.wait_for(queue.close(timeout=0.01), timeout=0.2)
    assert unresolved == [item.event_id for item in events]
    log_error.assert_called_once_with(
        "Unacknowledged experience deliveries at shutdown: %s", unresolved
    )
    assert not queue.submit(event(turn, "after-close"))


@pytest.mark.asyncio
async def test_parallel_extraction_outcomes_are_request_local():
    async def failing_child():
        await asyncio.sleep(0)
        record_extraction_failure("ner", "RuntimeError")

    async def build(fails):
        with capture_extraction_failures() as outcomes:
            if fails:
                await asyncio.gather(failing_child())
            else:
                await asyncio.sleep(0)
            return outcomes

    failed, clean = await asyncio.gather(build(True), build(False))
    assert failed == [{"stage": "ner", "error_type": "RuntimeError"}]
    assert clean == []


@pytest.mark.asyncio
async def test_pending_byte_budget_includes_inflight_until_acknowledged(monkeypatch):
    errors = Mock()
    monkeypatch.setattr("hermes.experience_delivery.logger.error", errors)
    turn = TurnIdentity.create("req", {})
    first = event(turn, "first 🐦")
    second = event(turn, "later")
    first_size = len(first.serialize().encode("utf-8"))
    release = asyncio.Event()
    started = asyncio.Event()
    sent = []

    async def send(serialized):
        sent.append(serialized)
        started.set()
        await release.wait()
        return 1

    queue = DeliveryQueue(send, max_pending_bytes=first_size)
    queue.start()
    try:
        assert queue.submit(first)
        await started.wait()
        assert queue.pending_bytes == first_size
        assert queue.submit(first)  # Already pending; bytes are not counted twice.
        assert queue.pending_bytes == first_size
        assert not queue.submit(second)
        assert errors.call_args.args[1] == second.event_id
        assert queue.pending_bytes == first_size
        release.set()
        await asyncio.wait_for(queue.join(), timeout=1)
        assert queue.pending_bytes == 0
        assert queue.submit(second)
        await asyncio.wait_for(queue.join(), timeout=1)
        assert queue.pending_bytes == 0
        assert sent == [first.serialize(), second.serialize()]
    finally:
        release.set()
        assert not await queue.close(timeout=1)


def test_producer_capacity_limits_can_be_configured(monkeypatch):
    monkeypatch.setenv("HERMES_EXPERIENCE_MAX_PENDING_BYTES", "4096")
    monkeypatch.setenv("HERMES_EXPERIENCE_MAX_EXTRACTIONS", "2")
    producer = ExperienceProducer(SimpleNamespace(send=Mock()), Mock())
    assert producer.delivery._max_pending_bytes == 4096
    assert producer._max_extractions == 2
