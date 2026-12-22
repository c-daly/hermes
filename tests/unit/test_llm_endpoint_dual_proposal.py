"""Qualify actual request, provider inputs, reply and extraction boundaries."""

import asyncio
import json
import threading
from datetime import datetime
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import httpx
import pytest

from hermes import main
from hermes.context_cache import ContextSnapshot
from hermes.experience_delivery import ExperienceProducer
from hermes.llm import LLMProviderError
from hermes.ner_provider import SpacyNERProvider

USER_TEXT = " \tTell me about birds 🐦\n "
REPLY = "\nRavens are  birds.\t café 🐦 "


def provider_response(text=REPLY):
    return {
        "id": "reply-1",
        "provider": "echo",
        "model": "test-model",
        "created": 1700000000,
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": text},
                "finish_reason": "stop",
            }
        ],
        "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
        "raw": {"provider_diagnostic": "actual"},
    }


def proposal_for(text, metadata, **kwargs):
    return {
        "proposal_id": "builder-generated",
        "source_service": "hermes",
        "raw_text": text,
        "proposed_nodes": [{"name": "bird"}],
        "proposed_edges": [],
        "metadata": {**metadata, "pipeline": {"duration_ms": 1}},
    }


@pytest.fixture
async def producer_fixture(monkeypatch):
    wire = []

    async def send(serialized):
        wire.append(json.loads(serialized))
        return len(wire)

    context = [
        {
            "name": "raven",
            "properties": {
                "source": "observation",
                "derivation": "observed",
                "confidence": 0.5,
            },
        }
    ]
    cache = SimpleNamespace(
        send=send,
        read_context=AsyncMock(
            return_value=ContextSnapshot(context, "prior-generation", "hit")
        ),
        close=AsyncMock(),
    )
    builder = SimpleNamespace(build=AsyncMock(side_effect=proposal_for))
    producer = ExperienceProducer(cache, builder)
    producer.start()
    monkeypatch.setattr(main.app.state, "experience_producer", producer, raising=False)
    generate = AsyncMock(return_value=provider_response())
    monkeypatch.setattr(main, "generate_llm_response", generate)
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=main.app), base_url="http://test"
    ) as client:
        yield client, producer, cache, builder, generate, wire
    assert not await producer.close(timeout=1)


async def drain(producer):
    await asyncio.wait_for(producer.finish_extractions(), timeout=1)
    await asyncio.wait_for(producer.delivery.join(), timeout=1)


@pytest.mark.asyncio
async def test_turn_preserves_distinct_material_and_proposal_correlations(
    producer_fixture,
):
    client, producer, cache, builder, generate, events = producer_fixture
    metadata = {"conversation_id": " c1 ", "session_id": "session", "scenario": "test"}
    request = {
        "messages": [
            {"role": "system", "content": "Instructions"},
            {"role": "user", "content": "Earlier turn"},
            {"role": "assistant", "content": "Prior reply"},
            {"role": "user", "content": USER_TEXT},
        ],
        "metadata": metadata,
        "experiment_tags": ["tag"],
        "provider": "echo",
        "model": "test-model",
        "temperature": 0.3,
        "max_tokens": 64,
    }
    response = await client.post(
        "/llm", json=request, headers={"X-Request-ID": "req-1"}
    )
    assert response.status_code == 200
    assert response.headers["X-Request-ID"] == "req-1"
    assert response.json() == {
        **provider_response(),
        "choices": [
            {
                **provider_response()["choices"][0],
                "message": {"role": "assistant", "content": REPLY, "name": None},
            }
        ],
    }
    await drain(producer)
    assert len(events) == 5
    assert len({event["id"] for event in events}) == 5
    assert len({event["event_id"] for event in events}) == 5
    by_kind = {
        event["experience_kind"]: event
        for event in events
        if event["kind"] == "experience"
    }
    obs = by_kind["observation"]
    context = by_kind["context"]
    output = by_kind["output"]
    assert obs["payload"]["text"] == USER_TEXT
    assert obs["payload"]["request"]["messages"][-1]["content"] == USER_TEXT
    assert obs["payload"]["request"]["metadata"] == metadata
    assert output["payload"]["text"] == REPLY
    assert output["payload"]["result"] == provider_response()
    assert output["payload"]["model"] == "test-model"
    assert context["payload"]["context_generation"] == "prior-generation"
    assert context["payload"]["messages"] == generate.await_args.kwargs["messages"]
    assert generate.await_args.kwargs["metadata"] == metadata
    assert generate.await_args.kwargs["provider"] == "echo"
    assert generate.await_args.kwargs["temperature"] == 0.3
    assert generate.await_args.kwargs["max_tokens"] == 64
    assert context["payload"]["messages"][-2] == context["payload"]["context_message"]
    assert "confidence=0.5" in context["payload"]["messages"][-2]["content"]
    assert context["related_event_ids"] == [obs["event_id"]]
    assert output["related_event_ids"] == [obs["event_id"], context["event_id"]]
    assert [call.kwargs["text"] for call in builder.build.await_args_list] == [
        USER_TEXT,
        REPLY,
    ]
    cache.read_context.assert_awaited_once_with("c1")

    proposals = {
        event["role"]: event for event in events if event["kind"] == "proposal"
    }
    for role, source in (("user", obs), ("assistant", output)):
        proposal = proposals[role]
        assert proposal["payload"]["proposal_id"] == proposal["event_id"]
        assert proposal["payload"]["correlation_id"] == "req-1"
        assert proposal["related_event_ids"] == [source["event_id"]]
        delivery_metadata = proposal["payload"]["metadata"]["experience_delivery"]
        assert all(delivery_metadata[key] == proposal[key] for key in delivery_metadata)
        assert proposal["payload"]["metadata"]["experiment_tags"] == ["tag"]
        assert proposal["payload"]["metadata"]["pipeline"] == {"duration_ms": 1}
        assert proposal["payload"]["metadata"]["extraction_source"] == role
    assert proposals["user"]["generation"] < proposals["assistant"]["generation"]
    for event in events:
        assert event["version"] == 1
        assert event["source"] == "hermes"
        assert event["conversation_id"] == "c1"
        assert event["request_id"] == "req-1"
        assert (
            datetime.fromisoformat(event["occurred_at"]).utcoffset().total_seconds()
            == 0
        )
        assert (
            datetime.fromisoformat(event["created_at"]).utcoffset().total_seconds() == 0
        )


@pytest.mark.asyncio
async def test_failed_extraction_does_not_prevent_raw_turns_or_delay_response(
    producer_fixture,
):
    client, producer, cache, builder, _, events = producer_fixture
    release = asyncio.Event()

    async def fail_after_release(**kwargs):
        await release.wait()
        raise RuntimeError("extraction failed")

    builder.build.side_effect = fail_after_release
    cache.read_context.return_value = ContextSnapshot(status="unavailable")
    response = await asyncio.wait_for(
        client.post(
            "/llm", json={"prompt": USER_TEXT, "metadata": {"session_id": " legacy "}}
        ),
        timeout=1,
    )
    assert response.status_code == 200
    await asyncio.wait_for(producer.delivery.join(), timeout=1)
    assert [event["experience_kind"] for event in events] == [
        "observation",
        "context",
        "output",
    ]
    assert events[0]["payload"]["text"] == USER_TEXT
    assert events[1]["payload"]["messages"] == [
        {"role": "user", "content": USER_TEXT.strip()}
    ]
    assert events[1]["payload"]["context_status"] == "unavailable"
    assert all(event["conversation_id"] == "legacy" for event in events)
    release.set()
    await drain(producer)
    failures = [
        event for event in events if event["experience_kind"] == "processing_result"
    ]
    assert len(failures) == 2
    assert all(
        event["payload"]["status"] == "failed" and event["generation"]
        for event in failures
    )
    assert set(event["role"] for event in failures) == {"user", "assistant"}


@pytest.mark.asyncio
async def test_empty_extractions_deliver_graph_proposals_and_explicit_outcomes(
    producer_fixture,
):
    client, producer, _, builder, generate, events = producer_fixture

    def empty_proposal(**kwargs):
        return {**proposal_for(**kwargs), "proposed_nodes": []}

    builder.build.side_effect = empty_proposal
    generate.return_value = provider_response("")
    response = await client.post("/llm", json={"prompt": "question"})
    assert response.status_code == 200
    await drain(producer)
    proposals = {event["event_id"] for event in events if event["kind"] == "proposal"}
    outcomes = [
        event for event in events if event["experience_kind"] == "processing_result"
    ]
    assert len(proposals) == len(outcomes) == 2
    assert all(
        event["payload"]["status"] == "empty" and event["generation"] is None
        for event in outcomes
    )
    assert all(proposals.intersection(event["related_event_ids"]) for event in outcomes)
    assert (
        next(event for event in events if event["experience_kind"] == "output")[
            "payload"
        ]["text"]
        == ""
    )


@pytest.mark.asyncio
async def test_provider_failure_preserves_input_and_context(producer_fixture):
    client, producer, _, _, generate, events = producer_fixture
    generate.side_effect = LLMProviderError("provider failed")
    response = await client.post("/llm", json={"prompt": "question"})
    assert response.status_code == 502
    await drain(producer)
    assert {event["experience_kind"] for event in events} == {
        "observation",
        "context",
        "proposal",
        "processing_result",
    }
    failure = next(
        event for event in events if event["experience_kind"] == "processing_result"
    )
    assert failure["payload"] == {
        "status": "failed",
        "stage": "provider",
        "error_type": "LLMProviderError",
    }
    assert failure["generation"] is None


@pytest.mark.asyncio
async def test_degraded_extraction_preserves_actual_proposal_and_failed_outcome(
    producer_fixture,
):
    client, producer, _, builder, _, events = producer_fixture
    failures = [{"stage": "ner", "error_type": "RuntimeError"}]

    def degraded(**kwargs):
        proposal = proposal_for(**kwargs)
        proposal["proposed_nodes"] = []
        proposal["metadata"]["pipeline"]["failures"] = failures
        return proposal

    builder.build.side_effect = degraded
    assert (await client.post("/llm", json={"prompt": "question"})).status_code == 200
    await drain(producer)
    proposals = {event["event_id"] for event in events if event["kind"] == "proposal"}
    outcomes = [
        event for event in events if event["experience_kind"] == "processing_result"
    ]
    assert len(proposals) == len(outcomes) == 2
    for outcome in outcomes:
        assert outcome["payload"]["status"] == "failed"
        assert outcome["payload"]["failures"] == failures
        assert outcome["generation"] is None
        assert proposals.intersection(outcome["related_event_ids"])


@pytest.mark.asyncio
async def test_lifespan_starts_producer_and_drains_real_handler(monkeypatch):
    events = []

    async def send(serialized):
        events.append(json.loads(serialized))
        return len(events)

    cache = SimpleNamespace(
        send=send,
        read_context=AsyncMock(return_value=ContextSnapshot()),
        close=AsyncMock(),
    )
    monkeypatch.setattr(main, "ContextCache", lambda _: cache)
    monkeypatch.setattr(
        main,
        "_proposal_builder",
        SimpleNamespace(build=AsyncMock(side_effect=proposal_for)),
    )
    monkeypatch.setattr(main, "_OTEL_AVAILABLE", False)
    monkeypatch.setattr(main.milvus_client, "initialize_milvus", Mock())
    monkeypatch.setattr(main.milvus_client, "disconnect_milvus", Mock())
    monkeypatch.setattr(
        "redis.from_url", Mock(side_effect=ConnectionError("test registry unavailable"))
    )
    monkeypatch.setattr(
        main, "generate_llm_response", AsyncMock(return_value=provider_response())
    )
    async with main.lifespan(main.app):
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=main.app), base_url="http://test"
        ) as client:
            response = await client.post("/llm", json={"prompt": "question"})
            assert response.status_code == 200
    assert main.app.state.experience_producer is None
    cache.close.assert_awaited_once()
    assert len(events) == 5


@pytest.mark.asyncio
async def test_slow_local_ner_does_not_block_provider_completion(producer_fixture):
    client, producer, _, builder, generate, events = producer_fixture
    release = threading.Event()
    finished_local_inference = threading.Event()
    inference_started = asyncio.Event()
    loop = asyncio.get_running_loop()

    def slow_local_model(text):
        loop.call_soon_threadsafe(inference_started.set)
        release.wait(timeout=1)
        finished_local_inference.set()
        return SimpleNamespace(ents=[])

    ner = SpacyNERProvider()
    ner._nlp = slow_local_model

    async def extract_locally(**kwargs):
        await ner.extract_entities(kwargs["text"])
        return proposal_for(**kwargs)

    async def complete_while_extraction_waits(**kwargs):
        await inference_started.wait()
        assert not finished_local_inference.is_set()
        return provider_response()

    builder.build.side_effect = extract_locally
    generate.side_effect = complete_while_extraction_waits
    try:
        response = await asyncio.wait_for(
            client.post("/llm", json={"prompt": "question"}), timeout=0.5
        )
        assert response.status_code == 200
        assert not finished_local_inference.is_set()
        await asyncio.wait_for(producer.delivery.join(), timeout=0.2)
        assert [event["experience_kind"] for event in events] == [
            "observation",
            "context",
            "output",
        ]
    finally:
        release.set()
    await drain(producer)
    assert finished_local_inference.is_set()
