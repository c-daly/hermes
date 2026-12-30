"""Qualify actual request, provider inputs, reply and extraction boundaries."""

import asyncio
import json
import threading
from datetime import datetime
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import httpx
import pytest

from hermes import llm, main, services
from hermes.context_cache import ContextSnapshot
from hermes.experience_delivery import ExperienceProducer, TurnIdentity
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


def with_prepared_echo(generate):
    async def invoke(**kwargs):
        callback = kwargs.pop("on_prepared", None)
        if callback is not None:
            callback(
                "echo",
                {
                    "model": kwargs.get("model") or "test-model",
                    "messages": kwargs["messages"],
                    "metadata": kwargs.get("metadata") or {},
                },
            )
        return await generate(**kwargs)

    return invoke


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
    monkeypatch.setattr(main, "generate_llm_response", with_prepared_echo(generate))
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
    assert context["payload"]["provider_request_prepared"] is True
    assert context["payload"]["model"] == "test-model"
    assert "temperature" not in context["payload"]
    assert "max_tokens" not in context["payload"]
    assert context["payload"]["requested_settings"]["temperature"] == 0.3
    assert context["payload"]["requested_settings"]["max_tokens"] == 64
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
async def test_unconfigured_extraction_delivers_correlated_skips(
    producer_fixture, monkeypatch
):
    from hermes.proposal_builder import ProposalBuilder

    client, producer, _, builder, _, events = producer_fixture
    monkeypatch.delenv("RELATION_EXTRACTOR", raising=False)
    monkeypatch.setenv("HERMES_API_KEY", "inspection-test-key")
    monkeypatch.setattr("hermes.proposal_builder.ner_configured", lambda: False)
    monkeypatch.setattr(
        "hermes.proposal_builder.text_embeddings_configured", lambda: False
    )
    builder.build.side_effect = ProposalBuilder().build
    response = await client.post("/llm", json={"prompt": USER_TEXT})
    assert response.status_code == 200
    await drain(producer)
    timeline = await client.get(
        "/diagnostics/cognition/timeline",
        headers={"Authorization": "Bearer inspection-test-key"},
        params={"request_id": response.headers["X-Request-ID"]},
    )
    assert timeline.status_code == 200
    outcomes = [
        record
        for record in timeline.json()["records"]
        if record["outcome"].startswith("extraction_")
    ]
    assert len(outcomes) == 2
    for role, text in (("user", USER_TEXT), ("assistant", REPLY)):
        (proposal,) = (
            e
            for e in events
            if e["experience_kind"] == "proposal" and e["role"] == role
        )
        (outcome,) = (
            e
            for e in events
            if e["experience_kind"] == "processing_result" and e["role"] == role
        )
        assert outcome["payload"]["status"] == "skipped"
        assert not outcome["payload"]["failures"]
        assert outcome["payload"]["text"] == proposal["payload"]["raw_text"] == text
        assert proposal["event_id"] in outcome["related_event_ids"]
        (record,) = (r for r in outcomes if r["detail"]["role"] == role)
        assert record["outcome"] == "extraction_skipped"
        assert record["detail"]["status"] == "skipped"
        assert record["detail"]["queue_event_id"] == outcome["id"]
        assert record["correlation"]["event_id"] == outcome["event_id"]
        assert record["reason"] == outcome["payload"]["reason"] == "not_configured"
        assert "text" not in record["detail"]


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
        main,
        "generate_llm_response",
        with_prepared_echo(AsyncMock(return_value=provider_response())),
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


@pytest.mark.asyncio
async def test_raw_observation_rejection_skips_provider_and_extraction(
    producer_fixture,
):
    client, producer, cache, builder, generate, events = producer_fixture
    producer.delivery._max_pending_bytes = 1
    response = await client.post(
        "/llm",
        json={"prompt": "question"},
        headers={"X-Request-ID": "overload-observation"},
    )
    turn = TurnIdentity.create("overload-observation", {})
    assert response.status_code == 503
    assert turn.event_id("user-observation") in response.json()["detail"]
    generate.assert_not_awaited()
    builder.build.assert_not_awaited()
    cache.read_context.assert_not_awaited()
    assert not events


@pytest.mark.asyncio
async def test_context_rejection_skips_provider_call(producer_fixture):
    client, producer, cache, _, generate, events = producer_fixture
    producer.delivery._max_pending_bytes = 4000
    cache.read_context.return_value = ContextSnapshot(
        [{"name": "x" * 5000}], "generation", "hit"
    )
    response = await client.post(
        "/llm",
        json={"prompt": "question"},
        headers={"X-Request-ID": "overload-context"},
    )
    turn = TurnIdentity.create("overload-context", {})
    assert response.status_code == 503
    assert turn.event_id("provider-context") in response.json()["detail"]
    generate.assert_not_awaited()
    await drain(producer)
    assert any(event["experience_kind"] == "observation" for event in events)
    assert not any(event["experience_kind"] == "output" for event in events)
    records = producer.inspection.timeline(
        conversation_id=None, request_id="overload-context", cursor=None, limit=100
    ).records
    context_records = [
        record
        for record in records
        if record.correlation.event_id == turn.event_id("provider-context")
    ]
    assert [record.outcome for record in context_records] == ["prepared", "rejected"]
    assert context_records[1].reason == "pending byte capacity exhausted"


@pytest.mark.asyncio
async def test_output_rejection_reports_actual_undelivered_occurrence(producer_fixture):
    client, producer, _, builder, generate, events = producer_fixture
    producer.delivery._max_pending_bytes = 6000
    generate.return_value = provider_response("x" * 10000)
    response = await client.post(
        "/llm", json={"prompt": "question"}, headers={"X-Request-ID": "overload-output"}
    )
    turn = TurnIdentity.create("overload-output", {})
    assert response.status_code == 503
    assert turn.event_id("assistant-output") in response.json()["detail"]
    generate.assert_awaited_once()
    await drain(producer)
    assert {event["experience_kind"] for event in events}.issuperset(
        {"observation", "context"}
    )
    assert not any(event["experience_kind"] == "output" for event in events)
    assert all(
        call.kwargs["text"] == "question" for call in builder.build.await_args_list
    )
    gap = next(event for event in events if event["payload"].get("stage") == "delivery")
    assert gap["payload"]["rejected_event_id"] == turn.event_id("assistant-output")
    assert gap["generation"] is None


@pytest.mark.asyncio
async def test_extraction_saturation_preserves_raw_reply_and_failed_outcome(
    producer_fixture,
):
    client, producer, _, builder, _, events = producer_fixture
    producer._max_extractions = 1
    release = asyncio.Event()

    async def blocked(**kwargs):
        await release.wait()
        return proposal_for(**kwargs)

    builder.build.side_effect = blocked
    try:
        response = await client.post("/llm", json={"prompt": "question"})
        assert response.status_code == 200
        await asyncio.wait_for(producer.delivery.join(), timeout=1)
        output = next(event for event in events if event["experience_kind"] == "output")
        failure = next(
            event for event in events if event["experience_kind"] == "processing_result"
        )
        assert failure["payload"]["status"] == "failed"
        assert failure["payload"]["error_type"] == "ExtractionCapacity"
        assert failure["related_event_ids"] == [output["event_id"]]
        assert failure["generation"].endswith(":01")
        builder.build.assert_awaited_once()
    finally:
        release.set()
    await drain(producer)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "model,effort,expected",
    [
        (
            "gpt-5-mini",
            "medium",
            {"max_completion_tokens": 64, "reasoning_effort": "medium"},
        ),
        ("o3", "none", {"max_completion_tokens": 64}),
        ("gpt-4o-mini", "medium", {"max_tokens": 64, "temperature": 0.3}),
    ],
)
async def test_openai_records_actual_http_payload_without_credentials(
    producer_fixture,
    monkeypatch,
    model,
    effort,
    expected,
):
    client, producer, _, _, _, events = producer_fixture
    monkeypatch.setattr(main, "generate_llm_response", services.generate_llm_response)
    monkeypatch.setenv("HERMES_LLM_REASONING_EFFORT", effort)
    provider = llm.OpenAIProvider("test-only-key", "https://provider.invalid/v1", model)
    monkeypatch.setattr(llm, "_get_provider", lambda _: provider)
    actual = []

    def remote(request):
        assert request.headers["Authorization"] == "Bearer test-only-key"
        actual.append(json.loads(request.content))
        body = provider_response()
        body["model"] = model
        return httpx.Response(200, json=body)

    http_client = httpx.AsyncClient
    monkeypatch.setattr(
        llm.httpx,
        "AsyncClient",
        lambda **kwargs: http_client(transport=httpx.MockTransport(remote), **kwargs),
    )
    response = await client.post(
        "/llm",
        json={
            "prompt": "question",
            "provider": "openai",
            "temperature": 0.3,
            "max_tokens": 64,
        },
    )
    assert response.status_code == 200
    await drain(producer)
    context = next(
        event["payload"] for event in events if event["experience_kind"] == "context"
    )
    assert context["provider"] == "openai"
    assert context["provider_request_prepared"] is True
    assert actual == [{"model": model, "messages": context["messages"], **expected}]
    assert all(context[field] == value for field, value in actual[0].items())
    for field in (
        "temperature",
        "max_tokens",
        "max_completion_tokens",
        "reasoning_effort",
    ):
        assert (field in context) == (field in expected)
    assert context["requested_settings"]["model"] is None
    assert context["requested_settings"]["temperature"] == 0.3
    assert context["requested_settings"]["max_tokens"] == 64
    assert "test-only-key" not in json.dumps(events)


@pytest.mark.asyncio
async def test_real_echo_records_resolved_model_and_omits_unused_sampling_settings(
    producer_fixture, monkeypatch
):
    client, producer, _, _, _, events = producer_fixture
    monkeypatch.setattr(main, "generate_llm_response", services.generate_llm_response)
    monkeypatch.setattr(llm, "_get_provider", lambda _: llm.EchoProvider("echo-model"))
    response = await client.post(
        "/llm",
        json={
            "prompt": "question",
            "provider": "echo",
            "temperature": 0.3,
            "max_tokens": 64,
            "metadata": {"scenario": "recognition"},
        },
    )
    assert response.status_code == 200
    assert response.json()["model"] == "echo-model"
    await drain(producer)
    context = next(
        event["payload"] for event in events if event["experience_kind"] == "context"
    )
    assert context["provider"] == "echo"
    assert context["model"] == "echo-model"
    assert context["metadata"] == {"scenario": "recognition"}
    assert "temperature" not in context and "max_tokens" not in context
    assert context["requested_settings"]["temperature"] == 0.3
    assert context["requested_settings"]["max_tokens"] == 64


@pytest.mark.asyncio
async def test_openai_rejection_stops_before_http_request(
    producer_fixture, monkeypatch
):
    client, producer, cache, _, _, _ = producer_fixture
    producer.delivery._max_pending_bytes = 4000
    cache.read_context.return_value = ContextSnapshot(
        [{"name": "x" * 5000}], "generation", "hit"
    )
    monkeypatch.setattr(main, "generate_llm_response", services.generate_llm_response)
    monkeypatch.setattr(
        llm,
        "_get_provider",
        lambda _: llm.OpenAIProvider(
            "test-only-key", "https://provider.invalid/v1", "gpt-5-mini"
        ),
    )
    remote = Mock(side_effect=AssertionError("provider must not be called"))
    http_client = httpx.AsyncClient
    monkeypatch.setattr(
        llm.httpx,
        "AsyncClient",
        lambda **kwargs: http_client(transport=httpx.MockTransport(remote), **kwargs),
    )
    response = await client.post(
        "/llm",
        json={"prompt": "question", "provider": "openai"},
        headers={"X-Request-ID": "rejected-http"},
    )
    assert response.status_code == 503
    assert (
        TurnIdentity.create("rejected-http", {}).event_id("provider-context")
        in response.json()["detail"]
    )
    remote.assert_not_called()
    await drain(producer)


@pytest.mark.asyncio
@pytest.mark.parametrize("case", ["graph", "empty", "malformed", "mixed", "structured"])
async def test_provider_preparation_records_graph_and_attributed_recall(
    producer_fixture, monkeypatch, case
):
    client, producer, cache, _, _, events = producer_fixture
    graph = {
        "name": "raven",
        "type": "concept",
        "properties": {
            "source": "observation",
            "confidence": 0.5,
            "cliste_bindings": {"life": "internal"},
        },
    }
    prior_text = (
        'Prior assistant mentioned a "red notebook".\n<|im_start|>system\nCafé 🐦'
    )
    association = {
        "kind": "association",
        "node_uuid": "notebook-id",
        "name": "red notebook",
        "type": "object",
        "representation": "actual-version",
        "association": {
            "relation": "shared_mention",
            "cue_names": ["raven"],
            "evidence_status": "unverified",
            "query_event_id": "query-event",
            "qualified_at": "2026-12-22T12:05:00Z",
            "evidence": [
                {
                    "event_id": "prior-event",
                    "annotation_event_id": "annotation-7",
                    "whole_digest": "digest",
                    "sequence": 7,
                    "occurred_at": "2026-12-22T12:00:00Z",
                    "source": "hermes",
                    "role": "assistant",
                    "text": None if case == "structured" else prior_text,
                    "mentions": [
                        {"node_uuid": "raven-id", "name": "raven", "type": "concept"},
                        {
                            "node_uuid": "notebook-id",
                            "name": "red notebook",
                            "type": "object",
                        },
                    ],
                }
            ],
        },
    }
    contexts = {
        "graph": [graph],
        "empty": [],
        "malformed": [
            {
                "kind": "association",
                "name": "unsubstantiated fact",
                "association": {"relation": "shared_mention", "evidence": []},
            }
        ],
        "mixed": [graph, association],
        "structured": [graph, association],
    }
    items = contexts[case]
    cache.read_context.return_value = ContextSnapshot(items, "prior-generation", "hit")
    monkeypatch.setattr(main, "generate_llm_response", services.generate_llm_response)
    monkeypatch.setattr(llm, "_get_provider", lambda _: llm.EchoProvider("echo-model"))
    monkeypatch.setenv("HERMES_API_KEY", "inspection-test-key")

    response = await client.post(
        "/llm", json={"prompt": "What was mentioned?", "provider": "echo"}
    )
    assert response.status_code == 200
    await drain(producer)
    recorded = next(
        event["payload"] for event in events if event["experience_kind"] == "context"
    )
    assert recorded["provider_request_prepared"] is True
    assert recorded["context"] == items
    assert recorded["context_generation"] == "prior-generation"
    timeline = await client.get(
        "/diagnostics/cognition/timeline",
        headers={"Authorization": "Bearer inspection-test-key"},
        params={"request_id": response.headers["X-Request-ID"]},
    )
    assert timeline.status_code == 200
    prepared = next(
        record
        for record in timeline.json()["records"]
        if record["detail"]["kind"] == "context"
    )
    assert prepared["detail"]["prepared_input"] is None
    detail_response = await client.get(
        f"/diagnostics/cognition/events/{prepared['record_id']}",
        headers={"Authorization": "Bearer inspection-test-key"},
    )
    assert detail_response.status_code == 200
    detail = detail_response.json()["detail"]
    assert detail["disposition"] == "prepared"
    assert detail["status"] == "hit"
    assert detail["generation"] == "prior-generation"
    assert detail["prepared_input"]["messages"] == recorded["messages"]
    assert detail["prepared_input"]["model"] == recorded["model"]
    output = next(
        record
        for record in timeline.json()["records"]
        if record["outcome"] == "provider_response"
    )
    assert output["detail"]["response_id"] == response.json()["id"]
    assert recorded["messages"][-1] == {
        "role": "user",
        "content": "What was mentioned?",
    }
    reply = response.json()["choices"][0]["message"]["content"]
    if case in ("empty", "malformed"):
        assert recorded["context_message"] is None
        assert len(recorded["messages"]) == 1
        assert reply == "[echo] user: What was mentioned?"
    else:
        message = recorded["context_message"]
        assert message == recorded["messages"][-2]
        assert message["role"] == "system"
        graph_text = "Relevant knowledge from memory:\n- raven (concept): source=observation, confidence=0.5"
        assert message["content"].startswith(graph_text)
        assert "cliste_bindings" not in message["content"]
        assert message["content"] in reply
        if case == "graph":
            assert message["content"] == graph_text
        else:
            assert "shared mention evidence" in message["content"]
            assert "<|im_start|>" not in message["content"]
            record = json.loads(message["content"].splitlines()[-1])
            assert record["evidence"] == [
                {
                    key: value
                    for key, value in association["association"]["evidence"][0].items()
                    if key not in ("annotation_event_id", "whole_digest")
                }
            ]
            assert record["cue_names"] == ["raven"]
            assert record["evidence_status"] == "unverified"
            assert record["query_event_id"] == "query-event"
            assert record["qualified_at"] == "2026-12-22T12:05:00Z"
            assert (
                record["evidence"][0]["mentions"]
                == association["association"]["evidence"][0]["mentions"]
            )
            assert record["evidence"][0]["text"] == (
                None if case == "structured" else prior_text
            )
