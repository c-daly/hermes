"""The opportunistic Redis read remains bounded and preserves provenance."""

import asyncio
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from redis.exceptions import ConnectionError

from hermes.context_cache import ContextCache, ContextSnapshot
from hermes.main import _build_context_message


@pytest.fixture
def cache_and_redis(monkeypatch):
    client = SimpleNamespace(mget=AsyncMock(), lpush=AsyncMock(), aclose=AsyncMock())
    monkeypatch.setattr("hermes.context_cache.redis.from_url", lambda *a, **kw: client)
    cache = ContextCache(SimpleNamespace(url="redis://unused"), read_timeout=0.01)
    return cache, client


@pytest.mark.asyncio
async def test_context_and_generation_read_in_one_operation(cache_and_redis):
    cache, redis = cache_and_redis
    items = [
        {
            "name": "bird",
            "type": "concept",
            "properties": {"source": "hermes", "confidence": 0.3},
            "derivation": "inferred",
        }
    ]
    redis.mget.return_value = [json.dumps(items).encode(), b"generation-1"]
    assert await cache.read_context("conversation") == ContextSnapshot(
        items, "generation-1", "hit"
    )
    redis.mget.assert_awaited_once_with(
        ["sophia:context:conversation", "sophia:context-generation:conversation"]
    )
    message = _build_context_message(items)
    assert message["role"] == "system"
    assert "bird (concept)" in message["content"]
    assert "source=hermes" in message["content"]
    assert "derivation=inferred" in message["content"]
    assert "confidence=0.3" in message["content"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "values, expected",
    [
        ([None, None], ContextSnapshot()),
        ([b"[]", b"new"], ContextSnapshot([], "new", "hit")),
        ([b"{}", b"bad"], ContextSnapshot(status="unavailable")),
        ([b"[1]", None], ContextSnapshot(status="unavailable")),
        ([b"not json", None], ContextSnapshot(status="unavailable")),
    ],
)
async def test_misses_empty_and_invalid_context(cache_and_redis, values, expected):
    cache, redis = cache_and_redis
    redis.mget.return_value = values
    assert await cache.read_context("conversation") == expected


@pytest.mark.asyncio
async def test_context_read_recovers_after_outage(cache_and_redis):
    cache, redis = cache_and_redis
    redis.mget.side_effect = [ConnectionError(), [b'[{"name":"recovered"}]', b"gen"]]
    assert (await cache.read_context("c")).status == "unavailable"
    snapshot = await cache.read_context("c")
    assert snapshot.items == [{"name": "recovered"}]
    assert snapshot.generation == "gen"


@pytest.mark.asyncio
async def test_stalled_cache_read_does_not_wait_on_redis(cache_and_redis):
    cache, redis = cache_and_redis
    cancelled = asyncio.Event()

    async def blocked_read(*args):
        try:
            await asyncio.Future()
        finally:
            cancelled.set()

    redis.mget.side_effect = blocked_read
    snapshot = await asyncio.wait_for(cache.read_context("c"), timeout=0.2)
    assert snapshot.status == "unavailable"
    assert cancelled.is_set()


@pytest.mark.asyncio
async def test_queue_write_preserves_serialized_envelope_and_propagates_failure(
    cache_and_redis,
):
    cache, redis = cache_and_redis
    redis.lpush.side_effect = [ConnectionError(), 1]
    with pytest.raises(ConnectionError):
        await cache.send('{"id":"same"}')
    assert await cache.send('{"id":"same"}') == 1
    for call in redis.lpush.await_args_list:
        assert call.args == ("sophia:proposals:pending", '{"id":"same"}')
