"""Synchronous Milvus operations must not stall Hermes's event loop."""

import asyncio
import threading
from unittest.mock import Mock

import pytest

from hermes import milvus_client


@pytest.mark.asyncio
async def test_milvus_persistence_offloads_serialized_collection_and_insert(
    monkeypatch,
):
    loop = asyncio.get_running_loop()
    started = asyncio.Event()
    release = threading.Event()
    operations: list[str] = []

    def ensure_collection():
        operations.append("ensure")
        return collection

    def insert(entities):
        operations.append(entities[0][0])
        loop.call_soon_threadsafe(started.set)
        release.wait(timeout=1)

    collection = Mock(insert=insert)
    monkeypatch.setattr(milvus_client, "MILVUS_AVAILABLE", True)
    monkeypatch.setattr(milvus_client, "_milvus_connected", True)
    monkeypatch.setattr(milvus_client, "ensure_collection", ensure_collection)
    first = asyncio.create_task(
        milvus_client.persist_embedding("first", [0.1], "test", "first")
    )
    second = None
    try:
        await asyncio.wait_for(started.wait(), timeout=0.5)
        assert not first.done()
        second = asyncio.create_task(
            milvus_client.persist_embedding("second", [0.2], "test", "second")
        )
        await asyncio.sleep(0.01)
        assert not second.done()
        assert operations == ["ensure", "first"]
    finally:
        release.set()
    assert await asyncio.wait_for(first, timeout=1)
    assert second is not None
    assert await asyncio.wait_for(second, timeout=1)
    assert operations == ["ensure", "first", "ensure", "second"]
