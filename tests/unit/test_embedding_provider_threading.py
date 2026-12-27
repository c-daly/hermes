"""Local embedding initialization is shared and stays off the event loop."""

import asyncio
import sys
import threading
from types import SimpleNamespace

import pytest

from hermes.embedding_provider import SentenceTransformerProvider


@pytest.mark.asyncio
async def test_local_model_load_and_encode_remain_off_loop_and_serialized(monkeypatch):
    loop = asyncio.get_running_loop()
    started = asyncio.Event()
    release = threading.Event()
    operations: list[str] = []
    event_loop_thread = threading.get_ident()

    class Model:
        def __init__(self, name):
            assert threading.get_ident() != event_loop_thread
            operations.append("load")
            loop.call_soon_threadsafe(started.set)
            release.wait(timeout=1)

        def get_sentence_embedding_dimension(self):
            return 2

        def encode(self, texts):
            assert threading.get_ident() != event_loop_thread
            operations.append("encode")
            vector = SimpleNamespace(tolist=lambda: [0.25, 0.75])
            return vector if isinstance(texts, str) else [vector for _ in texts]

    monkeypatch.setitem(
        sys.modules, "sentence_transformers", SimpleNamespace(SentenceTransformer=Model)
    )
    provider = SentenceTransformerProvider("test-model")
    first = asyncio.create_task(provider.embed("one"))
    second = None
    try:
        await asyncio.wait_for(started.wait(), timeout=0.5)
        assert not first.done()
        second = asyncio.create_task(provider.embed_batch(["two", "three"]))
        await asyncio.sleep(0.01)
        assert not second.done()
        assert operations == ["load"]
    finally:
        release.set()
    assert await asyncio.wait_for(first, timeout=1) == [0.25, 0.75]
    assert second is not None
    assert await asyncio.wait_for(second, timeout=1) == [[0.25, 0.75], [0.25, 0.75]]
    assert operations == ["load", "encode", "encode"]
