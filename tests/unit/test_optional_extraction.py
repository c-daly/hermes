"""A base installation can carry speech without claiming extraction ran."""

import builtins
import runpy
import sys
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from hermes import embedding_provider, milvus_client, ner_provider, services
from hermes.proposal_builder import ProposalBuilder


def test_service_import_does_not_load_local_models(monkeypatch):
    original = builtins.__import__

    def guarded_import(name, *args, **kwargs):
        if name.partition(".")[0] in {
            "spacy",
            "sentence_transformers",
            "whisper",
            "TTS",
            "torch",
        }:
            pytest.fail(f"importing services tried to load {name}")
        return original(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", guarded_import)
    runpy.run_path(services.__file__)


@pytest.mark.parametrize(
    "model, available, module, factory",
    [
        ("whisper", "WHISPER_AVAILABLE", "whisper", "load_model"),
        ("tts", "TTS_AVAILABLE", "TTS.api", "TTS"),
        ("spacy", "SPACY_AVAILABLE", "spacy", "load"),
        (
            "embedding",
            "SENTENCE_TRANSFORMERS_AVAILABLE",
            "sentence_transformers",
            "SentenceTransformer",
        ),
    ],
)
def test_local_model_loads_on_demand_and_is_reused(
    monkeypatch, model, available, module, factory
):
    load = Mock()
    monkeypatch.setitem(sys.modules, module, SimpleNamespace(**{factory: load}))
    monkeypatch.setattr(services, available, True)
    monkeypatch.setattr(services, f"_{model}_model", None)
    get_model = getattr(services, f"get_{model}_model")

    assert get_model() is load.return_value
    assert get_model() is load.return_value
    load.assert_called_once()


@pytest.fixture
def unconfigured(monkeypatch):
    for name in (
        "HERMES_LLM_API_KEY",
        "OPENAI_API_KEY",
        "NER_PROVIDER",
        "EMBEDDING_PROVIDER",
        "EMBEDDING_MODEL",
        "RELATION_EXTRACTOR",
    ):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(embedding_provider, "_provider", None)
    monkeypatch.setattr(ner_provider, "_ner_provider", None)
    monkeypatch.setattr(ner_provider, "find_spec", lambda _: None)
    monkeypatch.setattr(embedding_provider, "find_spec", lambda _: None)
    monkeypatch.setattr(services, "SPACY_AVAILABLE", False)
    monkeypatch.setattr(services, "SENTENCE_TRANSFORMERS_AVAILABLE", False)


@pytest.mark.asyncio
async def test_no_local_or_remote_backend_retains_the_turn_without_inference(
    unconfigured, monkeypatch
):
    builder = ProposalBuilder()
    ner = AsyncMock()
    embed = AsyncMock()
    monkeypatch.setattr(builder, "_run_ner", ner)
    monkeypatch.setattr(builder, "_run_batch_embed", embed)
    proposal = await builder.build(text="Birds at noon.", metadata={"source": "chat"})
    ner.assert_not_awaited()
    embed.assert_not_awaited()
    assert proposal["raw_text"] == "Birds at noon."
    assert proposal["metadata"]["source"] == "chat"
    assert proposal["proposed_nodes"] == proposal["proposed_edges"] == []
    assert proposal["document_embedding"] is None
    pipeline = proposal["metadata"]["pipeline"]
    assert pipeline["status"] == "skipped"
    assert pipeline["reason"] == "not_configured"
    assert "failures" not in pipeline


def test_auto_without_text_embeddings_does_not_touch_a_collection(
    unconfigured, monkeypatch
):
    connect = Mock(return_value=True)
    ensure = Mock()
    monkeypatch.setattr(milvus_client, "MILVUS_AVAILABLE", True)
    monkeypatch.setattr(milvus_client, "connect_milvus", connect)
    monkeypatch.setattr(milvus_client, "ensure_collection", ensure)
    assert not milvus_client.initialize_milvus()
    connect.assert_called_once()
    ensure.assert_not_called()
    monkeypatch.setenv("EMBEDDING_PROVIDER", "sentence-transformers")
    assert milvus_client.initialize_milvus()
    ensure.assert_called_once()


@pytest.mark.parametrize("relation_only", [False, True])
@pytest.mark.asyncio
async def test_explicit_missing_or_broken_provider_is_still_a_failure(
    unconfigured, monkeypatch, relation_only
):
    if relation_only:
        monkeypatch.setenv("RELATION_EXTRACTOR", "spacy")
    else:
        monkeypatch.setenv("NER_PROVIDER", "spacy")
        monkeypatch.setenv("EMBEDDING_PROVIDER", "sentence-transformers")
    monkeypatch.setattr(
        "hermes.proposal_builder.generate_embeddings_batch",
        AsyncMock(side_effect=ModuleNotFoundError("missing model")),
    )
    proposal = await ProposalBuilder().build(text="Maya", metadata={})
    assert {
        failure["stage"] for failure in proposal["metadata"]["pipeline"]["failures"]
    } == {
        "ner",
        "embedding",
        "document_embedding",
    }


@pytest.mark.asyncio
async def test_remote_providers_work_without_local_packages(unconfigured, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "test-only")
    result = {
        "model": "remote",
        "embedding": [0.5],
        "dimension": 1,
        "embedding_id": "id",
    }
    embeddings = AsyncMock(return_value=[result])
    extractor = AsyncMock(return_value=([], []))
    monkeypatch.setattr(
        "hermes.combined_extractor.OpenAICombinedExtractor.extract_entities_and_relations",
        extractor,
    )
    monkeypatch.setattr("hermes.proposal_builder.generate_embeddings_batch", embeddings)
    proposal = await ProposalBuilder().build(text="Hello", metadata={})
    extractor.assert_awaited_once_with("Hello")
    embeddings.assert_awaited_once_with(["Hello"])
    assert proposal["document_embedding"] == result
    assert "failures" not in proposal["metadata"]["pipeline"]
