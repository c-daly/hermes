"""Explicit typed questions contribute grounded cues without assertion edges."""

from unittest.mock import AsyncMock, MagicMock

import pytest
from logos_events.language import CommunicativeIntent, RelationIntent

from hermes.combined_extractor import OpenAICombinedExtractor
from hermes.proposal_builder import ProposalBuilder, _ground_intent_cues


def test_partial_word_span_cannot_ground_a_different_entity():
    intent = CommunicativeIntent(
        query=RelationIntent(anchor_name="Rivo", relation="KNOWS")
    )
    assert not _ground_intent_cues(
        [{"name": "Rivo", "start": 0, "end": 4, "type": "entity"}],
        "Rivola was mentioned.",
        intent,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("combined", [False, True])
@pytest.mark.parametrize(
    "query,expected_names",
    [
        (
            {"kind": "relation_lookup", "anchor_name": "Rivo", "relation": "KNOWS"},
            ["rivo"],
        ),
        ({"kind": "shared_mention", "cue_names": ["Rivo", "Telic"]}, ["rivo", "telic"]),
        ({"kind": "shared_mention", "cue_names": ["Rivo", "Mavelo"]}, ["rivo"]),
        ({"kind": "relation_lookup", "anchor_name": "Mavelo", "relation": "KNOWS"}, []),
    ],
)
async def test_explicit_queries_ground_only_requested_observed_cues(
    monkeypatch, combined, query, expected_names
):
    question = "What do we know about Rivo and Telic alongside Nareto?"

    def mention(name, *, source=None):
        observed = source or name
        start = question.index(observed)
        return {
            "name": name,
            "start": start,
            "end": start + len(observed),
            "type": "entity",
        }

    provider = MagicMock(spec=OpenAICombinedExtractor) if combined else MagicMock()
    provider.extract_entities = AsyncMock(
        return_value=[
            mention("Rivo"),
            mention("Telic"),
            mention("Nareto"),
            # A provider can hallucinate the requested label; its claimed span
            # must not turn an absent mention into a real graph cue.
            mention("Mavelo", source="Nareto"),
        ]
    )
    relation_extractor = MagicMock(
        side_effect=AssertionError("Query is not an assertion")
    )
    monkeypatch.setattr("hermes.proposal_builder.get_ner_provider", lambda: provider)
    monkeypatch.setattr(
        "hermes.proposal_builder.get_relation_extractor", relation_extractor
    )
    embedding_provider = MagicMock(model_name="test-embedding")
    monkeypatch.setattr(
        "hermes.proposal_builder.get_embedding_provider", lambda: embedding_provider
    )

    async def embed(texts):
        return [
            {
                "embedding_id": str(i),
                "embedding": [0.1],
                "dimension": 1,
                "model": "test-embedding",
            }
            for i, _ in enumerate(texts)
        ]

    mock_embed = AsyncMock(side_effect=embed)
    monkeypatch.setattr("hermes.proposal_builder.generate_embeddings_batch", mock_embed)
    intent = {"version": 1, "query": query}
    proposal = await ProposalBuilder().build(
        text=question,
        metadata={"extraction_source": "user", "language_intent": intent},
    )

    provider.extract_entities.assert_awaited_once_with(question)
    relation_extractor.assert_not_called()
    mock_embed.assert_awaited_once_with([*expected_names, question])
    assert [node["name"] for node in proposal["proposed_nodes"]] == expected_names
    assert proposal["proposed_edges"] == []
    assert proposal["raw_text"] == question
    assert proposal["metadata"]["language_intent"] == intent
    assert proposal["metadata"]["pipeline"]["edge_count"] == 0
    assert proposal["metadata"]["pipeline"]["relation_provider"] == (
        "combined_discarded" if combined else "not_requested"
    )
