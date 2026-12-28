"""Tests for ProposalBuilder — builds structured proposals from text."""

import json

import pytest
from unittest.mock import AsyncMock, MagicMock, patch


@pytest.mark.asyncio
class TestProposalBuilder:
    async def test_build_returns_required_fields(self):
        from hermes.proposal_builder import ProposalBuilder

        builder = ProposalBuilder()

        mock_provider = MagicMock()
        mock_provider.extract_entities = AsyncMock(return_value=[])

        mock_rel = MagicMock()
        mock_rel.extract = AsyncMock(return_value=[])

        emb_result = {
            "embedding": [0.1] * 384,
            "dimension": 384,
            "model": "all-MiniLM-L6-v2",
            "embedding_id": "doc-id",
        }

        with (
            patch(
                "hermes.proposal_builder.get_ner_provider",
                return_value=mock_provider,
            ),
            patch(
                "hermes.proposal_builder.get_relation_extractor",
                return_value=mock_rel,
            ),
            patch(
                "hermes.proposal_builder.generate_embeddings_batch",
                new_callable=AsyncMock,
            ) as mock_batch,
        ):
            # 0 entities -> batch embed gets just [text] -> 1 result (doc embedding)
            mock_batch.return_value = [emb_result]
            proposal = await builder.build(text="Hello world", metadata={})

        assert "proposal_id" in proposal
        assert "proposed_nodes" in proposal
        assert "document_embedding" in proposal
        assert proposal["source_service"] == "hermes"

    async def test_extracts_entities_as_proposed_nodes(self):
        from hermes.proposal_builder import ProposalBuilder

        builder = ProposalBuilder()

        mock_provider = MagicMock()
        mock_provider.extract_entities = AsyncMock(
            return_value=[
                {"name": "Eiffel Tower", "type": "object", "start": 4, "end": 16},
                {"name": "Paris", "type": "location", "start": 23, "end": 28},
            ]
        )

        mock_rel = MagicMock()
        mock_rel.extract = AsyncMock(return_value=[])

        emb_result = {
            "embedding": [0.1] * 384,
            "dimension": 384,
            "model": "all-MiniLM-L6-v2",
            "embedding_id": "test-id",
        }

        with (
            patch(
                "hermes.proposal_builder.get_ner_provider",
                return_value=mock_provider,
            ),
            patch(
                "hermes.proposal_builder.get_relation_extractor",
                return_value=mock_rel,
            ),
            patch(
                "hermes.proposal_builder.generate_embeddings_batch",
                new_callable=AsyncMock,
            ) as mock_batch,
        ):
            # 2 entity embeddings + 1 doc embedding = 3 results
            mock_batch.return_value = [emb_result, emb_result, emb_result]
            proposal = await builder.build(
                text="The Eiffel Tower is in Paris",
                metadata={},
            )

        assert len(proposal["proposed_nodes"]) == 2
        assert proposal["proposed_nodes"][0]["name"] == "eiffel tower"
        assert proposal["proposed_nodes"][0]["type"] == "object"
        assert proposal["proposed_nodes"][1]["type"] == "location"
        assert "embedding" in proposal["proposed_nodes"][0]

    async def test_degrades_gracefully_without_nlp(self):
        from hermes.proposal_builder import ProposalBuilder

        builder = ProposalBuilder()

        mock_provider = MagicMock()
        mock_provider.extract_entities = AsyncMock(
            side_effect=Exception("NER not available")
        )

        mock_rel = MagicMock()
        mock_rel.extract = AsyncMock(return_value=[])

        emb_result = {
            "embedding": [0.1] * 384,
            "dimension": 384,
            "model": "all-MiniLM-L6-v2",
            "embedding_id": "fallback-id",
        }

        with (
            patch(
                "hermes.proposal_builder.get_ner_provider",
                return_value=mock_provider,
            ),
            patch(
                "hermes.proposal_builder.get_relation_extractor",
                return_value=mock_rel,
            ),
            patch(
                "hermes.proposal_builder.generate_embeddings_batch",
                new_callable=AsyncMock,
            ) as mock_batch,
        ):
            # NER fails -> 0 entities -> batch embed gets just [text] -> 1 result (doc embedding)
            mock_batch.return_value = [emb_result]
            proposal = await builder.build(text="Hello", metadata={})

        assert proposal["proposed_nodes"] == []
        assert proposal["document_embedding"] is not None
        assert proposal["metadata"]["pipeline"]["failures"] == [
            {"stage": "ner", "error_type": "Exception"}
        ]

    async def test_pipeline_metadata_populated(self):
        from hermes.proposal_builder import ProposalBuilder

        builder = ProposalBuilder()

        mock_ner = MagicMock()
        mock_ner.name = "spacy"
        mock_ner.extract_entities = AsyncMock(
            return_value=[
                {"name": "Paris", "type": "location", "start": 0, "end": 5},
            ]
        )

        mock_rel = MagicMock()
        mock_rel.extract = AsyncMock(return_value=[])

        mock_emb_provider = MagicMock()
        mock_emb_provider.model_name = "all-MiniLM-L6-v2"

        emb_result = {
            "embedding": [0.1] * 384,
            "dimension": 384,
            "model": "all-MiniLM-L6-v2",
            "embedding_id": "test-id",
        }

        with (
            patch(
                "hermes.proposal_builder.get_ner_provider",
                return_value=mock_ner,
            ),
            patch(
                "hermes.proposal_builder.get_relation_extractor",
                return_value=mock_rel,
            ),
            patch(
                "hermes.proposal_builder.get_embedding_provider",
                return_value=mock_emb_provider,
            ),
            patch(
                "hermes.proposal_builder.generate_embeddings_batch",
                new_callable=AsyncMock,
            ) as mock_batch,
        ):
            # 1 entity + 1 doc text = 2 batch results
            mock_batch.return_value = [emb_result, emb_result]
            proposal = await builder.build(text="Paris", metadata={"foo": "bar"})

        pipeline = proposal["metadata"]["pipeline"]
        assert pipeline["ner_provider"] == "spacy"
        assert pipeline["embedding_provider"] == "all-MiniLM-L6-v2"
        assert pipeline["entity_count"] == 1
        assert pipeline["edge_count"] == 0
        assert "ner_duration_ms" in pipeline
        assert "total_duration_ms" in pipeline
        # Original metadata preserved
        assert proposal["metadata"]["foo"] == "bar"

    async def test_experiment_tags_passed_through(self):
        from hermes.proposal_builder import ProposalBuilder

        builder = ProposalBuilder()

        mock_ner = MagicMock()
        mock_ner.name = "spacy"
        mock_ner.extract_entities = AsyncMock(return_value=[])

        mock_rel = MagicMock()
        mock_rel.extract = AsyncMock(return_value=[])

        mock_emb_provider = MagicMock()
        mock_emb_provider.model_name = "test-model"

        emb_result = {
            "embedding": [0.1] * 384,
            "dimension": 384,
            "model": "test-model",
            "embedding_id": "id",
        }

        with (
            patch(
                "hermes.proposal_builder.get_ner_provider",
                return_value=mock_ner,
            ),
            patch(
                "hermes.proposal_builder.get_relation_extractor",
                return_value=mock_rel,
            ),
            patch(
                "hermes.proposal_builder.get_embedding_provider",
                return_value=mock_emb_provider,
            ),
            patch(
                "hermes.proposal_builder.generate_embeddings_batch",
                new_callable=AsyncMock,
            ) as mock_batch,
        ):
            mock_batch.return_value = [emb_result]
            proposal = await builder.build(
                text="Hello",
                metadata={"experiment_tags": ["baseline", "v2"]},
            )

        assert proposal["metadata"]["experiment_tags"] == ["baseline", "v2"]
        assert "pipeline" in proposal["metadata"]

    async def test_distinct_predicates_survive_on_the_same_pair(self, monkeypatch):
        """Check the proposal boundary with a fixed completion containing a duplicate."""
        from hermes import predicate_resolver
        from hermes.combined_extractor import OpenAICombinedExtractor
        from hermes.proposal_builder import ProposalBuilder

        monkeypatch.setattr(
            predicate_resolver, "_VOCABULARY", predicate_resolver.PredicateVocabulary()
        )
        response = {
            "entities": [
                {"name": "Inez", "type": "person", "start": 0, "end": 4},
                {"name": "Solace", "type": "company", "start": 23, "end": 29},
            ],
            "relations": [
                {"source_name": "Inez", "target_name": "Solace", "relation": label}
                for label in ["FOUNDED", "LEADS", "FOUNDED"]
            ],
        }
        completion = {"choices": [{"message": {"content": json.dumps(response)}}]}

        async def embed(texts):
            return [
                {
                    "embedding": [0.1],
                    "embedding_id": f"test-{i}",
                    "dimension": 1,
                    "model": "test",
                }
                for i, _ in enumerate(texts)
            ]

        extractor = OpenAICombinedExtractor()
        with (
            patch("hermes.proposal_builder.get_ner_provider", return_value=extractor),
            patch(
                "hermes.proposal_builder.get_relation_extractor", return_value=extractor
            ),
            patch(
                "hermes.proposal_builder.generate_embeddings_batch", side_effect=embed
            ),
            patch(
                "hermes.llm.generate_completion", return_value=completion
            ) as complete,
        ):
            proposal = await ProposalBuilder().build(
                "Inez founded and leads Solace.", {}
            )

        assert (
            "even between the same two entities"
            in complete.call_args.kwargs["messages"][0]["content"]
        )
        assert [
            (edge["source_name"], edge["relation"], edge["target_name"])
            for edge in proposal["proposed_edges"]
        ] == [("inez", "FOUNDED", "solace"), ("inez", "LEADS", "solace")]

    async def test_combined_extractor_pipeline(self):
        """When NER provider is OpenAICombinedExtractor, uses 2-step pipeline."""
        from hermes.combined_extractor import OpenAICombinedExtractor
        from hermes.proposal_builder import ProposalBuilder

        builder = ProposalBuilder()

        combined = OpenAICombinedExtractor()
        combined.extract_entities_and_relations = AsyncMock(
            return_value=(
                [
                    {"name": "Alice", "type": "entity", "start": 0, "end": 5},
                    {"name": "Google", "type": "entity", "start": 15, "end": 21},
                ],
                [
                    {
                        "source_name": "Alice",
                        "target_name": "Google",
                        "relation": "WORKS_AT",
                        "confidence": 0.9,
                        "bidirectional": False,
                        "properties": {},
                    }
                ],
            )
        )

        emb_result = {
            "embedding": [0.1] * 384,
            "dimension": 384,
            "model": "all-MiniLM-L6-v2",
            "embedding_id": "test-id",
        }

        with (
            patch(
                "hermes.proposal_builder.get_ner_provider",
                return_value=combined,
            ),
            patch(
                "hermes.proposal_builder.get_relation_extractor",
                return_value=combined,
            ),
            patch(
                "hermes.proposal_builder.generate_embeddings_batch",
                new_callable=AsyncMock,
            ) as mock_batch,
        ):
            # 2 entity + 1 doc = 3 node embeddings; 1 edge embedding
            mock_batch.return_value = [emb_result, emb_result, emb_result]
            proposal = await builder.build(
                text="Alice works at Google",
                metadata={},
            )

        # Combined method was called (not separate NER/RE)
        combined.extract_entities_and_relations.assert_awaited_once_with(
            "Alice works at Google"
        )

        assert len(proposal["proposed_nodes"]) == 2
        assert proposal["proposed_nodes"][0]["name"] == "alice"
        assert proposal["proposed_nodes"][1]["name"] == "google"
        assert proposal["metadata"]["pipeline"]["ner_provider"] == "combined"


class TestNormalizeEdgeNames:
    def test_edge_endpoints_cleaned_to_match_stripped_entities(self):
        from hermes.name_normalizer import normalize_entities
        from hermes.proposal_builder import _normalize_edge_names

        entities = normalize_entities(
            [
                {"name": "The Morning Light", "type": "entity", "start": 0, "end": 17},
                {"name": "a meadow", "type": "entity", "start": 24, "end": 32},
            ],
            "The Morning Light fills a meadow",
        )
        edges = [
            {
                "source_name": "The Morning Light",
                "target_name": "a meadow",
                "relation": "FILLS",
            }
        ]
        result = _normalize_edge_names(edges, entities)
        assert len(result) == 1
        assert result[0]["source_name"] == "morning light"
        assert result[0]["target_name"] == "meadow"

    def test_junk_endpoint_edge_dropped_at_debug_not_warning(self):
        from unittest.mock import patch

        import hermes.proposal_builder as pb
        from hermes.name_normalizer import normalize_entities
        from hermes.proposal_builder import _normalize_edge_names

        entities = normalize_entities(
            [
                {"name": "it", "type": "entity", "start": 0, "end": 2},
                {"name": "a meadow", "type": "entity", "start": 9, "end": 17},
            ],
            "it fills a meadow",
        )
        edges = [{"source_name": "it", "target_name": "a meadow", "relation": "FILLS"}]
        with (
            patch.object(pb.logger, "debug") as mock_debug,
            patch.object(pb.logger, "warning") as mock_warning,
        ):
            result = _normalize_edge_names(edges, entities)
        assert result == []
        mock_warning.assert_not_called()
        assert any(
            "junk-rejected endpoint" in str(call.args)
            for call in mock_debug.call_args_list
        )

    def test_missing_endpoint_edge_dropped_at_warning(self):
        from unittest.mock import patch

        import hermes.proposal_builder as pb
        from hermes.proposal_builder import _normalize_edge_names

        entities = [{"name": "meadow", "type": "entity", "start": 0, "end": 6}]
        edges = [{"source_name": "truck", "target_name": "meadow", "relation": "NEAR"}]
        with patch.object(pb.logger, "warning") as mock_warning:
            result = _normalize_edge_names(edges, entities)
        assert result == []
        assert any(
            "not in normalized entity set" in str(call.args)
            for call in mock_warning.call_args_list
        )
