"""Builds structured graph-ready proposals from conversational text.

Hermes is the only component that understands language. The ProposalBuilder
translates text into structured data (entities + embeddings) that Sophia
can process without reading text.
"""

import asyncio
import json
import logging
import time
import uuid as uuid_mod
from datetime import UTC, datetime

from logos_config import get_env_value
from logos_events.language import CommunicativeIntent, RelationIntent

from hermes.combined_extractor import OpenAICombinedExtractor
from hermes.embedding_provider import get_embedding_provider, text_embeddings_configured
from hermes.extraction_outcomes import (
    capture_extraction_failures,
    record_extraction_failure,
)
from hermes.name_normalizer import (
    clean_entity_name,
    is_junk_entity_name,
    normalize_entities,
)
from hermes.ner_provider import get_ner_provider, ner_configured
from hermes.relation_extractor import get_relation_extractor
from hermes.services import generate_embeddings_batch

logger = logging.getLogger(__name__)

try:
    from logos_observability import get_tracer

    tracer = get_tracer("hermes.proposal_builder")
except ImportError:
    from contextlib import nullcontext

    from typing import Any

    class _NoopTracer:
        def start_as_current_span(self, name: str, **kw: Any) -> nullcontext:  # type: ignore[type-arg]
            return nullcontext()

    tracer: Any = _NoopTracer()  # type: ignore[no-redef]


def _normalize_edge_names(
    edges: list[dict], normalized_entities: list[dict]
) -> list[dict]:
    """Normalize edge endpoint names and drop edges with unresolvable endpoints.

    Applies the same cleaning pipeline as the entity set (lowercase +
    determiner strip + lemmatize) to edge endpoint names, then validates
    both endpoints exist in the normalized entity set.  Edges referencing
    non-existent entities are dropped with a warning — they would fail
    silently in Sophia anyway. Endpoints whose entity was rejected as junk
    (pronouns, preposition-led phrases) fail the membership check and the
    edge is dropped with them at DEBUG, since the rejection was deliberate.
    """
    known_names = {e["name"] for e in normalized_entities}

    result: list[dict] = []
    for edge in edges:
        edge = dict(edge)  # don't mutate originals
        src = edge.get("source_name", "")
        tgt = edge.get("target_name", "")
        edge["source_name"] = clean_entity_name(src.lower(), original_name=src)
        edge["target_name"] = clean_entity_name(tgt.lower(), original_name=tgt)

        if (
            edge["source_name"] not in known_names
            or edge["target_name"] not in known_names
        ):
            # An endpoint that cleaned to nothing or to a junk name was
            # deliberately rejected upstream — that's routine, not a fault.
            junk_endpoint = any(
                not name or is_junk_entity_name(name)
                for name in (edge["source_name"], edge["target_name"])
            )
            log = logger.debug if junk_endpoint else logger.warning
            log(
                "Dropping edge %s -> %s: %s",
                edge["source_name"],
                edge["target_name"],
                (
                    "junk-rejected endpoint"
                    if junk_endpoint
                    else "endpoint not in normalized entity set"
                ),
            )
            continue
        result.append(edge)
    return result


def _ground_intent_cues(
    entities: list[dict], text: str, intent: CommunicativeIntent
) -> list[dict]:
    """Select the requested canonical cues only when backed by a text span."""
    query = intent.query
    names = (
        (query.anchor_name,) if isinstance(query, RelationIntent) else query.cue_names
    )
    requested = {name.casefold() for name in names}
    grounded = []
    for entity in entities:
        name = entity.get("name")
        start = entity.get("start")
        end = entity.get("end")
        if (
            not isinstance(name, str)
            or type(start) is not int
            or type(end) is not int
            or not 0 <= start < end <= len(text)
        ):
            continue
        if (
            start > 0
            and (text[start - 1].isalnum() or text[start - 1] == "_")
            or end < len(text)
            and (text[end].isalnum() or text[end] == "_")
        ):
            continue
        observed = text[start:end]
        norm_name = clean_entity_name(name.lower(), original_name=name)
        norm_observed = clean_entity_name(observed.lower(), original_name=observed)
        if norm_name == norm_observed and norm_name.casefold() in requested:
            grounded.append(entity)
    return normalize_entities(grounded, text)


class ProposalBuilder:
    """Builds structured proposals from conversation turns."""

    async def build(
        self,
        text: str,
        metadata: dict,
        *,
        correlation_id: str | None = None,
        llm_provider: str = "unknown",
        model: str = "unknown",
        confidence: float = 0.7,
    ) -> dict:
        """Build a structured proposal from text.

        Returns dict matching HermesProposalRequest schema.
        Injects ``metadata["pipeline"]`` with provider info and timing.

        Pipeline is parallelized where possible:
        1. NER extraction (must be first — entities needed downstream)
        2. In parallel: relation extraction + batch embed (entities + doc text)
        3. Batch embed edge phrases (needs relation extraction results)
        """
        proposal_id = str(uuid_mod.uuid4())
        now = datetime.now(UTC).isoformat()

        with (
            capture_extraction_failures() as failures,
            tracer.start_as_current_span(
                "proposal_builder.build",
                attributes={"proposal_id": proposal_id, "text_length": len(text)},
            ),
        ):
            t0 = time.monotonic()

            intent_relation_provider: str | None = None
            intent = None
            if "language_intent" in metadata:
                intent = CommunicativeIntent.model_validate_json(
                    json.dumps(metadata["language_intent"], allow_nan=False)
                )

            # Even a speech-only installation delivers the correlated proposal.
            # No configured extraction is distinct from a failed or empty search.
            skipped = not (
                ner_configured()
                or text_embeddings_configured()
                or get_env_value("RELATION_EXTRACTOR")
            )
            ner_provider = None if skipped else get_ner_provider()
            entities: list[dict]
            proposed_edges: list[dict] = []
            all_embeddings: list[dict]
            if skipped:
                entities, all_embeddings = [], []
                t_ner = t_rel = t_emb = time.monotonic()
            elif intent is not None:
                # A query supplies search cues, never candidate assertion edges.
                # Combined NER providers may calculate relations internally;
                # they are discarded and are never embedded or sent to Sophia.
                with tracer.start_as_current_span("proposal_builder.intent_cues"):
                    extracted = await self._run_ner(text)
                    entities = await asyncio.to_thread(
                        _ground_intent_cues, extracted, text, intent
                    )
                t_ner = t_rel = time.monotonic()
                with tracer.start_as_current_span("proposal_builder.intent_embedding"):
                    all_embeddings = await self._run_batch_embed(
                        [e["name"] for e in entities] + [text]
                    )
                t_emb = time.monotonic()
                intent_relation_provider = (
                    "combined_discarded"
                    if isinstance(ner_provider, OpenAICombinedExtractor)
                    else "not_requested"
                )
            elif isinstance(ner_provider, OpenAICombinedExtractor):
                # -- Combined pipeline: 1 LLM call + parallel embeddings --
                with tracer.start_as_current_span("proposal_builder.combined_ner_re"):
                    (
                        entities,
                        raw_edges,
                    ) = await ner_provider.extract_entities_and_relations(text)
                entities = await asyncio.to_thread(normalize_entities, entities, text)
                raw_edges = await asyncio.to_thread(
                    _normalize_edge_names, raw_edges, entities
                )
                t_ner = time.monotonic()

                # All embeddings in parallel: entities + doc + edges
                with tracer.start_as_current_span(
                    "proposal_builder.parallel_embed_all"
                ):
                    entity_names = [e["name"] for e in entities]
                    embed_texts = entity_names + [text]

                    all_embeddings, proposed_edges = await asyncio.gather(
                        self._run_batch_embed(embed_texts),
                        self._embed_edges(raw_edges),
                    )
                t_rel = t_emb = time.monotonic()
            else:
                # -- Legacy 3-step pipeline (separate providers) --
                # Step 1: NER
                with tracer.start_as_current_span("proposal_builder.ner"):
                    entities = await self._run_ner(text)
                entities = await asyncio.to_thread(normalize_entities, entities, text)
                t_ner = time.monotonic()

                # Step 2: relation extraction + entity/doc embeddings in parallel (legacy only)
                # Note: edge names normalized after relation extraction below
                with tracer.start_as_current_span(
                    "proposal_builder.parallel_extract_embed"
                ):
                    entity_names = [e["name"] for e in entities]
                    embed_texts = entity_names + [text]

                    rel_task = self._run_relation_extraction(text, entities)
                    emb_task = self._run_batch_embed(embed_texts)
                    raw_edges, all_embeddings = await asyncio.gather(rel_task, emb_task)
                raw_edges = await asyncio.to_thread(
                    _normalize_edge_names, raw_edges, entities
                )
                t_rel = time.monotonic()

                # Step 3: edge embeddings (needs relation results)
                with tracer.start_as_current_span("proposal_builder.edge_embedding"):
                    proposed_edges = await self._embed_edges(raw_edges)
                t_emb = time.monotonic()

            # Unpack embeddings: first N are entities, last one is document
            entity_embeddings = all_embeddings[: len(entities)]
            if len(entity_embeddings) != len(entities):
                record_extraction_failure("entity_embedding", "CountMismatch")
                logger.warning(
                    "Entity embedding count mismatch: %d entities vs %d embeddings",
                    len(entities),
                    len(entity_embeddings),
                )
            doc_embedding_result = (
                all_embeddings[len(entities)]
                if len(all_embeddings) > len(entities)
                else None
            )
            if doc_embedding_result is None and not skipped:
                record_extraction_failure("document_embedding", "MissingEmbedding")

            # Assemble proposed_nodes with their embeddings
            proposed_nodes = []
            for entity, emb in zip(entities, entity_embeddings):
                proposed_nodes.append(
                    {
                        "name": entity["name"],
                        "type": entity["type"],
                        "embedding": emb["embedding"],
                        "embedding_id": emb["embedding_id"],
                        "dimension": emb["dimension"],
                        "model": emb["model"],
                        "properties": {"start": entity["start"], "end": entity["end"]},
                    }
                )

            # Build pipeline metadata for experiment tracking
            pipeline = self._build_pipeline_metadata(
                ner_duration_ms=round((t_ner - t0) * 1000, 1),
                relation_duration_ms=round((t_rel - t_ner) * 1000, 1),
                embedding_duration_ms=round((t_emb - t_rel) * 1000, 1),
                total_duration_ms=round((t_emb - t0) * 1000, 1),
                entity_count=len(proposed_nodes),
                edge_count=len(proposed_edges),
                intent_relation_provider=intent_relation_provider,
                skipped=skipped,
            )
            if failures:
                pipeline["failures"] = failures

            # Merge pipeline into metadata (preserving existing keys)
            enriched_metadata = dict(metadata) if metadata else {}
            enriched_metadata["pipeline"] = pipeline

            return {
                "proposal_id": proposal_id,
                "correlation_id": correlation_id,
                "source_service": "hermes",
                "llm_provider": llm_provider,
                "model": model,
                "generated_at": now,
                "confidence": confidence,
                "raw_text": text,
                "proposed_nodes": proposed_nodes,
                "proposed_edges": proposed_edges,
                "document_embedding": doc_embedding_result,
                "metadata": enriched_metadata,
            }

    def _build_pipeline_metadata(
        self,
        *,
        ner_duration_ms: float,
        relation_duration_ms: float,
        embedding_duration_ms: float,
        total_duration_ms: float,
        entity_count: int,
        edge_count: int,
        intent_relation_provider: str | None = None,
        skipped: bool = False,
    ) -> dict:
        """Build pipeline metadata dict with provider info and timing."""
        if skipped:
            return {
                "status": "skipped",
                "reason": "not_configured",
                "entity_count": 0,
                "edge_count": 0,
                "total_duration_ms": total_duration_ms,
            }

        # Safely read provider names
        try:
            ner = get_ner_provider()
            ner_provider_name = getattr(ner, "name", type(ner).__name__)
        except Exception:
            ner_provider_name = "unknown"

        if intent_relation_provider is not None:
            relation_provider_name = intent_relation_provider
        else:
            try:
                rel = get_relation_extractor()
                relation_provider_name = getattr(rel, "name", type(rel).__name__)
            except Exception:
                relation_provider_name = "unknown"

        try:
            emb = get_embedding_provider()
            embedding_provider_name = emb.model_name
        except Exception:
            embedding_provider_name = "unknown"

        return {
            "ner_provider": ner_provider_name,
            "relation_provider": relation_provider_name,
            "embedding_provider": embedding_provider_name,
            "ner_duration_ms": ner_duration_ms,
            "relation_duration_ms": relation_duration_ms,
            "embedding_duration_ms": embedding_duration_ms,
            "total_duration_ms": total_duration_ms,
            "entity_count": entity_count,
            "edge_count": edge_count,
        }

    async def _run_ner(self, text: str) -> list[dict]:
        """Run NER extraction only (no embeddings)."""
        try:
            provider = get_ner_provider()
            entities = await provider.extract_entities(text)
            return entities or []
        except Exception as exc:
            record_extraction_failure("ner", type(exc).__name__)
            logger.warning("NER extraction failed, returning empty entities")
            return []

    async def _run_relation_extraction(
        self, text: str, entities: list[dict]
    ) -> list[dict]:
        """Run relation extraction only (no embeddings)."""
        if len(entities) < 2:
            return []
        try:
            extractor = get_relation_extractor()
            return await extractor.extract(text, entities)
        except Exception as exc:
            record_extraction_failure("relation", type(exc).__name__)
            logger.warning("Relation extraction failed, returning no edges")
            return []

    async def _run_batch_embed(self, texts: list[str]) -> list[dict]:
        """Batch embed a list of texts in a single API call."""
        if not texts:
            return []
        try:
            return await generate_embeddings_batch(texts)
        except Exception as exc:
            record_extraction_failure("embedding", type(exc).__name__)
            logger.warning("Batch embedding failed")
            return []

    async def _embed_edges(self, raw_edges: list[dict]) -> list[dict]:
        """Batch embed edge phrases and attach to edge dicts."""
        if not raw_edges:
            return []

        phrases = [
            f"{e['source_name']} {e['relation'].lower().replace('_', ' ')} {e['target_name']}"
            for e in raw_edges
        ]
        try:
            embeddings = await generate_embeddings_batch(phrases)
        except Exception as exc:
            record_extraction_failure("edge_embedding", type(exc).__name__)
            logger.warning(
                "Batch edge embedding failed, returning edges without embeddings"
            )
            return raw_edges

        if len(embeddings) != len(raw_edges):
            record_extraction_failure("edge_embedding", "CountMismatch")
            logger.warning(
                "Edge embedding count mismatch: %d edges vs %d embeddings",
                len(raw_edges),
                len(embeddings),
            )
            return raw_edges

        for edge, emb in zip(raw_edges, embeddings):
            edge["embedding"] = emb["embedding"]
            edge["model"] = emb["model"]

        return raw_edges
