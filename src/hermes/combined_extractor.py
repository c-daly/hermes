"""Combined NER + relation extraction in a single LLM call.

Reduces the proposal-building pipeline from 3 sequential round trips to 2
by merging entity extraction and relation extraction into one prompt.
The active provider is selected via env vars:

    NER_PROVIDER=combined  /  RELATION_EXTRACTOR=combined
"""

from __future__ import annotations

import json
import logging
import os
import re
from typing import Any


from hermes.extraction_outcomes import record_extraction_failure
from hermes.ner_provider import OpenAINERProvider
from hermes.relation_extractor import OpenAIRelationExtractor

logger = logging.getLogger(__name__)

# Singleton instance shared between NER and RE factory functions.
_combined_instance: OpenAICombinedExtractor | None = None


class OpenAICombinedExtractor:
    """Single-call extractor for both entities and relations.

    Satisfies both :class:`~hermes.ner_provider.NERProvider` and
    :class:`~hermes.relation_extractor.RelationExtractor` protocols so it
    can be used as a drop-in replacement for either.
    """

    name: str = "combined"

    def _build_system_prompt(self) -> str:
        """Build the system prompt. Entity types are NOT constrained: the
        2026-06-11 ablation (hermes#148) measured any type list suppressing
        type_accuracy ~4x and taxing entity/link F1 — and sophia classifies
        via centroid proximity, ignoring the proposal type field, so the
        constraint had no downstream consumer."""
        prompt = (
            "You are a combined named-entity recognition and relation extraction "
            "system for the LOGOS robotics ontology.\n\n"
            "Given input text, extract ALL named entities and ALL meaningful "
            "semantic relations between them in a SINGLE pass.\n\n"
        )

        prompt += (
            "## Output Format\n"
            "Return a JSON object with two keys:\n\n"
            "```json\n"
            "{\n"
            '  "entities": [\n'
            '    {"name": "...", "type": "...", "start": 0, "end": 5, "value": null, "unit": null}\n'
            "  ],\n"
            '  "relations": [\n'
            "    {\n"
            '      "source_name": "...",\n'
            '      "target_name": "...",\n'
            '      "relation": "UPPER_SNAKE_CASE",\n'
            '      "confidence": 0.9,\n'
            '      "bidirectional": false\n'
            "    }\n"
            "  ]\n"
            "}\n"
            "```\n\n"
            "## Rules\n"
            "- Extract each entity individually; never combine multiple entities "
            "with conjunctions like 'and', 'or', or commas into one name\n"
            "- Entity names must match the text exactly\n"
            "- start/end are character offsets into the input text\n"
            '- "type": a short lowercase category you choose for the entity\n'
            "- Prefer specific, contentful noun phrases; do NOT extract bare "
            "adjectives, pronouns, sentence fragments, or generic standalone nouns "
            "(e.g. 'structure', 'system', 'thing', 'result'); use the canonical "
            "noun-phrase surface form\n"
            '- Temporal entities (dates/times): set "value" to a '
            "normalized form, ISO-8601 where possible ('1943'->'1943', "
            "'March 1898'->'1898-03', 'the 1950s'->'195X'); \"unit\" is null\n"
            "- Quantitative entities (measurements/quantities): set "
            '"value" to the numeric magnitude and "unit" to the unit '
            "('10 km'->10/'km'; '5 mg'->5/'mg'); plain counts: \"unit\" is null\n"
            '- All other entities: "value" and "unit" are null\n'
            "- Relation source_name and target_name must exactly match an "
            "extracted entity name\n"
            "- Use specific UPPER_SNAKE_CASE relation labels (e.g. LOCATED_IN, "
            "PART_OF, WORKS_AT, FOUNDED_BY, CAPITAL_OF)\n"
            "- Only extract relations clearly supported by the text\n"
            "- confidence is a float 0\u20131\n"
            "- If no entities or relations are found, return empty arrays\n\n"
        )

        prompt += self._known_relations_section()
        prompt += "Return ONLY valid JSON, no other text."

        return prompt

    @staticmethod
    def _known_relations_section() -> str:
        """Closed-vocabulary clause for the RE step (H5, hermes#140).

        Injects the current match-before-mint predicate vocabulary so the
        model reuses an existing relation instead of minting a near-duplicate
        -- the source-side lever for relation over-generation (the df=1
        problem), validated by the NER/RE bake-off (logos-experiments#38).

        Fail-soft: an empty or unavailable vocabulary yields no clause, so the
        prompt degrades to the open form rather than raising. Bounded by
        ``RE_VOCAB_CAP`` (default 150) because the live vocabulary can hold
        thousands of surfaces; the cap keeps prompt tokens in check and, as
        consolidation shrinks the vocabulary below it, the full clean set is
        injected automatically. The window is ranked by graph usage
        (``edge_count`` from Sophia's relation snapshot, via
        ``get_relation_counts``) so the capped slice shows the model the
        reusable core rather than an alphabetical prefix.
        """
        try:
            from hermes.predicate_resolver import (
                get_predicate_vocabulary,
                get_relation_counts,
            )

            known = get_predicate_vocabulary().known()
            counts = get_relation_counts()
        except Exception:
            logger.warning("H5: predicate vocabulary unavailable; using open RE prompt")
            return ""

        if not known:
            return ""

        try:
            cap = max(0, int(os.getenv("RE_VOCAB_CAP", "150")))
        except ValueError:
            logger.warning(
                "H5: invalid RE_VOCAB_CAP=%r; using default 150",
                os.getenv("RE_VOCAB_CAP"),
            )
            cap = 150
        # Rank by graph usage (Sophia's snapshot edge_count) so the capped
        # window advertises the reusable core, not an alphabetical slice;
        # surfaces without a count (e.g. just minted in-process) rank last.
        # Alphabetical tiebreak keeps the clause deterministic.
        vocab = sorted(known, key=lambda s: (-counts.get(s, 0), s))[:cap]
        if not vocab:  # cap sliced everything away -> open prompt, not an empty clause
            return ""
        return (
            "## Known Relations\n"
            "Prefer an existing predicate from this list when one fits the "
            "meaning; only mint a NEW UPPER_SNAKE_CASE label when none of "
            "these applies:\n"
            f"{', '.join(vocab)}\n\n"
        )

    async def extract_entities_and_relations(
        self, text: str
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        """Extract entities and relations in a single LLM call.

        Returns:
            Tuple of (entities, relations) where each is a list of dicts.
        """
        from hermes.llm import generate_completion

        system_prompt = self._build_system_prompt()

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": text},
        ]

        try:
            result = await generate_completion(
                messages=messages,
                temperature=0.0,
                max_tokens=4096,
                metadata={"scenario": "combined_ner_re"},
            )
        except Exception as exc:
            record_extraction_failure("combined", type(exc).__name__)
            logger.warning("Combined NER+RE extraction failed, falling back to empty")
            return [], []

        content = result.get("choices", [{}])[0].get("message", {}).get("content", "")

        # Free typing (hermes#148): the extractor's chosen categories pass
        # through unfiltered; sophia classifies by centroid.
        return self._parse_combined_response(content, text)

    # -- Protocol compat: NERProvider ------------------------------------

    async def extract_entities(self, text: str) -> list[dict]:
        """NERProvider protocol -- extracts entities only."""
        entities, _ = await self.extract_entities_and_relations(text)
        return entities

    # -- Protocol compat: RelationExtractor ------------------------------

    async def extract(self, text: str, entities: list[dict]) -> list[dict]:
        """RelationExtractor protocol -- extracts relations only.

        Note: *entities* is accepted for protocol compat but is ignored;
        this method re-extracts entities internally so it can be used
        standalone.  The combined pipeline in ProposalBuilder calls
        ``extract_entities_and_relations`` directly to avoid the double call.
        """
        _, relations = await self.extract_entities_and_relations(text)
        return relations

    # -- Parsing ---------------------------------------------------------

    @staticmethod
    def _parse_combined_response(
        content: str,
        original_text: str,
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        """Parse the combined JSON response into (entities, relations)."""
        data = _extract_json(content)
        if data is None:
            return [], []

        entities = OpenAINERProvider._parse_response(
            json.dumps({"entities": data.get("entities", [])}),
            original_text,
            coerce_unknown_types=False,
        )

        entity_names = {e["name"] for e in entities}
        relations = OpenAIRelationExtractor._parse_response(
            json.dumps({"relations": data.get("relations", [])}),
            entity_names,
        )

        return entities, relations


def _extract_json(content: str) -> dict[str, Any] | None:
    """Try to parse JSON from raw content or markdown fences."""
    try:
        return json.loads(content)  # type: ignore[no-any-return]
    except json.JSONDecodeError:
        pass

    match = re.search(r"```(?:json)?\s*(.*?)```", content, re.DOTALL)
    if match:
        try:
            return json.loads(match.group(1))  # type: ignore[no-any-return]
        except json.JSONDecodeError:
            pass

    logger.warning("Failed to parse combined NER+RE response")
    record_extraction_failure("combined", "JSONDecodeError")
    return None


def get_combined_instance() -> OpenAICombinedExtractor:
    """Return the shared combined extractor singleton."""
    global _combined_instance
    if _combined_instance is None:
        _combined_instance = OpenAICombinedExtractor()
    return _combined_instance
