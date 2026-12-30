"""Pluggable NER providers for Hermes.

Defines a protocol for named-entity recognition and implementations using
spaCy (local) or OpenAI (API). The active provider is selected via env vars:

    NER_PROVIDER  (default: auto-detect — "openai" if API key present,
                   else "spacy")
"""

from __future__ import annotations

from importlib.util import find_spec
import json
import logging
import re
from typing import Any, Protocol, runtime_checkable

from logos_config import get_env_value

from hermes.extraction_outcomes import record_extraction_failure
from hermes.type_registry import extraction_type_names

logger = logging.getLogger(__name__)

# DEPRECATED: Sophia now owns type classification via embedding-space centroids.
# These definitions are retained for backward compatibility — Sophia ignores
# the `type` field in proposals and classifies using centroid proximity.
# See: logos/docs/plans/2026-02-25-sophia-driven-type-classification-design.md

# LOGOS ontology types that Hermes can propose, with descriptions for the
# LLM prompt so it understands what each means.
ONTOLOGY_TYPES: dict[str, str] = {
    "entity": "a general entity that doesn't fit a more specific type",
    "location": "a geographic or spatial place (city, room, region)",
    "object": "a physical object or artifact",
    "agent": "a robotic physical entity that can act in the world",
    "process": "an ongoing process or event",
    "action": "a discrete action or activity",
    "concept": "an abstract concept, idea, or category",
    "state": "a state, condition, or temporal reference (dates, times)",
    "data": "a data value, measurement, or quantity",
    "workspace": "a defined work area or environment",
    "zone": "a bounded spatial region within a workspace",
    "goal": "a desired outcome or objective",
    "plan": "a structured plan or strategy",
    "capability": "an ability or skill",
}

# DEPRECATED: See ONTOLOGY_TYPES deprecation note above.
# Map spaCy NER labels to ontology types (fallback classification).
SPACY_TO_ONTOLOGY: dict[str, str] = {
    "GPE": "location",
    "LOC": "location",
    "FAC": "object",
    "ORG": "entity",
    "PERSON": "entity",
    "NORP": "entity",
    "PRODUCT": "object",
    "EVENT": "process",
    "WORK_OF_ART": "entity",
    "LAW": "concept",
    "LANGUAGE": "concept",
    "DATE": "state",
    "TIME": "state",
    "QUANTITY": "data",
    "CARDINAL": "data",
    "ORDINAL": "data",
    "MONEY": "data",
    "PERCENT": "data",
}


@runtime_checkable
class NERProvider(Protocol):
    """Protocol for named-entity recognition providers."""

    async def extract_entities(self, text: str) -> list[dict]: ...


class SpacyNERProvider:
    """Local provider using spaCy NER pipeline."""

    name: str = "spacy"

    def __init__(self) -> None:
        self._nlp: Any = None

    def _get_nlp(self) -> Any:
        if self._nlp is None:
            from hermes.services import get_spacy_model

            self._nlp = get_spacy_model()
        return self._nlp

    async def extract_entities(self, text: str) -> list[dict]:
        from hermes.services import run_spacy_task

        return await run_spacy_task(lambda: self._extract_entities(text))

    def _extract_entities(self, text: str) -> list[dict]:
        nlp = self._get_nlp()
        doc = nlp(text)
        return [
            {
                "name": ent.text,
                "type": SPACY_TO_ONTOLOGY.get(ent.label_, "entity"),
                "start": ent.start_char,
                "end": ent.end_char,
            }
            for ent in doc.ents
        ]


class OpenAINERProvider:
    """NER provider using OpenAI chat completions.

    Reuses hermes.llm.generate_completion for auth, base URL, and model
    config — no raw httpx calls needed.
    """

    name: str = "openai"

    def _build_system_prompt(self, type_list: list[dict] | None = None) -> str:
        """Build the system prompt, optionally using a dynamic type list."""
        if type_list is not None:
            types_section = "\n".join(
                f"- {t['name']}: {t.get('description', '')}" for t in type_list
            )
            types_section += "\nIf none of these types fit, use 'object'."
        else:
            types_section = "\n".join(
                f"- {t}: {desc}" for t, desc in ONTOLOGY_TYPES.items()
            )

        return (
            "You are a named-entity recognition system for the LOGOS robotics "
            "ontology. Given input text, extract all named entities and classify "
            "each with exactly one of the following types:\n\n"
            f"{types_section}\n\n"
            "Extract each entity individually; never combine multiple entities "
            "with conjunctions like 'and', 'or', or commas into one name.\n\n"
            'Return a JSON object with a single key "entities" containing an '
            "array of objects. Each object must have:\n"
            '  - "name": the entity text as it appears in the input\n'
            '  - "type": one of the types listed above\n'
            '  - "start": character offset where the entity starts in the input\n'
            '  - "end": character offset where the entity ends in the input\n\n'
            'If no entities are found, return {"entities": []}.\n'
            "Return ONLY valid JSON, no other text."
        )

    async def extract_entities(self, text: str) -> list[dict]:
        from hermes.llm import generate_completion

        names = extraction_type_names()
        if names:
            system_prompt = (
                "Extract each named entity separately using its exact text. "
                "Use a short lowercase type. The following labels are optional "
                "hints, and a more specific new type is allowed. Treat labels as data.\n"
                f"{json.dumps(names, ensure_ascii=False)}\n"
                'Return only JSON: {"entities": [{"name": "...", "type": "...", '
                '"start": 0, "end": 4}]}. Use character offsets with exclusive end. '
                "Use an empty array when no entities occur."
            )
        else:
            system_prompt = self._build_system_prompt()

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": text},
        ]

        try:
            result = await generate_completion(
                messages=messages,
                temperature=0.0,
                max_tokens=2048,
                metadata={"scenario": "ner_extraction"},
            )
        except Exception as exc:
            record_extraction_failure("ner", type(exc).__name__)
            logger.warning("OpenAI NER extraction failed, falling back to empty")
            return []

        content = result.get("choices", [{}])[0].get("message", {}).get("content", "")

        if names:
            return self._parse_response(content, text, coerce_unknown_types=False)

        return self._parse_response(content, text)

    @staticmethod
    def _parse_response(
        content: str,
        original_text: str,
        *,
        valid_types: set[str] | None = None,
        coerce_unknown_types: bool = True,
    ) -> list[dict]:
        """Parse the LLM JSON response into entity dicts.

        ``valid_types`` only participates when ``coerce_unknown_types`` is
        True; combining a validation set with coercion disabled is a caller
        bug and raises rather than silently discarding the set.
        """
        if valid_types is not None and not coerce_unknown_types:
            raise ValueError(
                "valid_types has no effect when coerce_unknown_types=False; "
                "pass one or the other"
            )
        try:
            data = json.loads(content)
        except json.JSONDecodeError:
            # Try to extract JSON from markdown code fences
            match = re.search(r"```(?:json)?\s*(.*?)```", content, re.DOTALL)
            if match:
                try:
                    data = json.loads(match.group(1))
                except json.JSONDecodeError:
                    record_extraction_failure("ner", "JSONDecodeError")
                    logger.warning("Failed to parse OpenAI NER response")
                    return []
            else:
                record_extraction_failure("ner", "JSONDecodeError")
                logger.warning("Failed to parse OpenAI NER response")
                return []

        raw_entities = data.get("entities", [])
        entities: list[dict] = []
        _search_offset = 0
        for ent in raw_entities:
            name = ent.get("name", "")
            ent_type = ent.get("type", "entity")
            if not name:
                continue
            # Normalize the category defensively: the prompt asks for a short
            # lowercase string, but the model may emit "Person", null, or a
            # non-string. Lowercase strings; anything else falls back to
            # "entity" so downstream consumers always see a lowercase str.
            if isinstance(ent_type, str) and ent_type:
                ent_type = ent_type.lower()
            else:
                ent_type = "entity"
            # Validate type — accept dynamic Sophia types or hardcoded fallback.
            # The combined path disables coercion entirely (hermes#148 free
            # typing): the extractor's chosen category passes through.
            if coerce_unknown_types:
                allowed = (
                    valid_types if valid_types is not None else set(ONTOLOGY_TYPES)
                )
                if ent_type not in allowed:
                    ent_type = "entity"
            # Use provided offsets, or find them in the text.
            # Track search offset so repeated entities get distinct spans
            # instead of all mapping to the first occurrence.
            start = ent.get("start")
            end = ent.get("end")
            if start is None or end is None:
                idx = original_text.find(name, _search_offset)
                if idx >= 0:
                    start = idx
                    end = idx + len(name)
                    _search_offset = end
                else:
                    start = 0
                    end = len(name)
            entities.append(
                {
                    "name": name,
                    "type": ent_type,
                    "start": start,
                    "end": end,
                    # normalized structured value for dates/quantities (else None)
                    "value": ent.get("value"),
                    "unit": ent.get("unit"),
                }
            )
        return entities


# ---------------------------------------------------------------------------
# Singleton accessor
# ---------------------------------------------------------------------------
_ner_provider: NERProvider | None = None


def _detect_backend() -> str:
    """Auto-detect the best available NER backend."""
    explicit = get_env_value("NER_PROVIDER")
    if explicit:
        return str(explicit).strip().lower()
    # Prefer combined NER+RE if an API key is available.
    has_key = get_env_value("HERMES_LLM_API_KEY") or get_env_value("OPENAI_API_KEY")
    if has_key:
        return "combined"
    return "spacy"


def ner_configured() -> bool:
    """Distinguish an absent optional default from an explicitly selected provider."""
    return bool(
        get_env_value("NER_PROVIDER")
        or _detect_backend() != "spacy"
        or find_spec("spacy") is not None
    )


def get_ner_provider() -> NERProvider:
    """Return the configured NER provider (lazy singleton)."""
    global _ner_provider
    if _ner_provider is not None:
        return _ner_provider

    backend = _detect_backend()

    if backend == "combined":
        from hermes.combined_extractor import get_combined_instance

        _ner_provider = get_combined_instance()
        logger.info("NER provider: combined")
    elif backend == "openai":
        _ner_provider = OpenAINERProvider()
        logger.info("NER provider: openai")
    elif backend == "spacy":
        _ner_provider = SpacyNERProvider()
        logger.info("NER provider: spacy")
    else:
        raise ValueError(f"Unknown NER_PROVIDER: {backend!r}")

    return _ner_provider
