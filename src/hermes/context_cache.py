"""Redis transport for Sophia's contextual responses and pending experiences."""

import asyncio
import json
import logging
import re
from dataclasses import dataclass, field, replace
from typing import Any, Awaitable, Literal, cast

import redis.asyncio as redis
from logos_events.language import (
    MAX_DECISION_BYTES,
    Generation,
    LanguageDecision,
    decision_key,
    first_decision_id,
    user_generation,
    user_observation_id,
)
from pydantic import AwareDatetime, BaseModel, ConfigDict, Field
from redis.exceptions import RedisError

try:
    from logos_config import RedisConfig  # type: ignore[attr-defined]
except (ImportError, AttributeError):
    import os

    class RedisConfig:  # type: ignore[no-redef]
        """Minimal stub when logos_config lacks RedisConfig."""

        def __init__(self) -> None:
            self.url = os.environ.get("REDIS_URL", "redis://localhost:6379/0")


logger = logging.getLogger(__name__)


class RecalledSpeech(BaseModel):
    """A bounded quotation of a prior utterance, with its original attribution."""

    model_config = ConfigDict(strict=True, extra="forbid")

    event_id: str = Field(min_length=1)
    sequence: int = Field(gt=0)
    source: Literal["hermes"]
    role: Literal["user", "assistant"]
    occurred_at: AwareDatetime
    text: str = Field(max_length=1024, pattern=r"\S")
    truncated: bool


class Recollection(BaseModel):
    """Direct AM result. Its originating turn can differ from the latest graph result."""

    model_config = ConfigDict(strict=True, extra="forbid")

    relation: Literal["recollection"]
    evidence_status: Literal["unverified"]
    cue_event_id: str
    request_id: str = Field(min_length=1)
    occurred_at: AwareDatetime
    generation: Generation
    evidence: list[RecalledSpeech] = Field(max_length=3)

    def matches(self, conversation_id: str) -> bool:
        return (
            self.cue_event_id == user_observation_id(conversation_id, self.request_id)
            and self.generation
            == user_generation(conversation_id, self.request_id, self.occurred_at)
            and all(
                quote.event_id != self.cue_event_id
                and quote.occurred_at <= self.occurred_at
                for quote in self.evidence
            )
        )


@dataclass(frozen=True)
class ContextSnapshot:
    """Keep the graph read intact even when direct recall supplies the only evidence."""

    items: list[dict[str, Any]] = field(default_factory=list)
    generation: str | None = None
    status: Literal["hit", "miss", "unavailable", "not_requested"] = "miss"
    recollection: Recollection | None = None
    am_status: Literal[
        "not_requested", "miss", "empty", "hit", "invalid", "stale", "unavailable"
    ] = "not_requested"

    @property
    def context_status(self) -> str:
        return "hit" if self.am_status == "hit" else self.status

    @property
    def context_generation(self) -> str | None:
        if self.generation is None and self.am_status == "hit" and self.recollection:
            return str(self.recollection.generation)
        return self.generation

    @property
    def recorded_items(self) -> list[dict[str, Any]]:
        """Preserve provenance in the delivery record, outside the prompt."""
        if self.recollection is None or not self.recollection.evidence:
            return self.items
        return [
            *self.items,
            {
                "kind": "association",
                "association": self.recollection.model_dump(mode="json"),
            },
        ]

    def provider_record(self) -> dict[str, Any]:
        """Record what was available without crediting AM evidence to the graph."""
        record: dict[str, Any] = {
            "context": self.recorded_items,
            "context_generation": self.context_generation,
            "context_status": self.context_status,
        }
        if self.am_status != "not_requested":
            record.update(
                graph_context_read_status=self.status,
                am_context_read_status=self.am_status,
                am_context_generation=(
                    self.recollection.generation if self.recollection else None
                ),
            )
        return record


@dataclass(frozen=True)
class DecisionSnapshot:
    decision: LanguageDecision | None = None
    status: Literal[
        "hit", "missing", "unavailable", "invalid", "stale", "not_requested", "disabled"
    ] = "missing"


class ContextCache:
    """Read context opportunistically and deliver versioned queue entries.

    Construction performs no network I/O. The asynchronous Redis client can
    reconnect after an initial connection failure or a later interruption.
    """

    QUEUE_KEY = "sophia:proposals:pending"
    CONTEXT_PREFIX = "sophia:context:"
    GENERATION_PREFIX = "sophia:context-generation:"
    RECOLLECTION_PREFIX = "sophia:recollection:"

    def __init__(self, redis_config: RedisConfig, read_timeout: float = 0.2) -> None:
        self._redis = redis.from_url(
            redis_config.url, socket_connect_timeout=0.5, socket_timeout=0.5
        )
        self._read_timeout = read_timeout

    async def read_context(
        self, conversation_id: str, *, life_id: str | None = None
    ) -> ContextSnapshot:
        """Sample available graph and optional direct AM context in one bounded read."""
        keys = [
            f"{self.CONTEXT_PREFIX}{conversation_id}",
            f"{self.GENERATION_PREFIX}{conversation_id}",
        ]
        if life_id:
            scope = json.dumps([life_id, conversation_id], separators=(",", ":"))
            keys.append(self.RECOLLECTION_PREFIX + scope)
        try:
            raw, generation, *direct = await asyncio.wait_for(
                self._redis.mget(keys),
                timeout=self._read_timeout,
            )
        except (RedisError, OSError, TimeoutError, ValueError, TypeError) as exc:
            logger.debug("Context cache read failed: %s", type(exc).__name__)
            return ContextSnapshot(
                status="unavailable",
                am_status="unavailable" if life_id else "not_requested",
            )

        graph = self._graph_snapshot(raw, generation)
        if not life_id:
            return graph
        if not direct or direct[0] is None:
            return replace(graph, am_status="miss")
        try:
            recall = Recollection.model_validate_json(direct[0])
            if not recall.matches(conversation_id):
                return replace(graph, am_status="invalid")
        except (ValueError, TypeError, OverflowError) as exc:
            logger.debug("Invalid AM context: %s", type(exc).__name__)
            return replace(graph, am_status="invalid")
        # An assistant-stage update belongs to the same turn as its user cue.
        # A later turn's graph result supersedes older quotes.
        if (
            graph.generation
            and re.fullmatch(r"[0-9]{20}:[0-9a-f]{64}:[0-9]{2}", graph.generation)
            and graph.generation[:-2] > recall.generation[:-2]
        ):
            return replace(graph, am_status="stale")
        return replace(
            graph, recollection=recall, am_status="hit" if recall.evidence else "empty"
        )

    @staticmethod
    def _graph_snapshot(raw: Any, generation: Any) -> ContextSnapshot:
        try:
            if raw is None:
                return ContextSnapshot()
            items = json.loads(raw)
            if not isinstance(items, list) or not all(
                isinstance(item, dict) for item in items
            ):
                raise ValueError("invalid context list")
            if isinstance(generation, bytes):
                generation = generation.decode("utf-8")
            if generation is not None and not isinstance(generation, str):
                raise ValueError("invalid context generation")
            return ContextSnapshot(items, generation, "hit")
        except (ValueError, TypeError, RecursionError) as exc:
            logger.debug("Invalid graph context: %s", type(exc).__name__)
            return ContextSnapshot(status="unavailable")

    async def get_context(self, conversation_id: str) -> list[dict[str, Any]]:
        """Return only the context items for callers that do not need provenance."""
        return (await self.read_context(conversation_id)).items

    async def read_language_decision(
        self,
        life_id: str,
        conversation_id: str,
        request_id: str,
        user_event_id: str,
        user_generation: str,
    ) -> DecisionSnapshot:
        """Read one exact first-decision projection without waiting for cognition."""
        try:
            key = decision_key(life_id, conversation_id, request_id, user_generation)
        except ValueError:
            return DecisionSnapshot(status="invalid")
        try:
            # GETRANGE's end is inclusive, so the extra byte detects an oversized
            # projection without downloading its full contents.
            raw = await asyncio.wait_for(
                self._redis.getrange(key, 0, MAX_DECISION_BYTES),
                timeout=self._read_timeout,
            )
        except (RedisError, OSError, TimeoutError) as exc:
            logger.debug("Language decision read failed: %s", type(exc).__name__)
            return DecisionSnapshot(status="unavailable")
        if not raw:
            return DecisionSnapshot()
        try:
            if isinstance(raw, str):
                raw = raw.encode("utf-8")
            if not isinstance(raw, bytes) or len(raw) > MAX_DECISION_BYTES:
                return DecisionSnapshot(status="invalid")
            decision = LanguageDecision.model_validate_json(raw)
            if decision.canonical_json().encode("utf-8") != raw:
                return DecisionSnapshot(status="invalid")
        except (ValueError, TypeError):
            return DecisionSnapshot(status="invalid")
        if (
            decision.life_id != life_id
            or decision.conversation_id != conversation_id
            or decision.request_id != request_id
            or decision.user_event_id != user_event_id
            or decision.user_generation != user_generation
            or decision.decision_id
            != first_decision_id(life_id, conversation_id, request_id, user_generation)
            or decision.supersedes is not None
        ):
            return DecisionSnapshot(status="stale")
        return DecisionSnapshot(decision, "hit")

    async def send(self, serialized_envelope: str) -> int:
        """Push one already serialized envelope; failures propagate to the retry owner."""
        return await cast(
            Awaitable[int], self._redis.lpush(self.QUEUE_KEY, serialized_envelope)
        )

    async def close(self) -> None:
        await self._redis.aclose()
