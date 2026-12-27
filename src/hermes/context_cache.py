"""Redis transport for Sophia's contextual responses and pending experiences."""

import asyncio
import json
import logging
from dataclasses import dataclass, field
from typing import Any, Awaitable, Literal, cast

import redis.asyncio as redis
from logos_events.language import (
    MAX_DECISION_BYTES,
    LanguageDecision,
    decision_key,
    first_decision_id,
)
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


@dataclass(frozen=True)
class ContextSnapshot:
    items: list[dict[str, Any]] = field(default_factory=list)
    generation: str | None = None
    status: Literal["hit", "miss", "unavailable", "not_requested"] = "miss"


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

    def __init__(self, redis_config: RedisConfig, read_timeout: float = 0.2) -> None:
        self._redis = redis.from_url(
            redis_config.url, socket_connect_timeout=0.5, socket_timeout=0.5
        )
        self._read_timeout = read_timeout

    async def read_context(self, conversation_id: str) -> ContextSnapshot:
        """Read context and its generation atomically within a bounded deadline."""
        try:
            raw, generation = await asyncio.wait_for(
                self._redis.mget(
                    [
                        f"{self.CONTEXT_PREFIX}{conversation_id}",
                        f"{self.GENERATION_PREFIX}{conversation_id}",
                    ]
                ),
                timeout=self._read_timeout,
            )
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
        except (RedisError, OSError, TimeoutError, ValueError, TypeError) as exc:
            logger.debug("Context cache read failed: %s", type(exc).__name__)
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
