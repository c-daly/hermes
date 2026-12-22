"""Redis transport for Sophia's contextual responses and pending experiences."""

import asyncio
import json
import logging
from dataclasses import dataclass, field
from typing import Any, Awaitable, Literal, cast

import redis.asyncio as redis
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

    async def send(self, serialized_envelope: str) -> int:
        """Push one already serialized envelope; failures propagate to the retry owner."""
        return await cast(
            Awaitable[int], self._redis.lpush(self.QUEUE_KEY, serialized_envelope)
        )

    async def close(self) -> None:
        await self._redis.aclose()
