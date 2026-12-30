"""Correlated turn delivery to Sophia over the existing Redis queue."""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import time
import uuid
from dataclasses import asdict, dataclass, replace
from datetime import UTC, datetime
from typing import Any, Awaitable, Callable, Literal

from logos_config import get_env_value
from opentelemetry import metrics, trace
from opentelemetry.trace import SpanContext, StatusCode

from hermes.cognitive_inspection import CognitiveInspection, DeliveryIdentity
from hermes.context_cache import ContextCache
from hermes.proposal_builder import ProposalBuilder

logger = logging.getLogger(__name__)
tracer = trace.get_tracer(__name__)
meter = metrics.get_meter(__name__)
_enqueue_delay = meter.create_histogram(
    "hermes.delivery.queue_delay",
    unit="ms",
    description="Time in the local delivery queue",
)
_enqueue_attempts = meter.create_counter(
    "hermes.delivery.enqueue_attempts", unit="{attempt}"
)

ExperienceKind = Literal[
    "observation", "context", "output", "proposal", "processing_result"
]
DEFAULT_PENDING_BYTES = 64 * 1024 * 1024
DEFAULT_MAX_EXTRACTIONS = 32


class ExperienceDeliveryRejected(Exception):
    """A raw experience could not be accepted into the local delivery queue."""

    def __init__(self, event_id: str) -> None:
        self.event_id = event_id
        super().__init__(f"Experience delivery unavailable (event_id={event_id})")


def normalize_conversation_id(metadata: dict[str, Any], request_id: str) -> str:
    """Prefer an explicit conversation identifier, then the legacy session ID."""
    for key in ("conversation_id", "session_id"):
        value = metadata.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    return request_id


@dataclass(frozen=True)
class DeliveryEnvelope:
    version: int
    id: str
    event_id: str
    kind: Literal["experience", "proposal"]
    experience_kind: ExperienceKind
    conversation_id: str
    request_id: str
    source: Literal["hermes"]
    role: str
    occurred_at: str
    produced_at: str | None
    related_event_ids: list[str]
    payload: dict[str, Any]
    created_at: str
    generation: str | None

    def serialize(self) -> str:
        return json.dumps(asdict(self), ensure_ascii=True, allow_nan=False)


@dataclass(frozen=True)
class TurnIdentity:
    conversation_id: str
    request_id: str
    started_us: int
    request_token: str

    @classmethod
    def create(
        cls, request_id: str, metadata: dict[str, Any], started_us: int | None = None
    ) -> TurnIdentity:
        request_id = request_id.strip() or str(uuid.uuid4())
        conversation_id = normalize_conversation_id(metadata, request_id)
        canonical_pair = json.dumps(
            [conversation_id, request_id], ensure_ascii=False, separators=(",", ":")
        )
        token = hashlib.sha256(canonical_pair.encode("utf-8")).hexdigest()
        return cls(
            conversation_id,
            request_id,
            started_us if started_us is not None else time.time_ns() // 1000,
            token,
        )

    @property
    def received_at(self) -> datetime:
        return datetime.fromtimestamp(self.started_us / 1_000_000, UTC)

    def event_id(self, stage: str) -> str:
        return str(
            uuid.uuid5(uuid.NAMESPACE_URL, f"hermes:{self.request_token}:{stage}")
        )

    def generation(self, role: Literal["user", "assistant"]) -> str:
        stage = 0 if role == "user" else 1
        return f"{self.started_us:020d}:{self.request_token}:{stage:02d}"

    def envelope(
        self,
        stage: str,
        experience_kind: ExperienceKind,
        role: str,
        payload: dict[str, Any],
        *,
        occurred_at: datetime,
        produced_at: datetime | None = None,
        related_event_ids: list[str] | None = None,
        generation: str | None = None,
    ) -> DeliveryEnvelope:
        return DeliveryEnvelope(
            version=1,
            id=str(uuid.uuid4()),
            event_id=self.event_id(stage),
            kind="proposal" if experience_kind == "proposal" else "experience",
            experience_kind=experience_kind,
            conversation_id=self.conversation_id,
            request_id=self.request_id,
            source="hermes",
            role=role,
            occurred_at=occurred_at.isoformat(),
            produced_at=produced_at.isoformat() if produced_at is not None else None,
            related_event_ids=list(related_event_ids or []),
            payload=payload,
            created_at=datetime.now(UTC).isoformat(),
            generation=generation,
        )


@dataclass(frozen=True)
class PendingDelivery:
    identity: DeliveryIdentity
    serialized: str
    size_bytes: int
    queued_at: float
    parent: SpanContext


class DeliveryQueue:
    """Supervise FIFO delivery and retry the exact envelope until Redis acknowledges it."""

    def __init__(
        self,
        send: Callable[[str], Awaitable[int]],
        *,
        retry_delay: float = 0.1,
        max_retry_delay: float = 2.0,
        send_timeout: float = 1.0,
        max_pending_bytes: int = DEFAULT_PENDING_BYTES,
        inspection: CognitiveInspection | None = None,
    ) -> None:
        if max_pending_bytes <= 0:
            raise ValueError("max_pending_bytes must be positive")
        self._send = send
        self._retry_delay = retry_delay
        self._max_retry_delay = max_retry_delay
        self._send_timeout = send_timeout
        self._queue: asyncio.Queue[PendingDelivery] = asyncio.Queue()
        self._pending: dict[str, DeliveryIdentity] = {}
        self._pending_bytes = 0
        self._max_pending_bytes = max_pending_bytes
        self._task: asyncio.Task[None] | None = None
        self._accepting = True
        self._inspection = inspection

    def start(self) -> None:
        if self._task is None:
            self._task = asyncio.create_task(self._run(), name="experience-delivery")

    @property
    def pending_bytes(self) -> int:
        """Serialized bytes retained until Redis acknowledges each envelope."""
        return self._pending_bytes

    def submit(self, envelope: DeliveryEnvelope) -> bool:
        """Accept a serialized event locally without waiting on Redis."""
        identity = DeliveryIdentity.from_envelope(envelope)
        if not self._accepting or self._task is None or self._task.done():
            self._observe(identity, "rejected", reason="delivery unavailable")
            logger.error(
                "Experience delivery unavailable: event_id=%s", envelope.event_id
            )
            return False
        if envelope.id in self._pending:
            self._observe(identity, "already_pending")
            return True
        try:
            serialized = envelope.serialize()
        except (TypeError, ValueError):
            self._observe(identity, "rejected", reason="serialization failed")
            logger.error(
                "Experience serialization failed: event_id=%s", envelope.event_id
            )
            return False
        size_bytes = len(
            serialized
        )  # serialize() emits ASCII JSON, one byte per character.
        if size_bytes > self._max_pending_bytes - self._pending_bytes:
            self._observe(
                identity, "rejected", reason="pending byte capacity exhausted"
            )
            logger.error(
                "Experience delivery capacity exhausted: event_id=%s event_bytes=%d pending_bytes=%d limit_bytes=%d",
                envelope.event_id,
                size_bytes,
                self._pending_bytes,
                self._max_pending_bytes,
            )
            return False
        self._pending[envelope.id] = identity
        self._pending_bytes += size_bytes
        self._queue.put_nowait(
            PendingDelivery(
                identity,
                serialized,
                size_bytes,
                time.monotonic(),
                trace.get_current_span().get_span_context(),
            )
        )
        self._observe(identity, "queued")
        return True

    def _observe(
        self,
        identity: DeliveryIdentity,
        outcome: str,
        *,
        attempt: int | None = None,
        reason: str | None = None,
    ) -> None:
        if self._inspection is not None:
            self._inspection.capture_delivery(
                identity, outcome, attempt=attempt, reason=reason
            )

    async def _run(self) -> None:
        while True:
            delivery = await self._queue.get()
            delay = self._retry_delay
            attempt = 0
            while True:
                attempt += 1
                try:
                    with tracer.start_as_current_span(
                        "hermes.delivery.enqueue",
                        context=trace.set_span_in_context(
                            trace.NonRecordingSpan(delivery.parent)
                        ),
                        record_exception=False,
                        set_status_on_exception=False,
                    ) as span:
                        span.set_attribute("logos.event_id", delivery.identity.event_id)
                        span.set_attribute(
                            "logos.request_id", delivery.identity.request_id[:128]
                        )
                        span.set_attribute(
                            "logos.conversation_id",
                            delivery.identity.conversation_id[:128],
                        )
                        span.set_attribute("delivery.attempt", attempt)
                        queue_delay = (time.monotonic() - delivery.queued_at) * 1000
                        span.set_attribute("delivery.queue_delay_ms", queue_delay)
                        _enqueue_delay.record(queue_delay)
                        try:
                            acknowledgement = await asyncio.wait_for(
                                self._send(delivery.serialized),
                                timeout=self._send_timeout,
                            )
                            if acknowledgement < 1:
                                raise RuntimeError("LPUSH did not acknowledge delivery")
                        except BaseException as error:
                            span.set_status(StatusCode.ERROR, type(error).__name__)
                            _enqueue_attempts.add(1, {"outcome": "failed"})
                            raise
                        else:
                            _enqueue_attempts.add(1, {"outcome": "acknowledged"})
                except Exception as exc:
                    logger.warning(
                        "Experience delivery retry: event_id=%s error_type=%s",
                        delivery.identity.event_id,
                        type(exc).__name__,
                    )
                    self._observe(
                        delivery.identity,
                        "retry",
                        attempt=attempt,
                        reason=type(exc).__name__,
                    )
                    await asyncio.sleep(delay)
                    delay = min(delay * 2, self._max_retry_delay)
                else:
                    self._pending.pop(delivery.identity.transport_id)
                    self._pending_bytes -= delivery.size_bytes
                    self._queue.task_done()
                    self._observe(
                        delivery.identity, "redis_acknowledged", attempt=attempt
                    )
                    break
            # Do not retain the last acknowledged payload while waiting for new work.
            del delivery

    async def join(self) -> None:
        """Wait for all currently accepted deliveries to be acknowledged."""
        await self._queue.join()

    async def close(self, timeout: float) -> list[str]:
        """Attempt a bounded drain and report events without acknowledgements."""
        self._accepting = False
        if self._task is not None:
            try:
                await asyncio.wait_for(self.join(), timeout=timeout)
            except TimeoutError:
                pass
            finally:
                self._task.cancel()
                await asyncio.gather(self._task, return_exceptions=True)
        unresolved = [identity.event_id for identity in self._pending.values()]
        for identity in self._pending.values():
            self._observe(
                identity, "shutdown_unacknowledged", reason="bounded drain elapsed"
            )
        if unresolved:
            logger.error(
                "Unacknowledged experience deliveries at shutdown: %s", unresolved
            )
        return unresolved


class ExperienceProducer:
    """Own delivery and independent graph extraction tasks for one lifespan."""

    def __init__(
        self,
        cache: ContextCache,
        builder: ProposalBuilder,
        *,
        max_pending_bytes: int | None = None,
        max_extractions: int | None = None,
    ) -> None:
        if max_pending_bytes is None:
            max_pending_bytes = int(
                get_env_value(
                    "HERMES_EXPERIENCE_MAX_PENDING_BYTES",
                    default=str(DEFAULT_PENDING_BYTES),
                )
                or ""
            )
        if max_extractions is None:
            max_extractions = int(
                get_env_value(
                    "HERMES_EXPERIENCE_MAX_EXTRACTIONS",
                    default=str(DEFAULT_MAX_EXTRACTIONS),
                )
                or ""
            )
        if max_extractions <= 0:
            raise ValueError("max_extractions must be positive")
        self.cache = cache
        self._builder = builder
        self.inspection = CognitiveInspection()
        self.delivery = DeliveryQueue(
            cache.send, max_pending_bytes=max_pending_bytes, inspection=self.inspection
        )
        self._extractions: dict[asyncio.Task[None], str] = {}
        self._max_extractions = max_extractions

    def start(self) -> None:
        self.delivery.start()

    def emit(self, envelope: DeliveryEnvelope) -> bool:
        if envelope.experience_kind in ("output", "processing_result"):
            self.inspection.capture_processing_outcome(envelope)
        return self.delivery.submit(envelope)

    def require(self, envelope: DeliveryEnvelope) -> None:
        """Reject the calling turn when a required raw occurrence cannot be admitted."""
        if not self.emit(envelope):
            # An oversized occurrence may leave room for a small record of its
            # delivery gap. This record follows the same capacity limit.
            now = datetime.now(UTC).isoformat()
            self.emit(
                replace(
                    envelope,
                    id=str(uuid.uuid4()),
                    event_id=str(
                        uuid.uuid5(
                            uuid.NAMESPACE_URL,
                            f"hermes:delivery-rejected:{envelope.event_id}",
                        )
                    ),
                    kind="experience",
                    experience_kind="processing_result",
                    occurred_at=now,
                    produced_at=now,
                    created_at=now,
                    related_event_ids=[*envelope.related_event_ids, envelope.event_id],
                    payload={
                        "status": "failed",
                        "stage": "delivery",
                        "error_type": "DeliveryRejected",
                        "rejected_event_id": envelope.event_id,
                        "rejected_experience_kind": envelope.experience_kind,
                    },
                    generation=None,
                )
            )
            raise ExperienceDeliveryRejected(envelope.event_id)

    def extract(
        self,
        turn: TurnIdentity,
        role: Literal["user", "assistant"],
        text: str,
        metadata: dict[str, Any],
        source_event_id: str,
        *,
        provider: str = "unknown",
        model: str = "unknown",
    ) -> None:
        if len(self._extractions) >= self._max_extractions:
            self._extraction_failure(
                turn, role, text, [source_event_id], "failed", "ExtractionCapacity"
            )
            return
        task = asyncio.create_task(
            self._extract(turn, role, text, metadata, source_event_id, provider, model),
            name=f"proposal-{role}",
        )
        self._extractions[task] = turn.event_id(f"{role}-proposal")
        task.add_done_callback(self._finish_extraction)

    def _finish_extraction(self, task: asyncio.Task[None]) -> None:
        event_id = self._extractions.pop(task, None)
        if not task.cancelled() and task.exception() is not None:
            logger.error("Extraction task failed: event_id=%s", event_id)

    async def _extract(
        self,
        turn: TurnIdentity,
        role: Literal["user", "assistant"],
        text: str,
        metadata: dict[str, Any],
        source_event_id: str,
        provider: str,
        model: str,
    ) -> None:
        stage = f"{role}-proposal"
        generation = turn.generation(role)
        related = [source_event_id]
        try:
            proposal_metadata = {**metadata, "extraction_source": role}
            if role == "assistant":
                proposal_metadata.pop("language_intent", None)
            proposal = await self._builder.build(
                text=text,
                metadata=proposal_metadata,
                correlation_id=turn.request_id,
                llm_provider=provider,
                model=model,
            )
            now = datetime.now(UTC)
            envelope = turn.envelope(
                stage,
                "proposal",
                role,
                proposal,
                occurred_at=now,
                produced_at=now,
                related_event_ids=related,
                generation=generation,
            )
            proposal["proposal_id"] = envelope.event_id
            proposal["correlation_id"] = turn.request_id
            proposal["metadata"] = {
                **(proposal.get("metadata") or {}),
                "experience_delivery": {
                    key: getattr(envelope, key)
                    for key in (
                        "event_id",
                        "kind",
                        "role",
                        "conversation_id",
                        "request_id",
                        "occurred_at",
                        "produced_at",
                        "related_event_ids",
                        "generation",
                    )
                },
            }
            if not self.emit(envelope):
                self._extraction_failure(
                    turn, role, text, related, "failed", "DeliveryRejected"
                )
                return
            pipeline = proposal["metadata"].get("pipeline", {})
            failures = pipeline.get("failures", [])
            empty = not proposal.get("proposed_nodes") and not proposal.get(
                "proposed_edges"
            )
            if failures or empty:
                outcome = {
                    "status": "failed" if failures else "empty",
                    "stage": "extraction",
                    "text": text,
                    "failures": failures,
                }
                if not failures and pipeline.get("status") == "skipped":
                    outcome.update(status="skipped", reason=pipeline.get("reason"))
                self.emit(
                    turn.envelope(
                        f"{role}-extraction-result",
                        "processing_result",
                        role,
                        outcome,
                        occurred_at=now,
                        produced_at=now,
                        related_event_ids=[source_event_id, envelope.event_id],
                    )
                )
        except asyncio.CancelledError:
            self._extraction_failure(turn, role, text, related, "cancelled", None)
            raise
        except Exception as exc:
            self._extraction_failure(
                turn, role, text, related, "failed", type(exc).__name__
            )

    def _extraction_failure(
        self,
        turn: TurnIdentity,
        role: Literal["user", "assistant"],
        text: str,
        related: list[str],
        status: Literal["failed", "cancelled"],
        error_type: str | None,
    ) -> None:
        now = datetime.now(UTC)
        logger.warning(
            "Extraction %s: event_id=%s", status, turn.event_id(f"{role}-proposal")
        )
        self.emit(
            turn.envelope(
                f"{role}-extraction-result",
                "processing_result",
                role,
                {
                    "status": status,
                    "stage": "extraction",
                    "text": text,
                    "error_type": error_type,
                },
                occurred_at=now,
                produced_at=now,
                related_event_ids=related,
                generation=turn.generation(role) if status == "failed" else None,
            )
        )

    async def finish_extractions(self) -> None:
        if self._extractions:
            await asyncio.gather(*self._extractions)

    async def close(self, timeout: float = 5.0) -> list[str]:
        """Give extraction and delivery bounded time to finish during shutdown."""
        deadline = asyncio.get_running_loop().time() + timeout
        if self._extractions:
            _, pending = await asyncio.wait(self._extractions, timeout=timeout / 2)
            for task in pending:
                logger.warning(
                    "Cancelling unfinished extraction: event_id=%s",
                    self._extractions.get(task),
                )
                task.cancel()
            if pending:
                await asyncio.wait(pending, timeout=timeout / 4)
        unresolved = list(self._extractions.values())
        if unresolved:
            logger.error("Unresolved extraction events at shutdown: %s", unresolved)
        unresolved.extend(
            await self.delivery.close(
                max(0, deadline - asyncio.get_running_loop().time())
            )
        )
        await self.cache.close()
        return unresolved
