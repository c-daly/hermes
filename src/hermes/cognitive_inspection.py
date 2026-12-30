"""Bounded, process-local observations of Hermes' actual delivery and provider path."""

from __future__ import annotations

import base64
import binascii
from collections import OrderedDict
from dataclasses import dataclass
from datetime import UTC, datetime
from threading import Lock
from typing import TYPE_CHECKING, Any, Literal
from uuid import uuid4

from logos_observability.cognition import (
    CognitiveCorrelation,
    ContextDetail,
    DeliveryDetail,
    EvidenceReference,
    InspectionPage,
    InspectionRecord,
)
from opentelemetry.trace import get_current_span
from pydantic import BaseModel, ConfigDict, Field

if TYPE_CHECKING:
    from logos_events.language import LanguageDecision

    from hermes.experience_delivery import DeliveryEnvelope

DEFAULT_MAX_RECORDS = 2048
DEFAULT_MAX_BYTES = 16 * 1024 * 1024
DEFAULT_MAX_RECORD_BYTES = 256 * 1024


@dataclass(frozen=True)
class DeliveryIdentity:
    """Correlation retained while an envelope is awaiting acknowledgement."""

    event_id: str
    transport_id: str
    conversation_id: str
    request_id: str
    source: str
    role: str
    payload_kind: str
    occurred_at: str
    produced_at: str | None
    related_event_ids: tuple[str, ...]
    generation: str | None
    trace_id: str | None
    span_id: str | None

    @classmethod
    def from_envelope(cls, envelope: DeliveryEnvelope) -> DeliveryIdentity:
        # Retain the originating span context across the queue, if one exists.
        span = get_current_span().get_span_context()
        return cls(
            event_id=envelope.event_id,
            transport_id=envelope.id,
            conversation_id=envelope.conversation_id,
            request_id=envelope.request_id,
            source=envelope.source,
            role=envelope.role,
            payload_kind=envelope.experience_kind,
            occurred_at=envelope.occurred_at,
            produced_at=envelope.produced_at,
            related_event_ids=tuple(envelope.related_event_ids),
            generation=envelope.generation,
            trace_id=f"{span.trace_id:032x}" if span.is_valid else None,
            span_id=f"{span.span_id:016x}" if span.is_valid else None,
        )

    def correlation(self, attempt: int | None = None) -> CognitiveCorrelation:
        return CognitiveCorrelation.model_validate(
            {
                "conversation_id": self.conversation_id,
                "request_id": self.request_id,
                "event_id": self.event_id,
                "attempt": attempt,
                "occurred_at": self.occurred_at,
                "produced_at": self.produced_at,
                "observed_at": datetime.now(UTC),
                "related_event_ids": self.related_event_ids,
                "trace_id": self.trace_id,
                "span_id": self.span_id,
            }
        )


@dataclass(frozen=True)
class _Captured:
    ordinal: int
    conversation_id: str | None
    request_id: str | None
    data: bytes


class _Cursor(BaseModel):
    model_config = ConfigDict(frozen=True, strict=True, extra="forbid")

    epoch: str
    conversation_id: str | None
    request_id: str | None
    after: int = Field(ge=0)
    through: int = Field(ge=0)

    def encode(self) -> str:
        return base64.urlsafe_b64encode(self.model_dump_json().encode()).decode()

    @classmethod
    def decode(cls, value: str) -> _Cursor:
        try:
            if len(value) > 4096:
                raise ValueError("Inspection cursor exceeds the supported length")
            raw = base64.b64decode(value.encode("ascii"), altchars=b"-_", validate=True)
            return cls.model_validate_json(raw)
        except (ValueError, UnicodeError, binascii.Error) as exc:
            raise ValueError("Invalid inspection cursor") from exc


class CognitiveInspection:
    """Optional diagnostics. Writes do not await requests, Redis, or telemetry."""

    def __init__(
        self,
        *,
        max_records: int = DEFAULT_MAX_RECORDS,
        max_bytes: int = DEFAULT_MAX_BYTES,
        max_record_bytes: int = DEFAULT_MAX_RECORD_BYTES,
    ) -> None:
        if min(max_records, max_bytes, max_record_bytes) <= 0:
            raise ValueError("Inspection limits must be positive")
        self._max_records = max_records
        self._max_bytes = max_bytes
        self._max_record_bytes = min(max_record_bytes, max_bytes)
        self._epoch = uuid4().hex
        self._ordinal = 0
        self._bytes = 0
        self._evicted = 0
        self._discarded = 0
        self._records: OrderedDict[str, _Captured] = OrderedDict()
        self._lock = Lock()

    def _record(
        self,
        correlation: CognitiveCorrelation,
        outcome: str,
        detail: ContextDetail | DeliveryDetail,
        *,
        reason: str | None = None,
        references: tuple[EvidenceReference, ...] = (),
        availability: Literal["available", "partial"] = "available",
    ) -> None:
        record = InspectionRecord(
            record_id=uuid4().hex,
            producer="hermes",
            correlation=correlation,
            outcome=outcome,
            detail=detail,
            references=references,
            reason=reason,
            availability=availability,
        )
        data = record.model_dump_json().encode("utf-8")
        if len(data) > self._max_record_bytes and isinstance(detail, ContextDetail):
            record = record.model_copy(
                update={
                    "detail": detail.model_copy(update={"prepared_input": None}),
                    "availability": "partial",
                    "reason": "Prepared provider input exceeded the capture record limit",
                }
            )
            data = record.model_dump_json().encode("utf-8")

        with self._lock:
            self._ordinal += 1
            if len(data) > self._max_record_bytes:
                self._discarded += 1
                return
            while self._records and (
                len(self._records) >= self._max_records
                or self._bytes + len(data) > self._max_bytes
            ):
                _, previous = self._records.popitem(last=False)
                self._bytes -= len(previous.data)
                self._evicted += 1
            self._records[record.record_id] = _Captured(
                self._ordinal,
                correlation.conversation_id,
                correlation.request_id,
                data,
            )
            self._bytes += len(data)

    def capture_delivery(
        self,
        identity: DeliveryIdentity,
        outcome: str,
        *,
        attempt: int | None = None,
        reason: str | None = None,
    ) -> None:
        """A diagnostic failure cannot alter the ordinary delivery result."""
        try:
            self._record(
                identity.correlation(attempt),
                outcome,
                DeliveryDetail(
                    status=outcome,
                    queue_event_id=identity.transport_id,
                    source=identity.source,
                    role=identity.role,
                    payload_kind=identity.payload_kind,
                    context_generation=identity.generation,
                ),
                reason=reason,
            )
        except Exception:
            with self._lock:
                self._discarded += 1

    def capture_context(
        self,
        envelope: DeliveryEnvelope,
        prepared_input: dict[str, Any] | None,
    ) -> None:
        """Observe provider preparation before a local delivery is attempted."""
        try:
            identity = DeliveryIdentity.from_envelope(envelope)
            disposition = "prepared" if prepared_input is not None else "unavailable"
            hcg_references, association_references = _snapshot_references(
                envelope.payload.get("context")
            )
            provider = envelope.payload.get("provider")
            references = [
                EvidenceReference(kind="experience", id=event_id, relation="related")
                for event_id in identity.related_event_ids
            ]
            if isinstance(provider, str) and provider:
                references.append(
                    EvidenceReference(
                        kind="provider", id=provider, relation="prepared_by"
                    )
                )
            # A very large actual provider request can exceed the diagnostic budget.
            # Check a lower bound before cloning or serializing its full material.
            oversized = (
                prepared_input is not None
                and _remaining_budget(prepared_input, self._max_record_bytes) < 0
            )
            self._record(
                identity.correlation(),
                disposition,
                ContextDetail(
                    disposition=disposition,
                    generation=envelope.payload.get("context_generation"),
                    status=envelope.payload.get("context_status"),
                    hcg_references=hcg_references,
                    association_references=association_references,
                    prepared_input=None if oversized else prepared_input,
                ),
                references=tuple(references),
                availability="partial" if oversized else "available",
                reason=(
                    "Prepared provider input exceeded the capture record limit"
                    if oversized
                    else None
                ),
            )
            decision_status = envelope.payload.get("language_decision_status")
            if decision_status in {
                "missing",
                "invalid",
                "stale",
                "unavailable",
                "render_failed",
            }:
                failed_id = envelope.payload.get("failed_language_decision_id")
                decision_references = (
                    (
                        EvidenceReference(
                            kind="language_decision",
                            id=failed_id,
                            digest=envelope.payload.get(
                                "failed_language_decision_digest"
                            ),
                            relation="attempted",
                        ),
                    )
                    if isinstance(failed_id, str) and failed_id
                    else ()
                )
                self._record(
                    identity.correlation(),
                    f"language_decision_{decision_status}",
                    ContextDetail(
                        disposition="language_decision_lookup",
                        status=decision_status,
                    ),
                    references=decision_references,
                    reason=envelope.payload.get("failed_language_decision_error_type"),
                )
        except Exception:
            with self._lock:
                self._discarded += 1

    def capture_final_lookup(
        self,
        observation: DeliveryEnvelope,
        status: str,
        decision: LanguageDecision | None,
        render_error: str | None,
    ) -> None:
        """Keep the later sample distinct from the earlier provider preparation."""
        try:
            identity = DeliveryIdentity.from_envelope(observation)
            references = (
                (
                    EvidenceReference(
                        kind="language_decision",
                        id=decision.decision_id,
                        life_id=decision.life_id,
                        digest=decision.digest(),
                        relation="attempted",
                    ),
                )
                if decision is not None
                else ()
            )
            self._record(
                identity.correlation(),
                f"language_decision_{status}",
                ContextDetail(
                    disposition="language_decision_final_lookup", status=status
                ),
                references=references,
                reason=render_error,
            )
        except Exception:
            with self._lock:
                self._discarded += 1

    def capture_language_decision(self, envelope: DeliveryEnvelope) -> None:
        """Record the consumed meaning and renderer identity without provider input."""
        try:
            identity = DeliveryIdentity.from_envelope(envelope)
            decision = envelope.payload["language_decision"]
            self._record(
                identity.correlation(),
                "language_decision_consumed",
                ContextDetail(
                    disposition="language_decision_consumed",
                    generation=decision["user_generation"],
                    status="consumed",
                ),
                references=(
                    EvidenceReference(
                        kind="language_decision",
                        id=decision["decision_id"],
                        life_id=decision["life_id"],
                        digest=envelope.payload["decision_digest"],
                        relation="consumed",
                    ),
                    EvidenceReference(
                        kind="renderer",
                        id=envelope.payload["renderer"],
                        relation="rendered_by",
                    ),
                ),
            )
        except Exception:
            with self._lock:
                self._discarded += 1

    def capture_processing_outcome(self, envelope: DeliveryEnvelope) -> None:
        """Record observed provider and extraction outcomes before delivery."""
        try:
            identity = DeliveryIdentity.from_envelope(envelope)
            result = envelope.payload.get("result")
            if envelope.experience_kind == "output" and isinstance(result, dict):
                response_id = result.get("id")
                decision_id = envelope.payload.get("language_decision_id")
                rendered = isinstance(decision_id, str) and bool(decision_id)
                references = (
                    (
                        EvidenceReference(
                            kind="language_decision",
                            id=str(decision_id),
                            digest=envelope.payload.get("language_decision_digest"),
                            relation="rendered",
                        ),
                    )
                    if rendered
                    else ()
                )
                self._record(
                    identity.correlation(),
                    "language_decision_response" if rendered else "provider_response",
                    ContextDetail(
                        disposition="rendered_response" if rendered else "response",
                        response_id=(
                            response_id
                            if isinstance(response_id, str) and response_id
                            else None
                        ),
                    ),
                    references=references,
                )
            elif (
                envelope.experience_kind == "processing_result"
                and envelope.payload.get("stage") == "provider"
            ):
                status = envelope.payload.get("status")
                if status in ("failed", "cancelled"):
                    self._record(
                        identity.correlation(),
                        f"provider_{status}",
                        ContextDetail(disposition=status),
                        reason=envelope.payload.get("error_type"),
                    )
            elif (
                envelope.experience_kind == "processing_result"
                and envelope.payload.get("stage") == "extraction"
            ):
                status = envelope.payload.get("status")
                if status in ("failed", "cancelled", "empty", "skipped"):
                    self._record(
                        identity.correlation(),
                        f"extraction_{status}",
                        DeliveryDetail(
                            status=status,
                            payload_kind=identity.payload_kind,
                            source=identity.source,
                            role=identity.role,
                            queue_event_id=identity.transport_id,
                            context_generation=identity.generation,
                        ),
                        reason=envelope.payload.get(
                            "reason" if status == "skipped" else "error_type"
                        ),
                    )
        except Exception:
            with self._lock:
                self._discarded += 1

    def timeline(
        self,
        *,
        conversation_id: str | None,
        request_id: str | None,
        cursor: str | None,
        limit: int,
    ) -> InspectionPage:
        if not 1 <= limit <= 200:
            raise ValueError("Invalid inspection limit")
        with self._lock:
            if cursor is None:
                after, through = 0, self._ordinal
            else:
                continuation = _Cursor.decode(cursor)
                if (
                    continuation.epoch != self._epoch
                    or continuation.conversation_id != conversation_id
                    or continuation.request_id != request_id
                    or continuation.after > continuation.through
                    or continuation.through > self._ordinal
                ):
                    raise ValueError(
                        "Inspection cursor does not match the captured scope"
                    )
                after, through = continuation.after, continuation.through

            matches = []
            for item in self._records.values():
                if (
                    after < item.ordinal <= through
                    and (
                        conversation_id is None
                        or item.conversation_id == conversation_id
                    )
                    and (request_id is None or item.request_id == request_id)
                ):
                    matches.append(item)
                    if len(matches) > limit:
                        break
            next_cursor = (
                _Cursor(
                    epoch=self._epoch,
                    conversation_id=conversation_id,
                    request_id=request_id,
                    after=matches[limit - 1].ordinal,
                    through=through,
                ).encode()
                if len(matches) > limit
                else None
            )
            evicted, discarded = self._evicted, self._discarded

        records = []
        for item in matches[:limit]:
            record = InspectionRecord.model_validate_json(item.data)
            if (
                isinstance(record.detail, ContextDetail)
                and record.detail.prepared_input is not None
            ):
                record = record.model_copy(
                    update={
                        "detail": record.detail.model_copy(
                            update={"prepared_input": None}
                        ),
                        "reason": "Prepared input is available from the selected record endpoint",
                    }
                )
            records.append(record)
        reason = (
            "Bounded Hermes producer observations from the current service lifespan"
        )
        if evicted or discarded:
            reason += f" ({evicted} records evicted, {discarded} observations omitted)"
        return InspectionPage(
            records=tuple(records),
            next_cursor=next_cursor,
            availability="partial" if evicted or discarded else "available",
            reason=reason,
        )

    def event(self, record_id: str) -> InspectionRecord | None:
        with self._lock:
            item = self._records.get(record_id)
        return InspectionRecord.model_validate_json(item.data) if item else None


def _snapshot_references(
    context: object,
) -> tuple[tuple[EvidenceReference, ...], tuple[EvidenceReference, ...]]:
    """Reference cached material independently of what the formatter rendered."""
    hcg: list[EvidenceReference] = []
    associations: list[EvidenceReference] = []
    if isinstance(context, list):
        for item in context:
            if not isinstance(item, dict):
                continue
            association = item.get("association")
            if isinstance(association, dict):
                recalled = association.get("relation") == "recollection"
                query = association.get(
                    "cue_event_id" if recalled else "query_event_id"
                )
                if isinstance(query, str) and query:
                    associations.append(
                        EvidenceReference(
                            kind="experience",
                            id=query,
                            relation="cached_cue" if recalled else "cached_query",
                        )
                    )
                evidence = association.get("evidence")
                if isinstance(evidence, list):
                    for support in evidence:
                        if not isinstance(support, dict):
                            continue
                        identity = support.get("annotation_event_id") or support.get(
                            "event_id"
                        )
                        if isinstance(identity, str) and identity:
                            associations.append(
                                EvidenceReference(
                                    kind="experience",
                                    id=identity,
                                    relation="cached_support",
                                )
                            )
            else:
                identity = item.get("node_uuid") or item.get("uuid")
                if isinstance(identity, str) and identity:
                    hcg.append(
                        EvidenceReference(
                            kind="graph_node", id=identity, relation="cached_context"
                        )
                    )
    return tuple(hcg), tuple(associations)


def _remaining_budget(value: object, budget: int) -> int:
    """Conservatively bound traversal before serializing an arbitrary JSON value."""
    if isinstance(value, str):
        return budget - len(value) - 2
    if isinstance(value, dict):
        budget -= len(value) * 3 + 2
        for key, item in value.items():
            if budget < 0:
                break
            budget = _remaining_budget(key, budget)
            if budget >= 0:
                budget = _remaining_budget(item, budget)
        return budget
    if isinstance(value, list):
        budget -= len(value) + 2
        for item in value:
            if budget < 0:
                break
            budget = _remaining_budget(item, budget)
        return budget
    return budget - 1
