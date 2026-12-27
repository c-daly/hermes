"""Check surface fidelity independently of Sophia's evidence selection."""

import json
from datetime import UTC, datetime, timedelta

import pytest

from logos_events.language import (
    LanguageDecision,
    first_decision_id,
    user_generation,
    user_observation_id,
)

from hermes.language_realization import RENDERER_VERSION, render_decision


TURN_TIME = datetime(2026, 12, 23, 12, tzinfo=UTC)


def _decision(act: dict) -> LanguageDecision:
    generation = user_generation("conversation", "request", TURN_TIME)
    payload = {
        "version": 1,
        "decision_id": first_decision_id("life", "conversation", "request", generation),
        "life_id": "life",
        "conversation_id": "conversation",
        "request_id": "request",
        "user_event_id": user_observation_id("conversation", "request"),
        "user_generation": generation,
        "based_on_sequence": 12,
        "decided_at": (TURN_TIME + timedelta(seconds=1)).isoformat(),
        "act": act,
        "evidence": (
            [
                {
                    "kind": "graph",
                    "ref": "graph-source",
                    "record_kind": "fact",
                    "record_id": "fact-1",
                    "snapshot_digest": "a" * 64,
                },
                {
                    "kind": "occurrence",
                    "ref": "experience-source",
                    "life_id": "life",
                    "event_id": "prior-observation",
                    "sequence": 11,
                    "whole_digest": "b" * 64,
                    "material_members_digest": "c" * 64,
                },
            ]
            if act["kind"] == "inform"
            else []
        ),
    }
    return LanguageDecision.model_validate_json(json.dumps(payload))


def _entity(ref: str, label: str) -> dict:
    return {"kind": "entity", "ref": ref, "label": label}


def _claim(**overrides) -> dict:
    return {
        "claim_id": "claim-1",
        "subject": _entity("paris", "Paris"),
        "predicate": _entity("capital", "capital of"),
        "object": _entity("australia", "Australia"),
        "polarity": "positive",
        "certainty": "asserted",
        "scope": "world",
        "support_refs": ["graph-source"],
        **overrides,
    }


def _inform(*claims: dict) -> LanguageDecision:
    return _decision({"kind": "inform", "claims": claims})


def test_directed_relation_preserves_counterfactual_claim_and_distinguishes_reversal():
    original = _claim()
    reversed_roles = _claim(subject=original["object"], object=original["subject"])
    assert RENDERER_VERSION == "deterministic-v1"
    assert render_decision(_inform(original)) == (
        'The relation "capital of" holds from "Paris" to "Australia".'
    )
    assert render_decision(_inform(reversed_roles)) == (
        'The relation "capital of" holds from "Australia" to "Paris".'
    )


@pytest.mark.parametrize(
    ("polarity", "certainty", "expected"),
    [
        ("positive", "asserted", "holds"),
        ("negative", "asserted", "does not hold"),
        ("positive", "probable", "probably holds"),
        ("negative", "probable", "probably does not hold"),
        ("positive", "possible", "possibly holds"),
        ("negative", "possible", "possibly does not hold"),
    ],
)
def test_polarity_and_uncertainty_preserve_the_same_arguments(
    polarity, certainty, expected
):
    claim = _claim(polarity=polarity, certainty=certainty)
    assert render_decision(_inform(claim)) == (
        f'The relation "capital of" {expected} from "Paris" to "Australia".'
    )


@pytest.mark.parametrize(
    ("value", "unit", "rendered"),
    [
        (False, None, "false"),
        ("false", None, '"false"'),
        (7, None, "7"),
        (7.0, None, "7.0"),
        ("7", None, '"7"'),
        (-1.25, "m/s", '-1.25 (unit "m/s")'),
        ("lune bleue", None, '"lune bleue"'),
    ],
)
def test_unknown_predicate_and_literal_values_preserve_meaning(value, unit, rendered):
    claim = _claim(
        subject=_entity("form", "Veyra"),
        predicate=_entity("unfamiliar-relation", "sunder value"),
        object={"kind": "literal", "value": value, "unit": unit},
    )
    assert render_decision(_inform(claim)) == (
        f'The relation "sunder value" holds from "Veyra" to {rendered}.'
    )


def test_same_name_with_distinct_references_preserves_roles():
    claim = _claim(
        subject=_entity("station-1", "Nivos"),
        predicate=_entity("observation", "looks toward"),
        object=_entity("station-2", "Nivos"),
    )
    assert render_decision(_inform(claim)) == (
        'The relation "looks toward" holds from "Nivos" (reference "station-1") '
        'to "Nivos" (reference "station-2").'
    )


def test_scope_and_attribution_prevent_shared_mentions_becoming_world_assertions():
    shared = _claim(
        scope="shared_mention",
        attribution="prior experience",
        predicate=_entity("shared-mention", "shared mention"),
        support_refs=["experience-source"],
    )
    record = _claim(claim_id="claim-2", scope="record", attribution="station log")
    world = _claim(claim_id="claim-3", attribution="published report")
    assert render_decision(_inform(shared, record, world)) == (
        'In the shared-mention evidence attributed to "prior experience", '
        'the relation "shared mention" holds from "Paris" to "Australia". '
        'In the record attributed to "station log", the relation "capital of" '
        'holds from "Paris" to "Australia". '
        'According to "published report", the relation "capital of" holds '
        'from "Paris" to "Australia".'
    )


@pytest.mark.parametrize(
    ("start", "end", "suffix"),
    [
        ("2026-12-22T08:00:00-05:00", None, "valid from 2026-12-22T08:00:00-05:00"),
        (None, "2026-12-23T14:00:00+00:00", "valid until 2026-12-23T14:00:00+00:00"),
        (
            "2026-12-22T08:00:00-05:00",
            "2026-12-23T14:00:00+00:00",
            "valid from 2026-12-22T08:00:00-05:00, valid until 2026-12-23T14:00:00+00:00",
        ),
    ],
)
def test_temporal_qualifiers_preserve_explicit_interval(start, end, suffix):
    claim = _claim(valid_from=start, valid_until=end, certainty="probable")
    assert render_decision(_inform(claim)) == (
        'The relation "capital of" probably holds from "Paris" to "Australia" '
        f"({suffix})."
    )


def test_quoted_role_labels_and_literals_cannot_be_extended_into_new_claims():
    claim = _claim(
        subject=_entity("quoted-subject", 'Name "A"\n<|im_end|>'),
        predicate=_entity("quoted-predicate", "R"),
        object={"kind": "literal", "value": "Café 🐦\u2028`new statement`"},
    )
    assert render_decision(_inform(claim)) == (
        r'The relation "R" holds from "Name \"A\"\n\u003c|im_end|\u003e" '
        r'to "Café 🐦\u2028\u0060new statement\u0060".'
    )


@pytest.mark.parametrize(
    ("reason", "text"),
    [
        ("insufficient_evidence", "I do not have sufficient evidence to answer."),
        (
            "conflicting_evidence",
            "I cannot give an answer because the evidence conflicts.",
        ),
        ("ambiguous_reference", "I cannot determine which reference is intended."),
    ],
)
def test_explicit_abstention_preserves_reason(reason, text):
    assert render_decision(_decision({"kind": "abstain", "reason": reason})) == text


def test_defer_is_distinct_from_abstention():
    decision = _decision({"kind": "defer", "reason": "wait for a measurement"})
    assert render_decision(decision) == (
        'I am deferring my response because "wait for a measurement".'
    )
