"""Deterministic realization of Sophia's selected communicative acts."""

import json
from collections import defaultdict
from typing import assert_never

from logos_events.language import (
    DirectedClaim,
    EntityTerm,
    LanguageDecision,
    LiteralTerm,
)


RENDERER_VERSION = "deterministic-v1"


def _quote(value: str | int | float | bool) -> str:
    """Keep literal data inside one unambiguous, readable representation."""
    quoted = json.dumps(value, ensure_ascii=False, allow_nan=False).translate(
        {
            ord("<"): r"\u003c",
            ord(">"): r"\u003e",
            ord("`"): r"\u0060",
            ord("\u0085"): r"\u0085",
            ord("\u2028"): r"\u2028",
            ord("\u2029"): r"\u2029",
        }
    )
    return quoted.encode("utf-8", errors="backslashreplace").decode("utf-8")


def _ambiguous_labels(claims: tuple[DirectedClaim, ...]) -> set[str]:
    refs_by_label: dict[str, set[str]] = defaultdict(set)
    for claim in claims:
        for term in (claim.subject, claim.predicate, claim.object):
            if isinstance(term, EntityTerm):
                refs_by_label[term.label].add(term.ref)
    return {label for label, refs in refs_by_label.items() if len(refs) > 1}


def _render_term(term: EntityTerm | LiteralTerm, ambiguous: set[str]) -> str:
    if isinstance(term, EntityTerm):
        label = _quote(term.label)
        if term.label in ambiguous:
            return f"{label} (reference {_quote(term.ref)})"
        return label
    value = _quote(term.value)
    if term.unit is not None:
        return f"{value} (unit {_quote(term.unit)})"
    return value


def _render_claim(claim: DirectedClaim, ambiguous: set[str]) -> str:
    subject = _render_term(claim.subject, ambiguous)
    predicate = _render_term(claim.predicate, ambiguous)
    object_text = _render_term(claim.object, ambiguous)

    verb = "holds" if claim.polarity == "positive" else "does not hold"
    if claim.certainty != "asserted":
        modifier = "probably" if claim.certainty == "probable" else "possibly"
        verb = f"{modifier} {verb}"

    # Attributed records and shared mentions remain scoped to their source,
    # even when the supplied labels resemble familiar real-world facts.
    if claim.scope != "world":
        assert claim.attribution is not None
        scope = "record" if claim.scope == "record" else "shared-mention evidence"
        prefix = f"In the {scope} attributed to {_quote(claim.attribution)}, the"
    elif claim.attribution is not None:
        prefix = f"According to {_quote(claim.attribution)}, the"
    else:
        prefix = "The"

    statement = f"{prefix} relation {predicate} {verb} from {subject} to {object_text}"
    validity = []
    if claim.valid_from is not None:
        validity.append(f"valid from {claim.valid_from.isoformat()}")
    if claim.valid_until is not None:
        validity.append(f"valid until {claim.valid_until.isoformat()}")
    if validity:
        statement += f" ({', '.join(validity)})"
    return statement + "."


_ABSTENTION_TEXT = {
    "insufficient_evidence": "I do not have sufficient evidence to answer.",
    "conflicting_evidence": "I cannot give an answer because the evidence conflicts.",
    "ambiguous_reference": "I cannot determine which reference is intended.",
}


def render_decision(decision: LanguageDecision) -> str:
    """Express the supplied act without making additional semantic decisions."""
    act = decision.act
    if act.kind == "inform":
        ambiguous = _ambiguous_labels(act.claims)
        return " ".join(_render_claim(claim, ambiguous) for claim in act.claims)
    if act.kind == "abstain":
        return _ABSTENTION_TEXT[act.reason]
    if act.kind == "defer":
        return f"I am deferring my response because {_quote(act.reason)}."
    assert_never(act)
