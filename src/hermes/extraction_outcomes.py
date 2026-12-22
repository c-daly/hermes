"""Retain failures hidden by the existing fail-soft extraction APIs."""

from contextlib import contextmanager
from contextvars import ContextVar
from typing import Iterator


_failures: ContextVar[list[dict[str, str]] | None] = ContextVar(
    "extraction_failures", default=None
)


@contextmanager
def capture_extraction_failures() -> Iterator[list[dict[str, str]]]:
    """Collect outcomes within one proposal build, including parallel child tasks."""
    failures: list[dict[str, str]] = []
    token = _failures.set(failures)
    try:
        yield failures
    finally:
        _failures.reset(token)


def record_extraction_failure(stage: str, error_type: str) -> None:
    """Record a failure when an extraction caller is collecting outcomes."""
    failures = _failures.get()
    if failures is not None:
        failures.append({"stage": stage, "error_type": error_type})
