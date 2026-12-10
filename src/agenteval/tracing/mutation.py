"""Fault injection for mutation testing.

An :class:`Injection` is active for the duration of one run. It can make every call to
one ``@tool`` (or ``@trace``) function fail or return an empty value, and it can
transform the agent's final output. Each time it changes something it counts a *hit*,
so a mutant that never touched a run can be told apart from one the suite missed.
"""

from __future__ import annotations

import threading
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from enum import StrEnum
from typing import Any

from agenteval.tracing.schema import SpanKind


class MutationError(RuntimeError):
    """Raised by an injected fault (a tool that "fails", an agent that "crashes")."""


class FaultAction(StrEnum):
    ERROR = "error"  # raise MutationError instead of running the call
    EMPTY = "empty"  # run the call, return an empty value of the same type


@dataclass(frozen=True)
class CallFault:
    kind: SpanKind
    target: str  # span name, e.g. the tool's name
    action: FaultAction

    def matches(self, kind: SpanKind, name: str) -> bool:
        return kind is self.kind and name == self.target


class Injection:
    """One mutant, applied to the runs of one experiment (thread-safe hit counter)."""

    def __init__(
        self,
        name: str,
        *,
        fault: CallFault | None = None,
        output: Callable[[Any], Any] | None = None,
    ) -> None:
        self.name = name
        self.fault = fault
        self.output = output
        self._hits = 0
        self._lock = threading.Lock()

    @property
    def hits(self) -> int:
        return self._hits

    def hit(self) -> None:
        with self._lock:
            self._hits += 1

    def apply_output(self, value: Any) -> Any:
        if self.output is None:
            return value
        try:
            mutated = self.output(value)
        except MutationError:
            self.hit()
            raise
        try:
            changed = bool(mutated != value)
        except Exception:
            changed = True
        if changed:
            self.hit()
        return mutated


_current: ContextVar[Injection | None] = ContextVar("agenteval_injection", default=None)


@contextmanager
def injecting(injection: Injection | None) -> Iterator[None]:
    token = _current.set(injection)
    try:
        yield
    finally:
        _current.reset(token)


def current_injection() -> Injection | None:
    return _current.get()


def fault_for(kind: SpanKind, name: str) -> tuple[Injection, CallFault] | None:
    injection = _current.get()
    if injection is None or injection.fault is None or not injection.fault.matches(kind, name):
        return None
    return injection, injection.fault


def empty_like(value: Any) -> Any:
    """The empty value of ``value``'s type: "", [], {}, (), or None."""
    if isinstance(value, str):
        return ""
    if isinstance(value, bytes):
        return b""
    for kind in (list, dict, tuple, set):
        if isinstance(value, kind):
            try:
                return type(value)()
            except TypeError:
                return kind()
    return None
