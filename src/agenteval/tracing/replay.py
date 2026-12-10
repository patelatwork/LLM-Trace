"""Deterministic replay: re-run an agent, serving recorded tool/LLM results.

A *replayable call* is a ``@tool`` function or a ``@trace(kind=SpanKind.LLM)`` function.
Each one is keyed by (kind, name, input hash), the same key recorded on its span. During
replay a call whose key was recorded returns the recorded output (or re-raises the
recorded error) instead of executing.

Modes:

``frozen-tools``
    Tools are served from the recording; LLM calls run live. Change a prompt or model
    and the tool results stay fixed, so any change in score comes from the LLM.
``frozen-all``
    Tools and LLM calls are both served: a deterministic, free re-run.
``fork``
    The first ``fork_at`` replayable calls are served, everything after runs live.

A call with no recording falls through to the live function, except a
``SIDE_EFFECTING`` tool in a frozen mode, which raises :class:`ReplayMissError`.
Recorded outputs are JSON; when the function has a return annotation they are converted
back to that type (tuples, dataclasses, pydantic models...) with pydantic.
"""

from __future__ import annotations

import threading
from collections import deque
from collections.abc import Callable, Iterable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any, get_type_hints

from agenteval.tracing import semconv
from agenteval.tracing.schema import SpanKind, SpanRecord, SpanStatus, ToolPolicy

REPLAYABLE_KINDS = frozenset({SpanKind.TOOL, SpanKind.LLM})
# Markers ``to_jsonable`` leaves where a value had no faithful JSON form.
_UNFAITHFUL_KEYS = frozenset({"$repr", "$truncated", "$bytes", "$blob"})


class ReplayMode(StrEnum):
    FROZEN_TOOLS = "frozen-tools"
    FROZEN_ALL = "frozen-all"
    FORK = "fork"


class ReplayMissError(RuntimeError):
    """A side-effecting tool was called with arguments the recording has no answer for."""


class RecordedError(RuntimeError):
    """Re-raised in place of a call that raised when it was recorded."""


Key = tuple[str, str, str]  # (kind, name, input_hash)


def span_key(span: SpanRecord) -> Key | None:
    if span.kind not in REPLAYABLE_KINDS or span.input_hash is None:
        return None
    return (span.kind.value, span.name, span.input_hash)


def replayable_steps(spans: Iterable[SpanRecord]) -> list[SpanRecord]:
    """The replayable calls of a run, in the order they started."""
    return [s for s in sorted(spans, key=lambda s: s.seq) if span_key(s) is not None]


@dataclass
class ReplayStats:
    served: int = 0  # answered from the recording
    live: int = 0  # executed for real (by design, or no recording)
    missed: int = 0  # had no recording (subset of live, plus blocked)
    blocked: int = 0  # side-effecting misses that raised
    unfaithful: int = 0  # recorded but not reproducible as JSON; ran live

    def as_dict(self) -> dict[str, int]:
        return {
            "served": self.served,
            "live": self.live,
            "missed": self.missed,
            "blocked": self.blocked,
            "unfaithful": self.unfaithful,
        }


@dataclass(frozen=True)
class Served:
    output: Any
    error: str | None
    source_span: SpanRecord


class ReplaySession:
    """Recorded answers for one replayed run. Thread-safe."""

    def __init__(
        self,
        recorded: Iterable[SpanRecord],
        mode: ReplayMode | str,
        *,
        fork_at: int | None = None,
    ) -> None:
        self.mode = ReplayMode(mode)
        if self.mode is ReplayMode.FORK and (fork_at is None or fork_at < 0):
            raise ValueError("fork mode needs fork_at >= 0 (the first step that runs live)")
        self.fork_at = fork_at
        self.steps = replayable_steps(recorded)
        self._queues: dict[Key, deque[SpanRecord]] = {}
        for step in self.steps:
            key = span_key(step)
            assert key is not None
            self._queues.setdefault(key, deque()).append(step)
        self._position = 0
        self._lock = threading.Lock()
        self.stats = ReplayStats()

    def lookup(
        self, kind: SpanKind, name: str, input_hash: str | None, policy: ToolPolicy | None
    ) -> tuple[int, Served | None]:
        """Claim the next step; return its position and the recorded answer, if serving.

        Raises :class:`ReplayMissError` for an unrecorded side-effecting call in a frozen
        mode.
        """
        with self._lock:
            position = self._position
            self._position += 1
            if not self._serves(kind, position):
                self.stats.live += 1
                return position, None
            queue = self._queues.get((kind.value, name, input_hash)) if input_hash else None
            if not queue:
                self.stats.missed += 1
                if (
                    kind is SpanKind.TOOL
                    and policy is ToolPolicy.SIDE_EFFECTING
                    and self.mode is not ReplayMode.FORK
                ):
                    self.stats.blocked += 1
                    raise ReplayMissError(
                        f"replay has no recording of side-effecting tool {name!r} with these "
                        "arguments; refusing to run it live"
                    )
                self.stats.live += 1
                return position, None
            step = queue.popleft()
            if step.status is SpanStatus.OK and (
                step.attributes.get(semconv.AGENTEVAL_OUTPUT_CAPTURED) is False
                or _unfaithful(step.output)
            ):
                self.stats.unfaithful += 1
                self.stats.live += 1
                return position, None
            self.stats.served += 1
            error = None
            if step.status is SpanStatus.ERROR:
                error = step.error or "recorded call failed"
            return position, Served(output=step.output, error=error, source_span=step)

    def _serves(self, kind: SpanKind, position: int) -> bool:
        if self.mode is ReplayMode.FROZEN_TOOLS:
            return kind is SpanKind.TOOL
        if self.mode is ReplayMode.FROZEN_ALL:
            return True
        assert self.fork_at is not None
        return position < self.fork_at


_session: ContextVar[ReplaySession | None] = ContextVar("agenteval_replay", default=None)


def current_session() -> ReplaySession | None:
    return _session.get()


@contextmanager
def replaying(session: ReplaySession) -> Iterator[ReplaySession]:
    """Serve replayable calls made inside the block from ``session``."""
    token = _session.set(session)
    try:
        yield session
    finally:
        _session.reset(token)


def mark_span(active: Any, position: int, served: Served | None) -> None:
    active.set_attribute(semconv.AGENTEVAL_REPLAY_STEP, position)
    active.set_attribute(
        semconv.AGENTEVAL_REPLAY_SOURCE, "recorded" if served is not None else "live"
    )
    if served is not None:
        active.set_attribute(semconv.AGENTEVAL_REPLAY_OF_SPAN, str(served.source_span.span_id))


def restore(value: Any, func: Callable[..., Any]) -> Any:
    """Convert a recorded JSON value back to ``func``'s annotated return type, if possible."""
    try:
        hints = get_type_hints(func)
    except Exception:
        return value
    annotation = hints.get("return")
    if annotation is None or annotation is Any:
        return value
    try:
        from pydantic import TypeAdapter

        return TypeAdapter(annotation).validate_python(value)
    except Exception:
        return value


def _unfaithful(value: Any) -> bool:
    if isinstance(value, dict):
        if _UNFAITHFUL_KEYS & value.keys():
            return True
        return any(_unfaithful(v) for v in value.values())
    if isinstance(value, list):
        return any(_unfaithful(v) for v in value)
    return False


# -- divergence -----------------------------------------------------------------------


@dataclass(frozen=True)
class StepDiff:
    step: int
    expected: SpanRecord | None
    actual: SpanRecord | None

    @property
    def description(self) -> str:
        if self.expected is None:
            assert self.actual is not None
            return f"extra call {self.actual.kind.value} {self.actual.name!r}"
        if self.actual is None:
            return f"missing call {self.expected.kind.value} {self.expected.name!r}"
        if self.expected.name != self.actual.name or self.expected.kind != self.actual.kind:
            return (
                f"called {self.actual.kind.value} {self.actual.name!r} instead of "
                f"{self.expected.kind.value} {self.expected.name!r}"
            )
        return f"{self.actual.kind.value} {self.actual.name!r} called with different input"


@dataclass
class Divergence:
    """How the replayable calls of two runs line up."""

    steps_a: int
    steps_b: int
    first: StepDiff | None  # first step whose call (name or input) differs
    output_changes: list[int] = field(default_factory=list)  # same call, different output

    @property
    def identical(self) -> bool:
        return self.first is None and not self.output_changes


def diverge(a: Iterable[SpanRecord], b: Iterable[SpanRecord]) -> Divergence:
    """Compare the call sequences of run ``a`` (e.g. the recording) and run ``b``."""
    steps_a, steps_b = replayable_steps(a), replayable_steps(b)
    first: StepDiff | None = None
    changes: list[int] = []
    for i in range(max(len(steps_a), len(steps_b))):
        sa = steps_a[i] if i < len(steps_a) else None
        sb = steps_b[i] if i < len(steps_b) else None
        if sa is None or sb is None or span_key(sa) != span_key(sb):
            first = StepDiff(step=i, expected=sa, actual=sb)
            break
        if sa.output != sb.output or sa.status != sb.status:
            changes.append(i)
    return Divergence(
        steps_a=len(steps_a), steps_b=len(steps_b), first=first, output_changes=changes
    )
