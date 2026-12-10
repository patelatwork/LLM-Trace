"""Span and run lifecycle, propagated through ``contextvars``.

Propagation is async-safe: each asyncio task gets a copy of the context, so concurrent
tasks nest under whichever span was active when they were created. Plain threads do not
inherit context; submit work with ``contextvars.copy_context().run`` to keep nesting.
Spans opened outside any :class:`run` are detached and discarded.
"""

from __future__ import annotations

import itertools
import threading
import traceback
from contextvars import ContextVar, Token
from datetime import UTC, datetime, timedelta
from time import perf_counter_ns
from typing import TYPE_CHECKING, Any, TypeVar
from uuid import UUID

from agenteval._ids import uuid7
from agenteval.tracing import semconv
from agenteval.tracing.schema import (
    RunRecord,
    RunStatus,
    SpanEvent,
    SpanKind,
    SpanRecord,
    SpanStatus,
)
from agenteval.tracing.serialize import to_jsonable

if TYPE_CHECKING:
    from types import TracebackType

    from agenteval.tracing.sinks import SpanSink

T = TypeVar("T")
N = TypeVar("N", int, float)

DETACHED_RUN_ID = UUID(int=0)

_current_run: ContextVar[RunHandle | None] = ContextVar("agenteval_run", default=None)
_current_span: ContextVar[ActiveSpan | None] = ContextVar("agenteval_span", default=None)


def current_run() -> RunHandle | None:
    return _current_run.get()


def current_span() -> ActiveSpan | None:
    return _current_span.get()


def _utcnow() -> datetime:
    return datetime.now(UTC)


def _describe(exc: BaseException) -> str:
    message = str(exc)
    return f"{type(exc).__qualname__}: {message}" if message else type(exc).__qualname__


class ActiveSpan:
    """A span that has started but not ended. Not meant to be shared across threads."""

    def __init__(
        self,
        name: str,
        kind: SpanKind,
        *,
        run: RunHandle | None,
        parent: ActiveSpan | None,
        attributes: dict[str, Any] | None = None,
    ) -> None:
        self.span_id = uuid7()
        self.name = name
        self.kind = kind
        self.run = run
        self.parent = parent
        self.parent_id = parent.span_id if parent is not None else None
        self.seq = run.next_seq() if run is not None else -1
        self.started_at = _utcnow()
        self._t0 = perf_counter_ns()
        self.status = SpanStatus.OK
        self.input: Any = None
        self.output: Any = None
        self.error: str | None = None
        self.model: str | None = None
        self.input_tokens: int | None = None
        self.output_tokens: int | None = None
        self.cost_usd: float | None = None
        self.input_hash: str | None = None
        self.attributes: dict[str, Any] = {}
        self.events: list[SpanEvent] = []
        self._record: SpanRecord | None = None
        for key, value in (attributes or {}).items():
            self.set_attribute(key, value)

    @property
    def ended(self) -> bool:
        return self._record is not None

    def is_descendant_of(self, other: ActiveSpan) -> bool:
        node = self.parent
        while node is not None:
            if node is other:
                return True
            node = node.parent
        return False

    def set_input(self, value: Any) -> None:
        self.input = to_jsonable(value)

    def set_output(self, value: Any) -> None:
        self.output = to_jsonable(value)

    def set_attribute(self, key: str, value: Any) -> None:
        self.attributes[key] = to_jsonable(value)

    def add_event(self, name: str, **attributes: Any) -> None:
        self.events.append(
            SpanEvent(
                name=name,
                timestamp=_utcnow(),
                attributes={k: to_jsonable(v) for k, v in attributes.items()},
            )
        )

    def record_llm(
        self,
        *,
        model: str | None = None,
        provider: str | None = None,
        input_tokens: int | None = None,
        output_tokens: int | None = None,
        cost_usd: float | None = None,
        temperature: float | None = None,
        seed: int | None = None,
    ) -> None:
        """Record model identity, sampling parameters and usage; ``None`` leaves a field as is."""
        if model is not None:
            self.model = model
            self.attributes[semconv.GEN_AI_REQUEST_MODEL] = model
        if provider is not None:
            self.attributes[semconv.GEN_AI_PROVIDER_NAME] = provider
        if input_tokens is not None:
            self.input_tokens = input_tokens
            self.attributes[semconv.GEN_AI_USAGE_INPUT_TOKENS] = input_tokens
        if output_tokens is not None:
            self.output_tokens = output_tokens
            self.attributes[semconv.GEN_AI_USAGE_OUTPUT_TOKENS] = output_tokens
        if cost_usd is not None:
            self.cost_usd = cost_usd
            self.attributes[semconv.AGENTEVAL_COST_USD] = cost_usd
        if temperature is not None:
            self.attributes[semconv.GEN_AI_REQUEST_TEMPERATURE] = temperature
        if seed is not None:
            self.attributes[semconv.GEN_AI_REQUEST_SEED] = seed

    def record_exception(self, exc: BaseException) -> None:
        self.status = SpanStatus.ERROR
        self.error = _describe(exc)
        self.add_event(
            semconv.EXCEPTION_EVENT,
            **{
                semconv.EXCEPTION_TYPE: type(exc).__qualname__,
                semconv.EXCEPTION_MESSAGE: str(exc),
                semconv.EXCEPTION_STACKTRACE: "".join(traceback.format_exception(exc)),
            },
        )

    def end(self) -> SpanRecord:
        """Finish the span and hand it to the run's sink. Idempotent."""
        if self._record is not None:
            return self._record
        latency_ns = perf_counter_ns() - self._t0
        self._record = SpanRecord(
            span_id=self.span_id,
            run_id=self.run.run_id if self.run is not None else DETACHED_RUN_ID,
            parent_id=self.parent_id,
            seq=self.seq,
            name=self.name,
            kind=self.kind,
            status=self.status,
            started_at=self.started_at,
            ended_at=self.started_at + timedelta(microseconds=latency_ns / 1000),
            latency_ms=latency_ns / 1e6,
            input=self.input,
            output=self.output,
            error=self.error,
            model=self.model,
            input_tokens=self.input_tokens,
            output_tokens=self.output_tokens,
            cost_usd=self.cost_usd,
            input_hash=self.input_hash,
            attributes=self.attributes,
            events=self.events,
        )
        if self.run is not None:
            self.run.emit(self._record)
        return self._record


class RunHandle:
    """State for one in-progress run: sequence counter, usage totals, sink."""

    def __init__(
        self,
        sink: SpanSink,
        *,
        name: str | None,
        experiment_id: UUID | None,
        task_id: UUID | None,
        seed: int | None,
        replay_of: UUID | None,
        replay_mode: str | None,
        metadata: dict[str, Any],
    ) -> None:
        self.run_id = uuid7()
        self.sink = sink
        self.name = name
        self.experiment_id = experiment_id
        self.task_id = task_id
        self.seed = seed
        self.replay_of = replay_of
        self.replay_mode = replay_mode
        self.metadata = {k: to_jsonable(v) for k, v in metadata.items()}
        self.started_at = _utcnow()
        self._t0 = perf_counter_ns()
        self._seq = itertools.count()
        self._lock = threading.Lock()
        self._input_tokens: int | None = None
        self._output_tokens: int | None = None
        self._cost_usd: float | None = None

    def next_seq(self) -> int:
        with self._lock:
            return next(self._seq)

    def emit(self, span: SpanRecord) -> None:
        if span.kind is SpanKind.LLM:
            with self._lock:
                self._input_tokens = _add(self._input_tokens, span.input_tokens)
                self._output_tokens = _add(self._output_tokens, span.output_tokens)
                self._cost_usd = _add(self._cost_usd, span.cost_usd)
        self.sink.emit(span)

    def finish(self, exc: BaseException | None) -> RunRecord:
        latency_ns = perf_counter_ns() - self._t0
        return RunRecord(
            run_id=self.run_id,
            name=self.name,
            experiment_id=self.experiment_id,
            task_id=self.task_id,
            replay_of=self.replay_of,
            replay_mode=self.replay_mode,
            seed=self.seed,
            status=RunStatus.ERROR if exc is not None else RunStatus.OK,
            started_at=self.started_at,
            ended_at=self.started_at + timedelta(microseconds=latency_ns / 1000),
            latency_ms=latency_ns / 1e6,
            input_tokens=self._input_tokens,
            output_tokens=self._output_tokens,
            cost_usd=self._cost_usd,
            error=_describe(exc) if exc is not None else None,
            metadata=self.metadata,
        )


def _add(total: N | None, value: N | None) -> N | None:
    if value is None:
        return total
    return value if total is None else total + value


def open_ancestor(active: ActiveSpan | None) -> ActiveSpan | None:
    """``active`` if still open, else its nearest open ancestor.

    The current span can be stale when a framework ends a span from a different context
    than the one that started it (LangGraph does this under ``ainvoke``); an ended span
    must never become a parent.
    """
    while active is not None and active.ended:
        active = active.parent
    return active


def start_span(
    name: str,
    kind: SpanKind,
    *,
    parent: ActiveSpan | None = None,
    attributes: dict[str, Any] | None = None,
) -> ActiveSpan:
    """Create a span under ``parent`` (default: the current span) without activating it."""
    run_handle = _current_run.get()
    if parent is None:
        parent = _current_span.get()
    parent = open_ancestor(parent)
    if parent is not None and parent.run is not run_handle:
        parent = None
    return ActiveSpan(name, kind, run=run_handle, parent=parent, attributes=attributes)


class span:  # noqa: N801 - reads like a function: ``with span(...)``
    """Open a span as a sync or async context manager and make it the current span."""

    def __init__(self, name: str, kind: SpanKind = SpanKind.AGENT_STEP, **attributes: Any) -> None:
        self._name = name
        self._kind = kind
        self._attributes = attributes
        self._span: ActiveSpan | None = None
        self._token: Token[ActiveSpan | None] | None = None

    def __enter__(self) -> ActiveSpan:
        self._span = start_span(self._name, self._kind, attributes=self._attributes)
        self._token = _current_span.set(self._span)
        return self._span

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        assert self._span is not None
        assert self._token is not None
        if exc is not None:
            self._span.record_exception(exc)
        _reset(_current_span, self._token)
        self._span.end()

    async def __aenter__(self) -> ActiveSpan:
        return self.__enter__()

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.__exit__(exc_type, exc, tb)


class run:  # noqa: N801 - reads like a function: ``with run(...)``
    """Record everything traced inside the block as one run.

    Without an explicit ``sink`` the run is persisted to the configured database.
    """

    def __init__(
        self,
        *,
        name: str | None = None,
        sink: SpanSink | None = None,
        experiment_id: UUID | None = None,
        task_id: UUID | None = None,
        seed: int | None = None,
        replay_of: UUID | None = None,
        replay_mode: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        self._name = name
        self._sink = sink
        self._experiment_id = experiment_id
        self._task_id = task_id
        self._seed = seed
        self._replay_of = replay_of
        self._replay_mode = replay_mode
        self._metadata = metadata or {}
        self._handle: RunHandle | None = None
        self._run_token: Token[RunHandle | None] | None = None
        self._span_token: Token[ActiveSpan | None] | None = None
        self.record: RunRecord | None = None

    def __enter__(self) -> RunHandle:
        if _current_run.get() is not None:
            raise RuntimeError("agenteval.run() blocks cannot be nested")
        self._handle = RunHandle(
            self._sink if self._sink is not None else _default_sink(),
            name=self._name,
            experiment_id=self._experiment_id,
            task_id=self._task_id,
            seed=self._seed,
            replay_of=self._replay_of,
            replay_mode=self._replay_mode,
            metadata=self._metadata,
        )
        self._run_token = _current_run.set(self._handle)
        self._span_token = _current_span.set(None)  # spans from outside the run are not parents
        return self._handle

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        assert self._handle is not None
        assert self._run_token is not None
        assert self._span_token is not None
        _reset(_current_span, self._span_token)
        _reset(_current_run, self._run_token)
        self.record = self._handle.finish(exc)
        self._handle.sink.close(self.record)

    async def __aenter__(self) -> RunHandle:
        return self.__enter__()

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.__exit__(exc_type, exc, tb)


def _reset(var: ContextVar[T], token: Token[T]) -> None:
    try:
        var.reset(token)
    except ValueError:  # exited in a different context than entered; restore by value
        if token.old_value is not Token.MISSING:
            var.set(token.old_value)


def _default_sink() -> SpanSink:
    from agenteval.store.sink import StoreSink

    return StoreSink.from_settings()
