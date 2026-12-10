"""Destinations for finished spans and runs."""

from __future__ import annotations

import threading
from typing import TYPE_CHECKING, Protocol, runtime_checkable

if TYPE_CHECKING:
    from uuid import UUID

    from agenteval.tracing.schema import RunRecord, SpanRecord


@runtime_checkable
class SpanSink(Protocol):
    """Receives spans as they end and the run record once the run finishes.

    ``emit`` is called on the hot path (possibly from several threads) and must be cheap;
    persistence belongs in ``close``.
    """

    def emit(self, span: SpanRecord) -> None: ...

    def close(self, run: RunRecord) -> None: ...


class MemorySink:
    """Keeps everything in memory. Used in tests and for in-process inspection."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.spans: list[SpanRecord] = []
        self.runs: dict[UUID, RunRecord] = {}

    def emit(self, span: SpanRecord) -> None:
        with self._lock:
            self.spans.append(span)

    def close(self, run: RunRecord) -> None:
        with self._lock:
            self.runs[run.run_id] = run

    def spans_for(self, run_id: UUID) -> list[SpanRecord]:
        with self._lock:
            return sorted((s for s in self.spans if s.run_id == run_id), key=lambda s: s.seq)
