"""Span sink that persists each run to the database when it finishes."""

from __future__ import annotations

import threading
from typing import TYPE_CHECKING

from agenteval.store.repositories import open_repository

if TYPE_CHECKING:
    from agenteval.config import Settings
    from agenteval.store.repositories import RunRepository
    from agenteval.tracing.schema import RunRecord, SpanRecord


class StoreSink:
    """Buffers spans in memory and writes the run plus its spans in one transaction.

    Nothing touches the database while the agent is running. A run that raises is still
    written (with status ``error``); a process killed mid-run loses that run.
    """

    def __init__(self, repository: RunRepository) -> None:
        self._repository = repository
        self._lock = threading.Lock()
        self._spans: list[SpanRecord] = []

    @classmethod
    def from_settings(cls, settings: Settings | None = None) -> StoreSink:
        return cls(open_repository(settings))

    def emit(self, span: SpanRecord) -> None:
        with self._lock:
            self._spans.append(span)

    def close(self, run: RunRecord) -> None:
        with self._lock:
            spans = [s for s in self._spans if s.run_id == run.run_id]
            self._spans = [s for s in self._spans if s.run_id != run.run_id]
        self._repository.save(run, spans)
