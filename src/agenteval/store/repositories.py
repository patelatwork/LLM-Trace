"""Read/write access to persisted runs and spans."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING, Any
from uuid import UUID

from sqlalchemy import select

from agenteval.config import Settings, get_settings
from agenteval.store.blobs import DbBlobStore, FileBlobStore
from agenteval.store.db import ensure_schema, make_engine, session_factory
from agenteval.store.models import Run, Span
from agenteval.tracing.schema import (
    RunRecord,
    RunStatus,
    RunTree,
    SpanEvent,
    SpanKind,
    SpanRecord,
    SpanStatus,
)

if TYPE_CHECKING:
    from collections.abc import Sequence

    from sqlalchemy.orm import Session, sessionmaker

    from agenteval.store.blobs import BlobStore

LATEST = "latest"
_HEX = frozenset("0123456789abcdef")


class RunNotFoundError(LookupError):
    pass


class AmbiguousRunIdError(LookupError):
    pass


class RunRepository:
    def __init__(
        self, sessions: sessionmaker[Session], blobs: BlobStore, *, inline_limit: int
    ) -> None:
        self._sessions = sessions
        self._blobs = blobs
        self._inline_limit = inline_limit

    @property
    def sessions(self) -> sessionmaker[Session]:
        return self._sessions

    def save(self, run: RunRecord, spans: Sequence[SpanRecord]) -> None:
        """Insert a finished run and all its spans in one transaction."""
        with self._sessions.begin() as session:
            self.add(session, run, spans)

    def add(self, session: Session, run: RunRecord, spans: Sequence[SpanRecord]) -> None:
        """Add a run and its spans to ``session`` (the caller commits)."""
        session.add(_run_row(run))
        session.flush()  # the run row must exist before spans reference it
        session.add_all(self._span_row(s) for s in spans)

    def root_outputs(self, run_ids: Sequence[UUID]) -> dict[UUID, Any]:
        """The output of each run's first span (the agent's return value under ``evaluate``)."""
        return {k: v for k, (_, v) in self.root_payloads(run_ids).items()}

    def root_payloads(self, run_ids: Sequence[UUID]) -> dict[UUID, tuple[Any, Any]]:
        """(input, output) of each run's first span: the task input and the agent's answer."""
        if not run_ids:
            return {}
        out: dict[UUID, tuple[Any, Any]] = {}
        with self._sessions() as session:
            for start in range(0, len(run_ids), 500):
                chunk = list(run_ids[start : start + 500])
                rows = session.scalars(select(Span).where(Span.run_id.in_(chunk), Span.seq == 0))
                for row in rows:
                    out[row.run_id] = (
                        self._load_payload(row.input_json, row.input_ref, True),
                        self._load_payload(row.output_json, row.output_ref, True),
                    )
        return out

    def get_run(self, run_id: UUID) -> RunRecord:
        with self._sessions() as session:
            row = session.get(Run, run_id)
            if row is None:
                raise RunNotFoundError(str(run_id))
            return _run_record(row)

    def get_spans(self, run_id: UUID, *, resolve_payloads: bool = True) -> list[SpanRecord]:
        with self._sessions() as session:
            rows = session.scalars(select(Span).where(Span.run_id == run_id).order_by(Span.seq))
            return [self._span_record(r, resolve_payloads) for r in rows]

    def get_tree(self, run_id: UUID, *, resolve_payloads: bool = True) -> RunTree:
        return RunTree.build(
            self.get_run(run_id), self.get_spans(run_id, resolve_payloads=resolve_payloads)
        )

    def list_runs(self, *, limit: int = 20) -> list[RunRecord]:
        with self._sessions() as session:
            rows = session.scalars(select(Run).order_by(Run.started_at.desc()).limit(limit))
            return [_run_record(r) for r in rows]

    def resolve_id(self, ref: str) -> UUID:
        """Resolve ``latest``, a full run id, or a unique prefix of one (like git)."""
        if ref == LATEST:
            runs = self.list_runs(limit=1)
            if not runs:
                raise RunNotFoundError("no runs recorded yet")
            return runs[0].run_id
        with self._sessions() as session:
            return resolve_prefix(session, Run.id, ref, "run")

    def _span_row(self, span: SpanRecord) -> Span:
        input_json, input_ref = self._store_payload(span.input)
        output_json, output_ref = self._store_payload(span.output)
        return Span(
            id=span.span_id,
            run_id=span.run_id,
            parent_id=span.parent_id,
            seq=span.seq,
            name=span.name[:200],
            kind=span.kind.value,
            status=span.status.value,
            started_at=span.started_at,
            ended_at=span.ended_at,
            latency_ms=span.latency_ms,
            input_json=input_json,
            input_ref=input_ref,
            output_json=output_json,
            output_ref=output_ref,
            error=span.error,
            model=span.model,
            input_tokens=span.input_tokens,
            output_tokens=span.output_tokens,
            cost_usd=span.cost_usd,
            input_hash=span.input_hash,
            attributes_json=span.attributes or None,
            events_json=[e.model_dump(mode="json") for e in span.events] or None,
        )

    def _store_payload(self, value: Any) -> tuple[Any, str | None]:
        if value is None:
            return None, None
        data = json.dumps(value, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        if len(data) <= self._inline_limit:
            return value, None
        return None, self._blobs.put(data)

    def _load_payload(self, inline: Any, ref: str | None, resolve: bool) -> Any:
        if ref is None:
            return inline
        if not resolve:
            return {"$blob": ref}
        return json.loads(self._blobs.get(ref))

    def _span_record(self, row: Span, resolve: bool) -> SpanRecord:
        return SpanRecord(
            span_id=row.id,
            run_id=row.run_id,
            parent_id=row.parent_id,
            seq=row.seq,
            name=row.name,
            kind=SpanKind(row.kind),
            status=SpanStatus(row.status),
            started_at=_utc(row.started_at),
            ended_at=_utc(row.ended_at),
            latency_ms=row.latency_ms,
            input=self._load_payload(row.input_json, row.input_ref, resolve),
            output=self._load_payload(row.output_json, row.output_ref, resolve),
            error=row.error,
            model=row.model,
            input_tokens=row.input_tokens,
            output_tokens=row.output_tokens,
            cost_usd=row.cost_usd,
            input_hash=row.input_hash,
            attributes=row.attributes_json or {},
            events=[SpanEvent.model_validate(e) for e in row.events_json or []],
        )


def resolve_prefix(session: Session, column: Any, ref: str, what: str) -> UUID:
    """Resolve a full id or a unique prefix of one (like git) against a uuid ``column``."""
    prefix = ref.replace("-", "").lower()
    if not prefix or len(prefix) > 32 or not set(prefix) <= _HEX:
        raise RunNotFoundError(f"not a {what} id: {ref!r}")
    # Range scan instead of LIKE: portable across SQLite and Postgres uuid columns.
    low = UUID(prefix.ljust(32, "0"))
    high = UUID(prefix.ljust(32, "f"))
    ids: list[Any] = list(
        session.scalars(select(column).where(column >= low, column <= high).limit(2))
    )
    if not ids:
        raise RunNotFoundError(f"no {what} matches {ref!r}")
    if len(ids) > 1:
        raise AmbiguousRunIdError(f"{ref!r} matches more than one {what}; use a longer prefix")
    return UUID(str(ids[0]))


def _run_row(run: RunRecord) -> Run:
    return Run(
        id=run.run_id,
        name=run.name,
        experiment_id=run.experiment_id,
        task_id=run.task_id,
        replay_of=run.replay_of,
        replay_mode=run.replay_mode,
        seed=run.seed,
        status=run.status.value,
        started_at=run.started_at,
        ended_at=run.ended_at,
        latency_ms=run.latency_ms,
        input_tokens=run.input_tokens,
        output_tokens=run.output_tokens,
        cost_usd=run.cost_usd,
        error=run.error,
        metadata_json=run.metadata or None,
    )


def _run_record(row: Run) -> RunRecord:
    return RunRecord(
        run_id=row.id,
        name=row.name,
        experiment_id=row.experiment_id,
        task_id=row.task_id,
        replay_of=row.replay_of,
        replay_mode=row.replay_mode,
        seed=row.seed,
        status=RunStatus(row.status),
        started_at=_utc(row.started_at),
        ended_at=_utc(row.ended_at) if row.ended_at else None,
        latency_ms=row.latency_ms,
        input_tokens=row.input_tokens,
        output_tokens=row.output_tokens,
        cost_usd=row.cost_usd,
        error=row.error,
        metadata=row.metadata_json or {},
    )


def open_repository(settings: Settings | None = None) -> RunRepository:
    """Repository for the configured database, creating the schema if the DB is empty."""
    settings = settings or get_settings()
    return _open(
        settings.db_url, str(settings.blob_dir), settings.blob_store, settings.inline_payload_limit
    )


@lru_cache(maxsize=8)
def _open(db_url: str, blob_dir: str, blob_store: str, inline_limit: int) -> RunRepository:
    engine = make_engine(db_url)
    ensure_schema(engine)
    sessions = session_factory(engine)
    if blob_store == "auto":
        blob_store = "files" if engine.dialect.name == "sqlite" else "db"
    blobs: BlobStore = (
        DbBlobStore(sessions) if blob_store == "db" else FileBlobStore(Path(blob_dir))
    )
    repo = RunRepository(sessions, blobs, inline_limit=inline_limit)
    _REPOS.append(repo)
    return repo


def close_all() -> None:
    """Dispose every cached engine (closing pooled connections) and forget them."""
    for repo in _REPOS:
        bind = repo.sessions.kw.get("bind")
        if bind is not None:
            bind.dispose()
    _open.cache_clear()
    _REPOS.clear()


_REPOS: list[RunRepository] = []  # what _open has cached, so close_all can dispose it


def _utc(value: datetime) -> datetime:
    """SQLite returns naive datetimes even for timezone-aware columns; all ours are UTC."""
    return value.replace(tzinfo=UTC) if value.tzinfo is None else value
