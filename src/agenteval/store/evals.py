"""Persistence for suites, tasks, experiments and scores."""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any, cast
from uuid import UUID

from sqlalchemy import delete, func, select

from agenteval._ids import uuid7
from agenteval.evals.results import (
    ExperimentRecord,
    ExperimentResult,
    ScoreRecord,
    TaskResult,
)
from agenteval.evals.suite import SuiteFormatError
from agenteval.store.models import Experiment, HumanLabel, Run, Score, Suite, Task
from agenteval.store.repositories import (
    LATEST,
    RunNotFoundError,
    RunRepository,
    open_repository,
    resolve_prefix,
)
from agenteval.tracing.schema import RunStatus

if TYPE_CHECKING:
    from agenteval.config import Settings
    from agenteval.evals.suite import Suite as SuiteData
    from agenteval.evals.suite import Task as SuiteTask
    from agenteval.tracing.schema import RunRecord, SpanRecord

ERRORED_KEY = "$errored"


class SuiteVersionConflictError(ValueError):
    pass


class DatasetNotFoundError(SuiteFormatError):
    pass


class DatasetInUseError(ValueError):
    pass


@dataclass(frozen=True)
class DatasetRecord:
    """One stored version of a dataset (a suite), with how much it has been used."""

    suite_id: UUID
    name: str
    version: str
    suite_hash: str
    description: str | None
    created_at: datetime
    n_tasks: int
    n_experiments: int
    last_used_at: datetime | None


@dataclass(frozen=True)
class StoreCounts:
    experiments: int
    runs: int
    datasets: int
    tasks: int
    cost_usd: float


@dataclass(frozen=True)
class LabelRecord:
    """A human's verdict on one run, for the evaluator (rubric) it calibrates."""

    run_id: UUID
    rubric: str
    labeler: str
    passed: bool | None = None
    score: float | None = None  # on the judge's raw scale, for scale judges
    note: str | None = None
    task_id: str | None = None


class EvalRepository:
    def __init__(self, runs: RunRepository) -> None:
        self.runs = runs
        self._sessions = runs.sessions

    # -- writes ------------------------------------------------------------------------

    def ensure_suite(self, suite: SuiteData) -> UUID:
        """Store the suite and its tasks once; later calls with the same content are no-ops."""
        suite_id = suite.suite_id
        version = suite.resolved_version
        with self._sessions.begin() as session:
            if session.get(Suite, suite_id) is not None:
                return suite_id
            clash = session.scalar(
                select(Suite).where(Suite.name == suite.name, Suite.version == version)
            )
            if clash is not None:
                raise SuiteVersionConflictError(
                    f"suite {suite.name!r} version {version!r} already exists with different "
                    "tasks; change the version (or omit it to version by content hash)"
                )
            session.add(
                Suite(
                    id=suite_id,
                    name=suite.name,
                    version=version,
                    suite_hash=suite.suite_hash,
                    description=suite.description,
                    created_at=datetime.now(UTC),
                )
            )
            session.flush()
            session.add_all(
                Task(
                    id=suite.task_uuid(task),
                    suite_id=suite_id,
                    external_id=task.id,
                    input_json=task.input,
                    expected_json=task.expected,
                    metadata_json=task.metadata or None,
                    position=position,
                )
                for position, task in enumerate(suite.tasks)
            )
        return suite_id

    def create_experiment(self, record: ExperimentRecord, suite_id: UUID | None) -> None:
        with self._sessions.begin() as session:
            session.add(
                Experiment(
                    id=record.experiment_id,
                    name=record.name,
                    suite_id=suite_id,
                    config_json=record.config,
                    git_sha=record.git_sha,
                    created_at=record.created_at,
                )
            )

    def save_result(
        self, run: RunRecord, spans: Sequence[SpanRecord], scores: Sequence[ScoreRecord]
    ) -> None:
        """Insert a run, its spans and its scores in one transaction."""
        with self._sessions.begin() as session:
            self.runs.add(session, run, spans)
            session.add_all(_score_row(run.run_id, s) for s in scores)

    def save_label(self, label: LabelRecord) -> None:
        """Insert or replace one labeler's label for a run under a rubric."""
        with self._sessions.begin() as session:
            row = session.scalar(
                select(HumanLabel).where(
                    HumanLabel.run_id == label.run_id,
                    HumanLabel.rubric == label.rubric,
                    HumanLabel.labeler == label.labeler,
                )
            )
            if row is None:
                if session.get(Run, label.run_id) is None:
                    raise RunNotFoundError(f"no run {label.run_id}")
                row = HumanLabel(
                    id=uuid7(),
                    run_id=label.run_id,
                    rubric=label.rubric[:100],
                    labeler=label.labeler[:100],
                )
                session.add(row)
            row.passed = label.passed
            row.score = label.score
            row.note = label.note
            row.created_at = datetime.now(UTC)

    def labels_for(self, experiment_id: UUID, rubric: str) -> list[LabelRecord]:
        with self._sessions() as session:
            rows: Sequence[tuple[HumanLabel, dict[str, Any] | None]] = session.execute(
                select(HumanLabel, Run.metadata_json)
                .join(Run, HumanLabel.run_id == Run.id)
                .where(Run.experiment_id == experiment_id, HumanLabel.rubric == rubric)
                .order_by(HumanLabel.created_at)
            ).all()
        records = []
        for label, meta in rows:
            info = meta or {}
            records.append(
                LabelRecord(
                    run_id=label.run_id,
                    rubric=label.rubric,
                    labeler=label.labeler,
                    passed=label.passed,
                    score=label.score,
                    note=label.note,
                    task_id=str(info.get("task", "")) or None,
                )
            )
        return records

    def task_expected(self, task_id: UUID) -> Any:
        with self._sessions() as session:
            task = session.get(Task, task_id)
            return task.expected_json if task is not None else None

    def scores_for_run(self, run_id: UUID) -> list[ScoreRecord]:
        with self._sessions() as session:
            rows = session.scalars(select(Score).where(Score.run_id == run_id))
            return sorted((_score_record(r) for r in rows), key=lambda s: s.evaluator)

    def tasks_expected(self, task_ids: Sequence[UUID]) -> dict[UUID, Any]:
        if not task_ids:
            return {}
        with self._sessions() as session:
            rows = session.scalars(select(Task).where(Task.id.in_(list(set(task_ids)))))
            return {t.id: t.expected_json for t in rows}

    def experiment_of_run(self, run_id: UUID) -> UUID | None:
        with self._sessions() as session:
            run = session.get(Run, run_id)
            return run.experiment_id if run is not None else None

    # -- reads -------------------------------------------------------------------------

    def resolve_experiment(self, ref: str) -> UUID:
        with self._sessions() as session:
            if ref == LATEST:
                latest = session.scalar(
                    select(Experiment.id).order_by(Experiment.created_at.desc()).limit(1)
                )
                if latest is None:
                    raise RunNotFoundError("no experiments recorded yet")
                return latest
            by_name = session.scalar(
                select(Experiment.id)
                .where(Experiment.name == ref)
                .order_by(Experiment.created_at.desc())
                .limit(1)
            )
            if by_name is not None:
                return by_name
            return resolve_prefix(session, Experiment.id, ref, "experiment")

    def previous_experiment(self, name: str, *, before: ExperimentRecord) -> UUID | None:
        """The latest experiment called ``name`` created before ``before`` (excluding it),
        preferring one on the same suite."""
        with self._sessions() as session:
            rows = session.execute(
                select(Experiment.id, Suite.suite_hash)
                .outerjoin(Suite, Experiment.suite_id == Suite.id)
                .where(
                    Experiment.name == name,
                    Experiment.id != before.experiment_id,
                    Experiment.created_at <= before.created_at,
                )
                .order_by(Experiment.created_at.desc())
                .limit(50)
            ).all()
        if not rows:
            return None
        same_suite = [eid for eid, suite_hash in rows if suite_hash == before.suite_hash]
        return UUID(str(same_suite[0] if same_suite else rows[0][0]))

    def list_experiments(self, *, limit: int = 20) -> list[ExperimentRecord]:
        with self._sessions() as session:
            rows = session.execute(
                select(Experiment, Suite)
                .outerjoin(Suite, Experiment.suite_id == Suite.id)
                .order_by(Experiment.created_at.desc())
                .limit(limit)
            ).all()
            return [_experiment_record(e, s) for e, s in rows]

    def run_counts(self, experiment_ids: Sequence[UUID]) -> dict[UUID, int]:
        if not experiment_ids:
            return {}
        with self._sessions() as session:
            rows = session.execute(
                select(Run.experiment_id, func.count())
                .where(Run.experiment_id.in_(list(experiment_ids)))
                .group_by(Run.experiment_id)
            ).all()
            return {UUID(str(eid)): int(n) for eid, n in rows}

    def get_experiment(self, experiment_id: UUID) -> ExperimentResult:
        with self._sessions() as session:
            row = session.execute(
                select(Experiment, Suite)
                .outerjoin(Suite, Experiment.suite_id == Suite.id)
                .where(Experiment.id == experiment_id)
            ).first()
            if row is None:
                raise RunNotFoundError(f"no experiment {experiment_id}")
            record = _experiment_record(row[0], row[1])
            runs = list(
                session.scalars(
                    select(Run).where(Run.experiment_id == experiment_id).order_by(Run.started_at)
                )
            )
            run_ids = [r.id for r in runs]
            scores: dict[UUID, list[ScoreRecord]] = {}
            for start in range(0, len(run_ids), 500):
                chunk = run_ids[start : start + 500]
                for score in session.scalars(select(Score).where(Score.run_id.in_(chunk))):
                    scores.setdefault(score.run_id, []).append(_score_record(score))
        outputs = self.runs.root_outputs(run_ids)
        results = []
        for run in runs:
            meta = run.metadata_json or {}
            results.append(
                TaskResult(
                    task_id=str(meta.get("task", run.task_id)),
                    repeat=int(meta.get("repeat", 0)),
                    run_id=run.id,
                    status=RunStatus(run.status),
                    output=outputs.get(run.id),
                    error=run.error,
                    latency_ms=run.latency_ms,
                    cost_usd=run.cost_usd,
                    input_tokens=run.input_tokens,
                    output_tokens=run.output_tokens,
                    scores=sorted(scores.get(run.id, []), key=lambda s: s.evaluator),
                )
            )
        return ExperimentResult(experiment=record, results=results)

    # -- datasets ----------------------------------------------------------------------

    def list_datasets(self, name: str | None = None) -> list[DatasetRecord]:
        """Every stored dataset version (newest first), or only the versions of ``name``."""
        task_counts = (
            select(Task.suite_id, func.count().label("n")).group_by(Task.suite_id).subquery()
        )
        usage = (
            select(
                Experiment.suite_id,
                func.count().label("n"),
                func.max(Experiment.created_at).label("last"),
            )
            .group_by(Experiment.suite_id)
            .subquery()
        )
        query = (
            select(Suite, task_counts.c.n, usage.c.n, usage.c.last)
            .outerjoin(task_counts, task_counts.c.suite_id == Suite.id)
            .outerjoin(usage, usage.c.suite_id == Suite.id)
            .order_by(Suite.created_at.desc())
        )
        if name is not None:
            query = query.where(Suite.name == name)
        with self._sessions() as session:
            rows: Sequence[tuple[Suite, int | None, int | None, datetime | None]] = [
                cast("tuple[Suite, int | None, int | None, datetime | None]", tuple(row))
                for row in session.execute(query).all()
            ]
        return [
            DatasetRecord(
                suite_id=suite.id,
                name=suite.name,
                version=suite.version,
                suite_hash=suite.suite_hash,
                description=suite.description,
                created_at=_utc(suite.created_at),
                n_tasks=int(n_tasks or 0),
                n_experiments=int(n_exp or 0),
                last_used_at=_utc(last) if last is not None else None,
            )
            for suite, n_tasks, n_exp, last in rows
        ]

    def get_dataset(self, name: str, version: str | None = None) -> DatasetRecord:
        """A dataset's newest version, or the one called ``version``."""
        versions = self.list_datasets(name)
        if version is not None:
            versions = [v for v in versions if v.version == version]
        if not versions:
            what = f"{name!r} version {version!r}" if version else repr(name)
            raise DatasetNotFoundError(f"no dataset {what}")
        return versions[0]

    def dataset_tasks(
        self,
        suite_id: UUID,
        *,
        offset: int = 0,
        limit: int | None = None,
        search: str | None = None,
    ) -> tuple[int, list[SuiteTask]]:
        """A page of a stored dataset's tasks in their original order, and how many match."""
        from agenteval.evals.suite import Task as SuiteTask

        order = (Task.position.is_(None), Task.position, Task.external_id)
        with self._sessions() as session:
            base = select(Task).where(Task.suite_id == suite_id)
            if search:
                needle = search.lower()
                rows = [
                    t for t in session.scalars(base.order_by(*order)) if needle in _task_text(t)
                ]
                total = len(rows)
                rows = rows[offset : None if limit is None else offset + limit]
            else:
                total = int(
                    session.scalar(
                        select(func.count()).select_from(Task).where(Task.suite_id == suite_id)
                    )
                    or 0
                )
                page = base.order_by(*order).offset(offset)
                if limit is not None:
                    page = page.limit(limit)
                rows = list(session.scalars(page))
        return total, [
            SuiteTask(
                id=t.external_id,
                input=t.input_json,
                expected=t.expected_json,
                metadata=t.metadata_json or {},
            )
            for t in rows
        ]

    def load_dataset(self, name: str, version: str | None = None) -> SuiteData:
        """A stored dataset as a :class:`~agenteval.evals.suite.Suite`, ready to run."""
        from agenteval.evals.suite import Suite as SuiteData

        record = self.get_dataset(name, version)
        _, tasks = self.dataset_tasks(record.suite_id)
        return SuiteData(
            name=record.name,
            version=record.version,
            description=record.description,
            tasks=tasks,
        )

    def delete_dataset(self, suite_id: UUID) -> None:
        """Delete one dataset version. Refused while experiments refer to it."""
        with self._sessions.begin() as session:
            suite = session.get(Suite, suite_id)
            if suite is None:
                raise DatasetNotFoundError(f"no dataset version {suite_id}")
            used = session.scalar(
                select(func.count()).select_from(Experiment).where(Experiment.suite_id == suite_id)
            )
            if used:
                raise DatasetInUseError(
                    f"dataset {suite.name!r} version {suite.version!r} is used by {used} "
                    "experiment(s); it can't be deleted while they exist"
                )
            session.execute(delete(Task).where(Task.suite_id == suite_id))
            session.delete(suite)

    def experiments_on(self, suite_ids: Sequence[UUID]) -> list[ExperimentRecord]:
        """Experiments that ran on any of these dataset versions, newest first."""
        if not suite_ids:
            return []
        with self._sessions() as session:
            rows = session.execute(
                select(Experiment, Suite)
                .join(Suite, Experiment.suite_id == Suite.id)
                .where(Experiment.suite_id.in_(list(suite_ids)))
                .order_by(Experiment.created_at.desc())
            ).all()
            return [_experiment_record(e, s) for e, s in rows]

    def counts(self) -> StoreCounts:
        with self._sessions() as session:

            def count(model: Any) -> int:
                return int(session.scalar(select(func.count()).select_from(model)) or 0)

            datasets = session.scalar(select(func.count(func.distinct(Suite.name)))) or 0
            cost = session.scalar(select(func.sum(Run.cost_usd))) or 0.0
            return StoreCounts(
                experiments=count(Experiment),
                runs=count(Run),
                datasets=int(datasets),
                tasks=count(Task),
                cost_usd=float(cost),
            )


def _score_row(run_id: UUID, score: ScoreRecord) -> Score:
    details: dict[str, Any] = dict(score.details)
    if score.errored:
        details[ERRORED_KEY] = True
    return Score(
        id=uuid7(),
        run_id=run_id,
        evaluator=score.evaluator[:100],
        evaluator_version=score.evaluator_version[:32],
        score=score.score,
        passed=score.passed,
        reason=score.reason,
        judge_model=score.judge_model,
        details_json=details or None,
        created_at=datetime.now(UTC),
    )


def _score_record(row: Score) -> ScoreRecord:
    details = dict(row.details_json or {})
    errored = bool(details.pop(ERRORED_KEY, False))
    return ScoreRecord(
        evaluator=row.evaluator,
        evaluator_version=row.evaluator_version,
        score=row.score,
        passed=row.passed,
        reason=row.reason,
        judge_model=row.judge_model,
        details=details,
        errored=errored,
    )


def _experiment_record(row: Experiment, suite: Suite | None) -> ExperimentRecord:
    created = row.created_at
    return ExperimentRecord(
        experiment_id=row.id,
        name=row.name,
        created_at=created.replace(tzinfo=UTC) if created.tzinfo is None else created,
        suite_name=suite.name if suite else None,
        suite_version=suite.version if suite else None,
        suite_hash=suite.suite_hash if suite else None,
        git_sha=row.git_sha,
        config=row.config_json or {},
    )


def _utc(value: datetime) -> datetime:
    return value.replace(tzinfo=UTC) if value.tzinfo is None else value


def _task_text(task: Task) -> str:
    return json.dumps(
        [task.external_id, task.input_json, task.expected_json, task.metadata_json],
        ensure_ascii=False,
        default=str,
    ).lower()


def open_eval_repository(settings: Settings | None = None) -> EvalRepository:
    return EvalRepository(open_repository(settings))
