"""Run an agent over a suite, score every run, and record it all as an experiment."""

from __future__ import annotations

import asyncio
import inspect
import subprocess
from collections.abc import Callable, Iterable, Mapping, Sequence
from concurrent.futures import Future, ThreadPoolExecutor, as_completed
from contextlib import nullcontext
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

from agenteval._ids import uuid7
from agenteval.evals.evaluators import (
    EvalContext,
    Evaluator,
    as_evaluator,
    run_evaluator,
)
from agenteval.evals.replay import ReplayPlan, replay_summary
from agenteval.evals.results import ExperimentRecord, ExperimentResult, ScoreRecord, TaskResult
from agenteval.evals.suite import Suite, Task, load_suite
from agenteval.tracing.context import run, span
from agenteval.tracing.mutation import Injection, injecting
from agenteval.tracing.replay import replaying
from agenteval.tracing.schema import SpanKind
from agenteval.tracing.sinks import MemorySink

if TYPE_CHECKING:
    from agenteval.config import Settings
    from agenteval.evals.mutate import Mutant
    from agenteval.store.evals import EvalRepository

Agent = Callable[..., Any]
OnResult = Callable[[TaskResult], None]


@dataclass
class Eval:
    """An evaluation: run ``agent`` on every task in ``data`` and score it.

    Define these at module level in a file and run them with ``agenteval run file.py``,
    or call :meth:`run` from Python.
    """

    name: str
    data: Suite | str | Path | Iterable[Any]
    agent: Agent
    evaluators: Sequence[Evaluator | Callable[..., Any]] = ()
    repeats: int = 1
    concurrency: int = 1
    # ``agenteval run`` exits non-zero when the overall pass rate is below this.
    min_pass_rate: float | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    # Set by discovery: the file this eval was loaded from (lets `agenteval replay` find
    # the agent again).
    source: str | None = field(default=None, repr=False, compare=False)
    # Extra mutants for `agenteval mutate`, on top of the built-in ones.
    mutants: Sequence[Mutant] = ()

    def run(self, **overrides: Any) -> ExperimentResult:
        """Run now. Keyword overrides go to :func:`evaluate` (e.g. ``limit=5``)."""
        options: dict[str, Any] = {
            "evaluators": self.evaluators,
            "repeats": self.repeats,
            "concurrency": self.concurrency,
            "metadata": self.metadata,
            "source": self.source,
        }
        options.update(overrides)
        return evaluate(self.name, data=self.data, agent=self.agent, **options)


def evaluate(
    name: str,
    *,
    data: Suite | str | Path | Iterable[Any],
    agent: Agent,
    evaluators: Sequence[Evaluator | Callable[..., Any]] = (),
    repeats: int = 1,
    concurrency: int = 1,
    limit: int | None = None,
    task_ids: Iterable[str] | None = None,
    metadata: Mapping[str, Any] | None = None,
    store: bool = True,
    settings: Settings | None = None,
    on_result: OnResult | None = None,
    replay: ReplayPlan | None = None,
    source: str | None = None,
    mutation: Injection | None = None,
) -> ExperimentResult:
    """Run ``agent`` on each task ``repeats`` times, score each run, and return the results.

    With ``store=True`` (default) the suite, experiment, every run's trace and every score
    are written to the configured database, each run as soon as it finishes.

    With ``replay`` (see :func:`agenteval.evals.replay.replay_plan`) each task re-runs
    against its recorded run from an earlier experiment, e.g. with tools frozen.
    """
    if repeats < 1:
        raise ValueError("repeats must be >= 1")
    if concurrency < 1:
        raise ValueError("concurrency must be >= 1")
    suite = load_suite(data, name=name, settings=settings)
    if limit is not None or task_ids is not None:
        suite = suite.subset(limit=limit, ids=task_ids)
    if not suite.tasks:
        raise ValueError(f"eval {name!r} has no tasks to run")
    scorers = [as_evaluator(e) for e in evaluators]
    names = [e.name for e in scorers]
    if len(set(names)) != len(names):
        raise ValueError(f"evaluator names must be unique, got {names}")

    git_sha, git_dirty = _git_state()
    record = ExperimentRecord(
        experiment_id=uuid7(),
        name=name,
        created_at=datetime.now(UTC),
        suite_name=suite.name,
        suite_version=suite.resolved_version,
        suite_hash=suite.suite_hash,
        git_sha=git_sha,
        config={
            "agent": _qualname(agent),
            "evaluators": [_describe(e) for e in scorers],
            "repeats": repeats,
            "concurrency": concurrency,
            "n_tasks": len(suite),
            "expected_runs": len(suite) * repeats,
            "git_dirty": git_dirty,
            "metadata": dict(metadata or {}),
            **({"source": source} if source else {}),
            **({"replay": replay.describe()} if replay is not None else {}),
            **({"mutant": mutation.name} if mutation is not None else {}),
        },
    )

    repo: EvalRepository | None = None
    if store:
        from agenteval.store.evals import open_eval_repository

        repo = open_eval_repository(settings)
        suite_id = repo.ensure_suite(suite)
        repo.create_experiment(record, suite_id)

    jobs = [(task, r) for task in suite.tasks for r in range(repeats)]
    order = {(task.id, r): i for i, (task, r) in enumerate(jobs)}
    call = _caller(agent)
    results: list[TaskResult] = []
    with ThreadPoolExecutor(max_workers=concurrency, thread_name_prefix="agenteval") as pool:
        futures: dict[Future[_Outcome], tuple[Task, int]] = {
            pool.submit(_run_one, record, suite, task, r, call, agent, scorers, replay, mutation): (
                task,
                r,
            )
            for task, r in jobs
        }
        try:
            for future in as_completed(futures):
                outcome = future.result()
                if repo is not None:  # writes stay on this thread: no SQLite lock contention
                    repo.save_result(outcome.run, outcome.spans, outcome.result.scores)
                results.append(outcome.result)
                if on_result is not None:
                    on_result(outcome.result)
        except BaseException:
            for f in futures:
                f.cancel()
            raise
    results.sort(key=lambda res: order[(res.task_id, res.repeat)])
    return ExperimentResult(experiment=record, results=results)


@dataclass
class _Outcome:
    result: TaskResult
    run: Any
    spans: list[Any]


def _run_one(
    record: ExperimentRecord,
    suite: Suite,
    task: Task,
    repeat: int,
    call: Callable[[Any], Any],
    agent: Agent,
    scorers: Sequence[Evaluator],
    replay: ReplayPlan | None = None,
    mutation: Injection | None = None,
) -> _Outcome:
    sink = MemorySink()
    output: Any = None
    recording = replay.for_task(task.id, repeat) if replay is not None else None
    session = recording.session() if recording is not None else None
    block = run(
        name=f"{record.name}/{task.id}",
        sink=sink,
        experiment_id=record.experiment_id,
        task_id=suite.task_uuid(task),
        seed=repeat,
        replay_of=recording.run_id if recording is not None else None,
        replay_mode=replay.mode.value if replay is not None and recording is not None else None,
        metadata={"task": task.id, "repeat": repeat, "eval": record.name},
    )
    try:
        with (
            block,
            replaying(session) if session is not None else nullcontext(),
            injecting(mutation),
            span(_qualname(agent).rsplit(".", 1)[-1], SpanKind.CHAIN) as root,
        ):
            root.set_input(task.input)
            output = call(task.input)
            if mutation is not None:
                output = mutation.apply_output(output)
            root.set_output(output)
    except Exception:  # recorded on the run; the experiment carries on
        pass
    assert block.record is not None
    run_record = block.record
    spans = sink.spans_for(run_record.run_id)
    if recording is not None and session is not None:
        run_record.metadata["replay"] = replay_summary(session, recording.spans, spans)
    ctx = EvalContext(
        task=task,
        output=output,
        error=run_record.error,
        run=run_record,
        spans=spans,
    )
    scores = [
        _score_record(ev, run_evaluator(ev, ctx))
        for ev in scorers
        if run_record.error is None or _wants_errors(ev)
    ]
    result = TaskResult(
        task_id=task.id,
        repeat=repeat,
        run_id=run_record.run_id,
        status=run_record.status,
        output=spans[0].output if spans else None,
        error=run_record.error,
        latency_ms=run_record.latency_ms,
        cost_usd=run_record.cost_usd,
        input_tokens=run_record.input_tokens,
        output_tokens=run_record.output_tokens,
        scores=scores,
    )
    return _Outcome(result=result, run=run_record, spans=spans)


def _describe(ev: Evaluator) -> dict[str, Any]:
    info = getattr(ev, "info", None)
    extra = info() if callable(info) else {}
    return {"name": ev.name, "version": ev.version, **extra}


def _wants_errors(ev: Evaluator) -> bool:
    """A run that raised has no output; only evaluators that opt in still score it."""
    return bool(getattr(ev, "scores_errors", False))


def _score_record(ev: Evaluator, score: Any) -> ScoreRecord:
    return ScoreRecord(
        evaluator=ev.name,
        evaluator_version=ev.version,
        score=score.score,
        passed=score.passed,
        reason=score.reason,
        judge_model=score.judge_model,
        details=score.details,
        errored=score.errored,
    )


def _caller(agent: Agent) -> Callable[[Any], Any]:
    """How to call ``agent`` with a task input.

    A dict input whose keys all name parameters of the agent is passed as keyword
    arguments (``{"question": ...}`` -> ``agent(question=...)``); anything else is passed
    as the single positional argument. Async agents are run to completion.
    """
    try:
        params = inspect.signature(agent).parameters
    except (TypeError, ValueError):
        params = {}  # type: ignore[assignment]
    named = {
        n
        for n, p in params.items()
        if p.kind in (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY)
    }
    required = {n for n, p in params.items() if n in named and p.default is inspect.Parameter.empty}

    def call(task_input: Any) -> Any:
        as_kwargs = (
            isinstance(task_input, dict)
            and bool(task_input)
            and set(task_input) <= named
            and required <= set(task_input)
        )
        result = agent(**task_input) if as_kwargs else agent(task_input)
        if inspect.isawaitable(result):
            return asyncio.run(_await(result))
        return result

    return call


async def _await(awaitable: Any) -> Any:
    return await awaitable


def _qualname(obj: Any) -> str:
    module = getattr(obj, "__module__", None)
    name = getattr(obj, "__qualname__", None) or type(obj).__qualname__
    return f"{module}.{name}" if module and module != "__main__" else str(name)


def _git_state() -> tuple[str | None, bool | None]:
    try:
        sha = subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True, timeout=5, check=True
        ).stdout.strip()
        dirty = subprocess.run(
            ["git", "status", "--porcelain", "--untracked-files=no"],
            capture_output=True,
            text=True,
            timeout=5,
            check=True,
        ).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None, None
    return (sha or None), bool(dirty)
