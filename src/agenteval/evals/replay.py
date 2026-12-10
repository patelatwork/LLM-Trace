"""Replay recorded runs and experiments (see :mod:`agenteval.tracing.replay`)."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any
from uuid import UUID

from agenteval.tracing.context import run, span
from agenteval.tracing.replay import (
    Divergence,
    ReplayMode,
    ReplaySession,
    diverge,
    replaying,
)
from agenteval.tracing.schema import RunRecord, RunTree, SpanKind, SpanRecord
from agenteval.tracing.sinks import MemorySink

if TYPE_CHECKING:
    from agenteval.evals.results import ExperimentResult
    from agenteval.store.evals import EvalRepository
    from agenteval.store.repositories import RunRepository


@dataclass(frozen=True)
class Recording:
    run_id: UUID
    spans: list[SpanRecord]
    mode: ReplayMode
    fork_at: int | None

    def session(self) -> ReplaySession:
        return ReplaySession(self.spans, self.mode, fork_at=self.fork_at)


@dataclass
class ReplayPlan:
    """Recorded runs of one experiment, keyed by ``(task_id, repeat)``."""

    experiment_id: UUID | None
    mode: ReplayMode
    fork_at: int | None
    recordings: dict[tuple[str, int], Recording] = field(default_factory=dict)

    def for_task(self, task_id: str, repeat: int) -> Recording | None:
        """The recording of this repeat, else of the task's first repeat."""
        return self.recordings.get((task_id, repeat)) or self.recordings.get((task_id, 0))

    def describe(self) -> dict[str, Any]:
        return {
            "of": str(self.experiment_id) if self.experiment_id else None,
            "mode": self.mode.value,
            "fork_at": self.fork_at,
            "recorded_runs": len(self.recordings),
        }


def replay_plan(
    experiment: ExperimentResult,
    *,
    mode: ReplayMode | str = ReplayMode.FROZEN_TOOLS,
    fork_at: int | None = None,
    runs: RunRepository | None = None,
) -> ReplayPlan:
    """Load every run of ``experiment`` (with payloads) so it can be replayed."""
    mode = ReplayMode(mode)
    if mode is ReplayMode.FORK and (fork_at is None or fork_at < 0):
        raise ValueError("fork mode needs fork_at >= 0")
    if runs is None:
        from agenteval.store.repositories import open_repository

        runs = open_repository()
    plan = ReplayPlan(experiment.experiment.experiment_id, mode, fork_at)
    for result in experiment.results:
        key = (result.task_id, result.repeat)
        if key not in plan.recordings:
            plan.recordings[key] = Recording(
                run_id=result.run_id,
                spans=runs.get_spans(result.run_id),
                mode=mode,
                fork_at=fork_at,
            )
    return plan


def replay_summary(
    session: ReplaySession, recorded: Sequence[SpanRecord], replayed: Sequence[SpanRecord]
) -> dict[str, Any]:
    """What a replay did, for the run's metadata."""
    div = diverge(recorded, replayed)
    summary: dict[str, Any] = {
        "mode": session.mode.value,
        **session.stats.as_dict(),
        "recorded_steps": div.steps_a,
        "replayed_steps": div.steps_b,
        "diverged_at": div.first.step if div.first else None,
        "output_changes": div.output_changes,
    }
    if session.fork_at is not None:
        summary["fork_at"] = session.fork_at
    if div.first is not None:
        summary["divergence"] = div.first.description
    return summary


@dataclass
class ReplayResult:
    original: RunTree
    run: RunRecord
    spans: list[SpanRecord]
    output: Any
    divergence: Divergence
    stats: dict[str, Any]


def replay_run(
    original: RunTree,
    agent: Callable[..., Any],
    *,
    mode: ReplayMode | str = ReplayMode.FROZEN_TOOLS,
    fork_at: int | None = None,
    store: bool = True,
    repo: EvalRepository | None = None,
) -> ReplayResult:
    """Re-run ``agent`` on ``original``'s input, serving recorded calls per ``mode``.

    The input is the recorded root span's input: the task input for runs made by
    ``evaluate``, or the bound arguments of the outermost traced function otherwise
    (pass that function as ``agent``).
    """
    from agenteval.evals.runner import _caller, _qualname

    if not original.roots:
        raise ValueError(f"run {original.run.run_id} has no spans to replay")
    recorded = _flatten(original)
    session = ReplaySession(recorded, mode, fork_at=fork_at)
    root = original.roots[0].span
    from_eval = "task" in original.run.metadata and root.kind is SpanKind.CHAIN
    sink = MemorySink()
    block = run(
        name=f"replay:{original.run.name or original.run.run_id}",
        sink=sink,
        experiment_id=None,
        task_id=original.run.task_id,
        seed=original.run.seed,
        replay_of=original.run.run_id,
        replay_mode=session.mode.value,
        metadata=dict(original.run.metadata),
    )
    call = _caller(agent)
    output: Any = None
    try:
        with block, replaying(session):
            if from_eval:  # mirror the runner: one root span holding input and output
                with span(_qualname(agent).rsplit(".", 1)[-1], SpanKind.CHAIN) as top:
                    top.set_input(root.input)
                    output = call(root.input)
                    top.set_output(output)
            else:
                output = call(root.input)
    except Exception:  # recorded on the run, like any failed run
        pass
    assert block.record is not None
    record = block.record
    spans = sink.spans_for(record.run_id)
    stats = replay_summary(session, recorded, spans)
    record.metadata["replay"] = stats
    if store:
        if repo is None:
            from agenteval.store.repositories import open_repository

            open_repository().save(record, spans)
        else:
            repo.runs.save(record, spans)
    return ReplayResult(
        original=original,
        run=record,
        spans=spans,
        output=output,
        divergence=diverge(recorded, spans),
        stats=stats,
    )


def _flatten(tree: RunTree) -> list[SpanRecord]:
    out: list[SpanRecord] = []
    stack = list(reversed(tree.roots))
    while stack:
        node = stack.pop()
        out.append(node.span)
        stack.extend(reversed(node.children))
    return out
