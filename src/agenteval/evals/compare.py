"""Paired comparison of two experiments, and the gate that turns it into a CI verdict.

Tasks are paired by id. Each task contributes one value per metric: the mean over its
repeats (pass = 1, fail = 0, or the raw score for score-only evaluators). Pairing
removes task difficulty from the comparison, so it detects much smaller changes than
comparing two independent pass rates.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path
from typing import TYPE_CHECKING, Any

from agenteval.evals import stats
from agenteval.evals.results import ExperimentResult, TaskResult

if TYPE_CHECKING:
    from agenteval.store.evals import EvalRepository

OVERALL = "pass rate"
LATENCY = "latency"
COST = "cost"
# Latency/cost changes smaller than this (relative) are reported as unchanged even when
# consistent: a reliably 2% faster run is not news.
MIN_BUDGET_CHANGE = 0.10


class ComparisonError(ValueError):
    """The two experiments cannot be compared (e.g. no tasks in common)."""


class Direction(StrEnum):
    HIGHER_IS_BETTER = "higher"
    LOWER_IS_BETTER = "lower"


class Verdict(StrEnum):
    IMPROVED = "improved"
    REGRESSED = "regressed"
    UNCHANGED = "no significant change"


@dataclass(frozen=True)
class MetricComparison:
    name: str
    kind: str  # "quality" (pass rates, scores) or "budget" (latency, cost)
    direction: Direction
    stat: stats.PairedResult
    p_adjusted: float
    alpha: float

    @property
    def significant(self) -> bool:
        return self.p_adjusted < self.alpha

    @property
    def relative_change(self) -> float | None:
        if self.stat.baseline_mean == 0:
            return None
        return self.stat.diff / abs(self.stat.baseline_mean)

    @property
    def verdict(self) -> Verdict:
        if not self.significant or self.stat.diff == 0:
            return Verdict.UNCHANGED
        if self.kind == "budget":
            rel = self.relative_change
            if rel is not None and abs(rel) < MIN_BUDGET_CHANGE:
                return Verdict.UNCHANGED
        better = (self.stat.diff > 0) == (self.direction is Direction.HIGHER_IS_BETTER)
        return Verdict.IMPROVED if better else Verdict.REGRESSED


@dataclass(frozen=True)
class TaskChange:
    task_id: str
    baseline: float  # fraction of repeats that passed
    candidate: float
    baseline_run: str
    candidate_run: str
    reason: str | None = None


@dataclass
class Comparison:
    baseline: ExperimentResult
    candidate: ExperimentResult
    n_paired: int
    metrics: list[MetricComparison]
    regressions: list[TaskChange]  # passed (more often) before, fail (more often) now
    fixes: list[TaskChange]
    warnings: list[str] = field(default_factory=list)

    def metric(self, name: str) -> MetricComparison | None:
        return next((m for m in self.metrics if m.name == name), None)


@dataclass(frozen=True)
class GatePolicy:
    """When does a candidate fail the gate?

    A quality metric fails when it is *significantly* worse (Holm-adjusted p < alpha)
    and the drop is larger than ``max_drop`` (absolute, e.g. 0.02 = 2 points). Latency
    and cost are only gated when a maximum relative increase is given.
    """

    alpha: float = 0.05
    max_drop: float = 0.0
    max_latency_increase: float | None = None
    max_cost_increase: float | None = None
    evaluators: bool = True  # gate each evaluator, not only the overall pass rate


@dataclass(frozen=True)
class GateResult:
    passed: bool
    failures: list[str]
    comparison: Comparison


def compare(
    baseline: ExperimentResult,
    candidate: ExperimentResult,
    *,
    alpha: float = 0.05,
    seed: int = 0,
) -> Comparison:
    """Compare ``candidate`` against ``baseline`` on the tasks they share."""
    warnings: list[str] = []
    b_exp, c_exp = baseline.experiment, candidate.experiment
    if b_exp.suite_hash and c_exp.suite_hash and b_exp.suite_hash != c_exp.suite_hash:
        warnings.append("experiments ran on different suites; comparing shared task ids only")
    b_tasks, c_tasks = _by_task(baseline.results), _by_task(candidate.results)
    shared = sorted(set(b_tasks) & set(c_tasks))
    if not shared:
        raise ComparisonError("the experiments have no task ids in common")
    for label, tasks in (("baseline", b_tasks), ("candidate", c_tasks)):
        extra = len(tasks) - len(shared)
        if extra:
            warnings.append(f"{extra} task(s) only in the {label} were left out")
    _version_warnings(baseline, candidate, warnings)

    raw: list[tuple[str, str, Direction, list[float], list[float]]] = []
    raw.append(
        (
            OVERALL,
            "quality",
            Direction.HIGHER_IS_BETTER,
            *_paired(shared, b_tasks, c_tasks, _overall),
        )
    )
    for name in _common_evaluators(baseline, candidate):
        b_vals, c_vals = _paired(shared, b_tasks, c_tasks, _evaluator_value(name))
        if b_vals:
            raw.append((name, "quality", Direction.HIGHER_IS_BETTER, b_vals, c_vals))
    for name, getter in ((LATENCY, _latency), (COST, _cost)):
        b_vals, c_vals = _paired(shared, b_tasks, c_tasks, getter)
        if b_vals and any(b_vals + c_vals):
            raw.append((name, "budget", Direction.LOWER_IS_BETTER, b_vals, c_vals))

    tested = [
        (name, kind, direction, stats.paired_test(b, c, seed=seed))
        for name, kind, direction, b, c in raw
    ]
    # Holm across the quality metrics: many evaluators must not mean many false alarms.
    # Metrics where no task changed (p = 1 by construction) cannot be significant, so
    # they are left out of the family instead of diluting the others.
    quality = [i for i, t in enumerate(tested) if t[1] == "quality" and t[3].diff_count]
    adjusted = dict(zip(quality, stats.holm([tested[i][3].p_value for i in quality]), strict=True))
    metrics = [
        MetricComparison(
            name=name,
            kind=kind,
            direction=direction,
            stat=stat,
            p_adjusted=adjusted.get(i, stat.p_value),
            alpha=alpha,
        )
        for i, (name, kind, direction, stat) in enumerate(tested)
    ]
    regressions, fixes = _task_changes(shared, b_tasks, c_tasks)
    overall = tested[0][3]
    needed = stats.min_changes_for(alpha)
    if 0 < overall.diff_count < needed:
        warnings.append(
            f"only {overall.diff_count} task(s) changed outcome; at least {needed} must "
            f"change for any difference to be significant at alpha={alpha:g}. Add tasks or "
            "repeats for a conclusive comparison"
        )
    return Comparison(
        baseline=baseline,
        candidate=candidate,
        n_paired=len(shared),
        metrics=metrics,
        regressions=regressions,
        fixes=fixes,
        warnings=warnings,
    )


def gate(comparison: Comparison, policy: GatePolicy | None = None) -> GateResult:
    policy = policy or GatePolicy()
    failures: list[str] = []
    for m in comparison.metrics:
        if m.verdict is not Verdict.REGRESSED or m.p_adjusted >= policy.alpha:
            continue
        if m.kind == "quality":
            if m.name != OVERALL and not policy.evaluators:
                continue
            drop = -m.stat.diff
            if drop > policy.max_drop:
                failures.append(
                    f"{m.name} dropped {drop * 100:.1f} points "
                    f"({m.stat.baseline_mean:.1%} -> {m.stat.candidate_mean:.1%}, "
                    f"p={m.p_adjusted:.3g})"
                )
        else:
            limit = policy.max_latency_increase if m.name == LATENCY else policy.max_cost_increase
            rel = m.relative_change
            if limit is not None and rel is not None and rel > limit:
                failures.append(
                    f"{m.name} rose {rel:.0%} (limit {limit:.0%}, p={m.p_adjusted:.3g})"
                )
    return GateResult(passed=not failures, failures=failures, comparison=comparison)


# -- loading experiments from the database or JSON files --------------------------------


def load_experiment(
    ref: str,
    *,
    repo: EvalRepository | None = None,
    name: str | None = None,
) -> ExperimentResult:
    """Load an experiment from a JSON file (``agenteval run -o`` / ``report --json``) or
    the database (id, id prefix, name, or ``latest``).

    A JSON file holding several experiments is searched for one called ``name``.
    """
    path = Path(ref)
    if path.suffix.lower() == ".json":
        if not path.is_file():
            raise ComparisonError(f"baseline file not found: {path}")
        return _from_json(path, name)
    if repo is None:
        from agenteval.store.evals import open_eval_repository

        repo = open_eval_repository()
    return repo.get_experiment(repo.resolve_experiment(ref))


def _from_json(path: Path, name: str | None) -> ExperimentResult:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ComparisonError(f"{path}: invalid JSON: {exc}") from None
    entries = data if isinstance(data, list) else [data]
    if name is not None:
        entries = [e for e in entries if e.get("experiment", {}).get("name") == name]
        if not entries:
            raise ComparisonError(f"{path} has no experiment named {name!r}")
    if len(entries) != 1:
        names = [e.get("experiment", {}).get("name") for e in entries]
        raise ComparisonError(f"{path} holds several experiments {names}; pick one by name")
    try:
        return ExperimentResult.model_validate(entries[0])
    except ValueError as exc:
        raise ComparisonError(f"{path} is not an agenteval experiment: {exc}") from None


def to_json_payload(result: ExperimentResult) -> dict[str, Any]:
    """The JSON form ``load_experiment`` reads back."""
    return {
        "experiment": result.experiment.model_dump(mode="json"),
        "summary": result.summary.model_dump(mode="json"),
        "results": [r.model_dump(mode="json") for r in result.results],
    }


# -- internals ----------------------------------------------------------------------------


def _by_task(results: list[TaskResult]) -> dict[str, list[TaskResult]]:
    grouped: dict[str, list[TaskResult]] = {}
    for r in results:
        grouped.setdefault(r.task_id, []).append(r)
    return grouped


Getter = Callable[[TaskResult], float | None]


def _paired(
    shared: list[str],
    b_tasks: dict[str, list[TaskResult]],
    c_tasks: dict[str, list[TaskResult]],
    getter: Getter,
) -> tuple[list[float], list[float]]:
    b_out, c_out = [], []
    for task_id in shared:
        b, c = _task_mean(b_tasks[task_id], getter), _task_mean(c_tasks[task_id], getter)
        if b is not None and c is not None:
            b_out.append(b)
            c_out.append(c)
    return b_out, c_out


def _task_mean(results: list[TaskResult], getter: Getter) -> float | None:
    values = [v for v in (getter(r) for r in results) if v is not None]
    return sum(values) / len(values) if values else None


def _overall(result: TaskResult) -> float:
    return 1.0 if result.passed else 0.0


def _latency(result: TaskResult) -> float | None:
    return result.latency_ms


def _cost(result: TaskResult) -> float | None:
    return result.cost_usd


def _evaluator_value(name: str) -> Getter:
    def get(result: TaskResult) -> float | None:
        score = result.score_for(name)
        if score is None or score.errored:
            return None
        if score.passed is not None:
            return 1.0 if score.passed else 0.0
        return score.score

    return get


def _evaluator_names(result: ExperimentResult) -> dict[str, set[str]]:
    names: dict[str, set[str]] = {}
    for r in result.results:
        for s in r.scores:
            names.setdefault(s.evaluator, set()).add(s.evaluator_version)
    return names


def _common_evaluators(baseline: ExperimentResult, candidate: ExperimentResult) -> list[str]:
    b, c = _evaluator_names(baseline), _evaluator_names(candidate)
    return sorted(set(b) & set(c))


def _version_warnings(
    baseline: ExperimentResult, candidate: ExperimentResult, warnings: list[str]
) -> None:
    b, c = _evaluator_names(baseline), _evaluator_names(candidate)
    for name in sorted(set(b) & set(c)):
        if b[name] != c[name]:
            warnings.append(
                f"evaluator {name!r} changed version ({', '.join(sorted(b[name]))} -> "
                f"{', '.join(sorted(c[name]))}); its scores may not be comparable"
            )
    for name in sorted(set(b) ^ set(c)):
        side = "baseline" if name in b else "candidate"
        warnings.append(f"evaluator {name!r} only ran in the {side}; not compared")


def _task_changes(
    shared: list[str],
    b_tasks: dict[str, list[TaskResult]],
    c_tasks: dict[str, list[TaskResult]],
) -> tuple[list[TaskChange], list[TaskChange]]:
    regressions: list[TaskChange] = []
    fixes: list[TaskChange] = []
    for task_id in shared:
        b_rate = _task_mean(b_tasks[task_id], _overall) or 0.0
        c_rate = _task_mean(c_tasks[task_id], _overall) or 0.0
        if b_rate == c_rate:
            continue
        b_runs, c_runs = b_tasks[task_id], c_tasks[task_id]
        change = TaskChange(
            task_id=task_id,
            baseline=b_rate,
            candidate=c_rate,
            baseline_run=str(b_runs[0].run_id),
            candidate_run=str(_first_failing(c_runs).run_id),
            reason=_failure_reason(_first_failing(c_runs)) if c_rate < b_rate else None,
        )
        (regressions if c_rate < b_rate else fixes).append(change)
    regressions.sort(key=lambda t: t.candidate - t.baseline)
    fixes.sort(key=lambda t: t.baseline - t.candidate)
    return regressions, fixes


def _first_failing(results: list[TaskResult]) -> TaskResult:
    return next((r for r in results if not r.passed), results[0])


def _failure_reason(result: TaskResult) -> str | None:
    if result.error:
        return f"agent error: {result.error}"
    parts = [
        f"{s.evaluator}: {s.reason}" if s.reason else s.evaluator
        for s in result.scores
        if s.errored or s.passed is False
    ]
    return "; ".join(parts) or None
