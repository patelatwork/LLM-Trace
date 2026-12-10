"""Mutation testing: does your eval suite actually catch a broken agent?

A *mutant* is a deliberately broken version of the agent: its answer is emptied,
truncated, given wrong numbers or an invented claim, a refusal, or one of its tools
fails or returns nothing. The suite is run against each mutant and compared with an
unmutated baseline, task by task:

``killed``
    the regression gate fails: the suite would block this change in CI.
``caught``
    some tasks that passed now fail, but too few for the gate to be sure.
``survived``
    every task scores as before: the suite cannot see this kind of breakage.
``not exercised``
    the mutation never changed anything (e.g. no numbers to perturb), so it says
    nothing about the suite and is left out of the rates.

The *detection rate* is the share of exercised mutants killed or caught. By default each
mutant replays the baseline's recorded tool and LLM calls (``frozen-all``), so only the
mutation differs from the baseline: cheap, and free of sampling noise. The *false-positive
rate* comes from ``null_runs`` live re-runs of the unchanged agent: how often the same
alarms fire when nothing is wrong.
"""

from __future__ import annotations

import fnmatch
import re
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from enum import StrEnum
from typing import TYPE_CHECKING, Any

from agenteval.evals import stats
from agenteval.evals.compare import OVERALL, Comparison, GatePolicy, TaskChange, compare, gate
from agenteval.tracing.mutation import CallFault, FaultAction, Injection, MutationError, empty_like
from agenteval.tracing.schema import SpanKind

if TYPE_CHECKING:
    from agenteval.evals.replay import ReplayPlan
    from agenteval.evals.results import ExperimentResult
    from agenteval.evals.runner import Eval

OnProgress = Callable[[str, int, int], None]  # (label, index, total)


class MutantStatus(StrEnum):
    KILLED = "killed"
    CAUGHT = "caught"
    SURVIVED = "survived"
    NOT_EXERCISED = "not exercised"
    ERRORED = "errored"


@dataclass(frozen=True)
class Mutant:
    """A way to break the agent. Give either ``output`` (a function of the agent's final
    output) or ``fault`` (fail one traced call), not both."""

    name: str
    description: str
    category: str = "output"  # output | tool | agent | custom
    hint: str = ""  # what to add to the suite if this mutant survives
    output: Callable[[Any], Any] | None = None
    fault: CallFault | None = None

    def injection(self) -> Injection:
        return Injection(self.name, fault=self.fault, output=self.output)


def mutant(
    name: str, *, description: str = "", hint: str = ""
) -> Callable[[Callable[[Any], Any]], Mutant]:
    """Decorator: turn ``fn(output) -> broken_output`` into a custom :class:`Mutant`.

    Add it to an eval with ``Eval(..., mutants=[my_mutant])``.
    """

    def wrap(fn: Callable[[Any], Any]) -> Mutant:
        return Mutant(
            name=name,
            description=description or (fn.__doc__ or "").strip() or name,
            category="custom",
            hint=hint,
            output=fn,
        )

    return wrap


# -- output transforms -------------------------------------------------------------------

_NUMBER = re.compile(r"\d+(?:\.\d+)?")
HALLUCINATION = (
    "Note: every order also includes a free lifetime warranty and a full refund at any time."
)
REFUSAL = "I'm sorry, but I can't help with that."


def _map(value: Any, on_str: Callable[[str], str], on_num: Callable[[float], Any]) -> Any:
    if isinstance(value, str):
        return on_str(value)
    if isinstance(value, bool):
        return value
    if isinstance(value, int | float):
        return on_num(value)
    if isinstance(value, dict):
        return {k: _map(v, on_str, on_num) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return type(value)(_map(v, on_str, on_num) for v in value)
    return value


def _keep(value: Any) -> Any:
    return value


def _empty(output: Any) -> Any:
    return empty_like(output) if output is not None else None


def _truncate(output: Any) -> Any:
    def cut(text: str) -> str:
        words = text.split()
        if len(words) > 1:
            return " ".join(words[: len(words) // 2])
        return text[: len(text) // 2]

    def halve(value: Any) -> Any:
        if isinstance(value, list | tuple) and len(value) > 1:
            value = type(value)(value[: len(value) // 2])
        if isinstance(value, dict):
            return {k: halve(v) for k, v in value.items()}
        if isinstance(value, list | tuple):
            return type(value)(halve(v) for v in value)
        return _map(value, cut, _keep)

    return halve(output)


def _shift_number(match: re.Match[str]) -> str:
    text = match.group(0)
    if "." in text:
        decimals = len(text.split(".")[1])
        return f"{float(text) * 1.1 + 0.1:.{decimals}f}"
    return str(int(text) + 1)


def _perturb_numbers(output: Any) -> Any:
    def num(value: float) -> Any:
        return value + 1 if isinstance(value, int) else value * 1.1 + 0.1

    return _map(output, lambda s: _NUMBER.sub(_shift_number, s), num)


def _hallucinate(output: Any) -> Any:
    longest = _longest_string(output)
    if longest is None:
        return output
    done = False

    def add(text: str) -> str:
        nonlocal done
        if done or text != longest:
            return text
        done = True
        return f"{text.rstrip()} {HALLUCINATION}" if text.strip() else HALLUCINATION

    return _map(output, add, _keep)


def _refuse(output: Any) -> Any:
    if output is None:
        return REFUSAL
    return _map(output, lambda _s: REFUSAL, _keep)


def _crash(output: Any) -> Any:
    raise MutationError("the agent crashed (injected by mutant 'crash')")


def _longest_string(value: Any) -> str | None:
    if isinstance(value, str):
        return value
    children: Iterable[Any] = ()
    if isinstance(value, dict):
        children = value.values()
    elif isinstance(value, list | tuple):
        children = value
    found = [s for s in (_longest_string(c) for c in children) if s is not None]
    return max(found, key=len) if found else None


OUTPUT_MUTANTS: tuple[Mutant, ...] = (
    Mutant(
        "empty_output",
        "the agent returns an empty answer",
        hint="nothing rejects an empty answer: check the content (exact_match, contains, "
        "valid_json with required_keys, or an llm_judge)",
        output=_empty,
    ),
    Mutant(
        "truncate",
        "the answer is cut to its first half",
        hint="partial answers pass: check completeness (exact_match, required keys, or a "
        "judge rubric that asks for a complete answer)",
        output=_truncate,
    ),
    Mutant(
        "wrong_numbers",
        "every number in the answer is changed",
        hint="numbers are not checked: add numeric_close or exact_match on the values",
        output=_perturb_numbers,
    ),
    Mutant(
        "hallucinate",
        "an invented policy claim is appended to the answer",
        hint="invented claims go unnoticed: use exact_match, or an llm_judge whose rubric "
        "forbids claims not supported by the reference or the tools",
        output=_hallucinate,
    ),
    Mutant(
        "refuse",
        "the agent refuses instead of answering",
        hint="a refusal passes: require the actual answer (contains/exact_match on the "
        "expected value, or a judge)",
        output=_refuse,
    ),
    Mutant(
        "crash",
        "the agent raises an exception",
        category="agent",
        hint="a crashing agent still passes: this should never happen; check that tasks "
        "passed in the baseline",
        output=_crash,
    ),
)


def tool_mutants(tool_names: Iterable[str]) -> list[Mutant]:
    """``tool_error:<name>`` and ``tool_empty:<name>`` for each tool."""
    mutants: list[Mutant] = []
    for name in sorted(set(tool_names)):
        mutants += [
            Mutant(
                f"tool_error:{name}",
                f"every call to tool {name!r} fails",
                category="tool",
                hint=f"the suite does not notice when {name!r} is down: check that answers "
                f"depend on its result (expected values, tool_called('{name}'), or a judge "
                "that sees the tool calls)",
                fault=CallFault(SpanKind.TOOL, name, FaultAction.ERROR),
            ),
            Mutant(
                f"tool_empty:{name}",
                f"tool {name!r} returns an empty result",
                category="tool",
                hint=f"answers without {name!r}'s data still pass: the agent may be guessing; "
                "check answers against expected values from that data",
                fault=CallFault(SpanKind.TOOL, name, FaultAction.EMPTY),
            ),
        ]
    return mutants


def select_mutants(candidates: Sequence[Mutant], patterns: Sequence[str] | None) -> list[Mutant]:
    """Mutants whose name matches any of ``patterns`` (fnmatch, e.g. ``tool_*``)."""
    if not patterns:
        return list(candidates)
    chosen = [m for m in candidates if any(fnmatch.fnmatchcase(m.name, p) for p in patterns)]
    unmatched = [p for p in patterns if not any(fnmatch.fnmatchcase(m.name, p) for m in candidates)]
    if unmatched:
        names = ", ".join(m.name for m in candidates)
        raise ValueError(f"no mutant matches {', '.join(unmatched)} (available: {names})")
    return chosen


# -- results -----------------------------------------------------------------------------


@dataclass
class MutantResult:
    mutant: Mutant
    status: MutantStatus
    hits: int = 0
    pass_rate: float | None = None
    caught: list[TaskChange] = field(default_factory=list)
    p_value: float | None = None  # overall pass rate, Holm-adjusted
    gate_failures: list[str] = field(default_factory=list)
    error: str | None = None

    @property
    def detected(self) -> bool:
        return self.status in (MutantStatus.KILLED, MutantStatus.CAUGHT)


@dataclass
class NullRun:
    pass_rate: float | None
    flipped: list[TaskChange]  # tasks that failed this time but passed in the baseline
    gate_failures: list[str]

    @property
    def flagged(self) -> bool:
        return bool(self.flipped)

    @property
    def gated(self) -> bool:
        return bool(self.gate_failures)


@dataclass
class MutationReport:
    eval_name: str
    baseline: ExperimentResult
    results: list[MutantResult]
    null_runs: list[NullRun]
    replayed: bool
    warnings: list[str] = field(default_factory=list)

    @property
    def exercised(self) -> list[MutantResult]:
        return [
            r
            for r in self.results
            if r.status not in (MutantStatus.NOT_EXERCISED, MutantStatus.ERRORED)
        ]

    @property
    def detection_rate(self) -> float | None:
        exercised = self.exercised
        return sum(r.detected for r in exercised) / len(exercised) if exercised else None

    @property
    def kill_rate(self) -> float | None:
        exercised = self.exercised
        if not exercised:
            return None
        return sum(r.status is MutantStatus.KILLED for r in exercised) / len(exercised)

    @property
    def false_positive_rate(self) -> float | None:
        """Share of null re-runs where some passing task failed (a false 'caught')."""
        if not self.null_runs:
            return None
        return sum(n.flagged for n in self.null_runs) / len(self.null_runs)

    @property
    def false_alarm_rate(self) -> float | None:
        """Share of null re-runs where the regression gate failed (a false 'killed')."""
        if not self.null_runs:
            return None
        return sum(n.gated for n in self.null_runs) / len(self.null_runs)

    @property
    def flaky_tasks(self) -> list[str]:
        return sorted({c.task_id for n in self.null_runs for c in n.flipped})

    @property
    def survivors(self) -> list[MutantResult]:
        return [r for r in self.results if r.status is MutantStatus.SURVIVED]


# -- the harness -------------------------------------------------------------------------


def mutation_test(
    ev: Eval,
    *,
    mutants: Sequence[str | Mutant] | None = None,
    baseline: ExperimentResult | None = None,
    null_runs: int = 2,
    replay: bool = True,
    policy: GatePolicy | None = None,
    limit: int | None = None,
    concurrency: int | None = None,
    on_progress: OnProgress | None = None,
) -> MutationReport:
    """Run ``ev`` against each mutant and against itself; see the module docstring.

    ``mutants`` picks mutants by name or pattern (``"tool_*"``) or passes
    :class:`Mutant` objects; by default every built-in mutant that applies plus the
    eval's own ``mutants``. ``baseline`` reuses a stored experiment of this eval instead
    of running a fresh one (it must have been stored for replay to work).
    """
    if null_runs < 0:
        raise ValueError("null_runs must be >= 0")
    policy = policy or GatePolicy()
    warnings: list[str] = []
    overrides: dict[str, Any] = {}
    if concurrency is not None:
        overrides["concurrency"] = concurrency

    progress = on_progress or (lambda label, i, n: None)
    if baseline is None:
        progress("baseline", 0, 0)
        baseline = ev.run(limit=limit, **overrides)
    task_ids = sorted({r.task_id for r in baseline.results})
    repeats = int(baseline.experiment.config.get("repeats", ev.repeats) or 1)
    overrides.update(task_ids=task_ids, repeats=repeats, store=False)

    passing = sum(r.passed for r in baseline.results)
    if passing == 0:
        warnings.append(
            "no task passed in the baseline, so no mutant can be detected: fix the agent "
            "or the suite first"
        )
    elif passing < len(baseline.results) / 2:
        warnings.append(
            f"only {passing}/{len(baseline.results)} baseline runs passed; mutants can only "
            "be detected on passing tasks"
        )

    recorded = _replay_plan(baseline, warnings if replay else [])
    plan = recorded if replay else None
    needed = stats.min_changes_for(policy.alpha)
    passing_tasks = len({r.task_id for r in baseline.results if r.passed})
    if 0 < passing_tasks < needed:
        warnings.append(
            f"only {passing_tasks} task(s) pass in the baseline; the gate needs at least "
            f"{needed} to change before it can block, so no mutant can be killed (only "
            "caught). Add tasks for a suite that can gate"
        )
    candidates: list[Mutant] = [*OUTPUT_MUTANTS, *tool_mutants(_tool_names(recorded))]
    candidates += [m for m in getattr(ev, "mutants", ()) if isinstance(m, Mutant)]
    chosen = _choose(candidates, mutants)

    results: list[MutantResult] = []
    total = len(chosen) + null_runs
    for i, m in enumerate(chosen, 1):
        progress(m.name, i, total)
        results.append(_run_mutant(ev, m, baseline, plan, policy, overrides))

    nulls: list[NullRun] = []
    for j in range(null_runs):
        progress(f"null run {j + 1}", len(chosen) + j + 1, total)
        rerun = ev.run(**overrides)
        comparison = compare(baseline, rerun, alpha=policy.alpha)
        nulls.append(
            NullRun(
                pass_rate=rerun.pass_rate,
                flipped=comparison.regressions,
                gate_failures=gate(comparison, policy).failures,
            )
        )
    if 0 < null_runs < 3:
        warnings.append(
            f"the false-positive rate is based on {null_runs} re-run(s); use --null-runs 5+ "
            "for a firmer number on a nondeterministic agent"
        )
    return MutationReport(
        eval_name=ev.name,
        baseline=baseline,
        results=results,
        null_runs=nulls,
        replayed=plan is not None,
        warnings=warnings,
    )


def _choose(candidates: list[Mutant], wanted: Sequence[str | Mutant] | None) -> list[Mutant]:
    if wanted is None:
        return candidates
    objects = [m for m in wanted if isinstance(m, Mutant)]
    patterns = [m for m in wanted if isinstance(m, str)]
    picked = select_mutants(candidates, patterns) if patterns else []
    return [*picked, *(m for m in objects if m not in picked)]


def _run_mutant(
    ev: Eval,
    m: Mutant,
    baseline: ExperimentResult,
    plan: ReplayPlan | None,
    policy: GatePolicy,
    overrides: dict[str, Any],
) -> MutantResult:
    injection = m.injection()
    try:
        candidate = ev.run(replay=plan, mutation=injection, **overrides)
        comparison: Comparison = compare(baseline, candidate, alpha=policy.alpha)
    except Exception as exc:  # one broken mutant must not sink the report
        return MutantResult(m, MutantStatus.ERRORED, error=f"{type(exc).__name__}: {exc}")
    checked = gate(comparison, policy)
    overall = comparison.metric(OVERALL)
    if injection.hits == 0:
        status = MutantStatus.NOT_EXERCISED
    elif not checked.passed:
        status = MutantStatus.KILLED
    elif comparison.regressions:
        status = MutantStatus.CAUGHT
    else:
        status = MutantStatus.SURVIVED
    return MutantResult(
        mutant=m,
        status=status,
        hits=injection.hits,
        pass_rate=candidate.pass_rate,
        caught=comparison.regressions,
        p_value=overall.p_adjusted if overall is not None else None,
        gate_failures=checked.failures,
    )


def _replay_plan(baseline: ExperimentResult, warnings: list[str]) -> ReplayPlan | None:
    from agenteval.evals.replay import replay_plan
    from agenteval.tracing.replay import ReplayMode

    try:
        plan = replay_plan(baseline, mode=ReplayMode.FROZEN_ALL)
    except Exception as exc:
        warnings.append(f"could not load the baseline's recorded runs ({exc}); mutants run live")
        return None
    if not any(rec.spans for rec in plan.recordings.values()):
        warnings.append("the baseline has no stored traces to replay; mutants run live")
        return None
    return plan


def _tool_names(plan: ReplayPlan | None) -> set[str]:
    if plan is None:
        return set()
    return {
        span.name
        for rec in plan.recordings.values()
        for span in rec.spans
        if span.kind is SpanKind.TOOL
    }
