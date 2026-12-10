"""Evaluators score one agent run against its task.

Write one as a plain function and declare only the arguments you need, by name::

    @agenteval.evaluator
    def mentions_total(output: str) -> bool:
        return "total" in output.lower()

    @agenteval.evaluator(threshold=0.8)
    def overlap(output: str, expected: str) -> float: ...

Available arguments: ``output``, ``expected``, ``input``, ``task``, ``metadata``,
``error``, ``run``, ``spans`` and ``ctx`` (the whole :class:`EvalContext`). Return a
``bool`` (pass/fail), a number (a score; passes when ``>= threshold``), or a
:class:`Score` for full control. An evaluator that raises records an errored score
instead of stopping the experiment.
"""

from __future__ import annotations

import functools
import inspect
import json
import math
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Protocol, overload, runtime_checkable

from agenteval.tracing.schema import RunStatus, SpanKind, SpanStatus

if TYPE_CHECKING:
    from agenteval.evals.suite import Task
    from agenteval.tracing.schema import RunRecord, SpanRecord

CONTEXT_FIELDS = frozenset(
    {"output", "expected", "input", "task", "metadata", "error", "run", "spans", "ctx"}
)


@dataclass
class Score:
    """An evaluator's verdict. ``score`` is usually in ``[0, 1]``; either field may be None."""

    score: float | None = None
    passed: bool | None = None
    reason: str | None = None
    details: dict[str, Any] = field(default_factory=dict)
    judge_model: str | None = None
    errored: bool = False


@dataclass(frozen=True)
class EvalContext:
    """Everything known about one agent run when it is scored."""

    task: Task
    output: Any
    error: str | None
    run: RunRecord
    spans: Sequence[SpanRecord]

    @property
    def input(self) -> Any:
        return self.task.input

    @property
    def expected(self) -> Any:
        return self.task.expected

    @property
    def metadata(self) -> dict[str, Any]:
        return self.task.metadata

    def tool_calls(self, name: str | None = None) -> list[SpanRecord]:
        return [
            s for s in self.spans if s.kind is SpanKind.TOOL and (name is None or s.name == name)
        ]

    def llm_calls(self) -> list[SpanRecord]:
        return [s for s in self.spans if s.kind is SpanKind.LLM]


@runtime_checkable
class Evaluator(Protocol):
    name: str
    version: str

    def evaluate(self, ctx: EvalContext) -> Score: ...


class FunctionEvaluator:
    """Adapts a plain function into an :class:`Evaluator`."""

    def __init__(
        self,
        func: Callable[..., Any],
        *,
        name: str | None = None,
        version: str = "1",
        threshold: float | None = None,
        scores_errors: bool = False,
    ) -> None:
        self.func = func
        # Also score runs where the agent raised (output is then None).
        self.scores_errors = scores_errors
        self.name: str = name or str(getattr(func, "__name__", type(func).__name__))
        self.version = version
        self.threshold = threshold
        params = inspect.signature(func).parameters
        if any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values()):
            self._wanted: tuple[str, ...] = tuple(sorted(CONTEXT_FIELDS))
        else:
            unknown = [
                n
                for n, p in params.items()
                if n not in CONTEXT_FIELDS and p.default is inspect.Parameter.empty
            ]
            if unknown:
                raise TypeError(
                    f"evaluator {self.name!r} asks for unknown argument(s) {unknown}; "
                    f"choose from {sorted(CONTEXT_FIELDS)}"
                )
            self._wanted = tuple(n for n in params if n in CONTEXT_FIELDS)
        functools.update_wrapper(self, func)

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        return self.func(*args, **kwargs)

    def evaluate(self, ctx: EvalContext) -> Score:
        values = {
            "output": ctx.output,
            "expected": ctx.expected,
            "input": ctx.input,
            "task": ctx.task,
            "metadata": ctx.metadata,
            "error": ctx.error,
            "run": ctx.run,
            "spans": ctx.spans,
            "ctx": ctx,
        }
        result = self.func(**{n: values[n] for n in self._wanted})
        if inspect.isawaitable(result):
            raise TypeError(f"evaluator {self.name!r} is async; evaluators must be synchronous")
        return to_score(result, self.threshold)

    def __repr__(self) -> str:
        return f"<evaluator {self.name} v{self.version}>"


def to_score(result: Any, threshold: float | None = None) -> Score:
    if isinstance(result, Score):
        if result.passed is None and result.score is not None and threshold is not None:
            result.passed = result.score >= threshold
        return result
    if isinstance(result, bool):
        return Score(score=1.0 if result else 0.0, passed=result)
    if isinstance(result, (int, float)):
        value = float(result)
        return Score(score=value, passed=value >= threshold if threshold is not None else None)
    if result is None:
        return Score()
    if isinstance(result, tuple) and len(result) == 2:  # (passed_or_score, reason)
        score = to_score(result[0], threshold)
        score.reason = str(result[1])
        return score
    raise TypeError(
        f"evaluator returned {type(result).__qualname__}; return bool, a number, or Score"
    )


@overload
def evaluator(func: Callable[..., Any], /) -> FunctionEvaluator: ...


@overload
def evaluator(
    name: str | None = None, /, *, version: str = "1", threshold: float | None = None
) -> Callable[[Callable[..., Any]], FunctionEvaluator]: ...


def evaluator(
    func_or_name: Callable[..., Any] | str | None = None,
    /,
    *,
    version: str = "1",
    threshold: float | None = None,
) -> FunctionEvaluator | Callable[[Callable[..., Any]], FunctionEvaluator]:
    """Turn a function into an evaluator. Bump ``version`` when you change its logic."""

    def decorate(func: Callable[..., Any]) -> FunctionEvaluator:
        name = func_or_name if isinstance(func_or_name, str) else None
        return FunctionEvaluator(func, name=name, version=version, threshold=threshold)

    if callable(func_or_name):
        return decorate(func_or_name)
    return decorate


def as_evaluator(obj: Evaluator | Callable[..., Any]) -> Evaluator:
    if isinstance(obj, Evaluator):
        return obj
    if callable(obj):
        return FunctionEvaluator(obj)
    raise TypeError(f"not an evaluator: {obj!r}")


def run_evaluator(ev: Evaluator, ctx: EvalContext) -> Score:
    """Run ``ev``; an exception becomes an errored score rather than propagating."""
    try:
        return ev.evaluate(ctx)
    except Exception as exc:
        message = str(exc)
        reason = f"{type(exc).__qualname__}: {message}" if message else type(exc).__qualname__
        return Score(reason=f"evaluator error: {reason}", errored=True)


# -- built-in evaluators ---------------------------------------------------------------


def _pick(value: Any, key: str | None) -> Any:
    if key is None:
        return value
    if isinstance(value, dict):
        return value.get(key)
    return getattr(value, key, None)


def _text(value: Any) -> str:
    if isinstance(value, str):
        return value
    if value is None:
        return ""
    return json.dumps(value, ensure_ascii=False, sort_keys=True)


def _normalize(value: Any) -> Any:
    if isinstance(value, str):
        return " ".join(value.split()).casefold()
    if isinstance(value, list):
        return [_normalize(v) for v in value]
    if isinstance(value, tuple):
        return [_normalize(v) for v in value]
    if isinstance(value, dict):
        return {k: _normalize(v) for k, v in value.items()}
    return value


def _short(value: Any, limit: int = 80) -> str:
    text = _text(value)
    return text if len(text) <= limit else text[: limit - 3] + "..."


def exact_match(*, key: str | None = None, normalize: bool = True) -> FunctionEvaluator:
    """Output equals ``expected``. ``normalize`` ignores case and whitespace in strings.

    ``key`` compares one field when output and expected are dicts.
    """

    def check(output: Any, expected: Any) -> Score:
        got, want = _pick(output, key), _pick(expected, key)
        if want is None:
            raise ValueError("task has no expected value")
        same = _normalize(got) == _normalize(want) if normalize else got == want
        reason = None if same else f"expected {_short(want)}, got {_short(got)}"
        return Score(score=1.0 if same else 0.0, passed=same, reason=reason)

    return FunctionEvaluator(check, name="exact_match" + (f"[{key}]" if key else ""))


def contains(
    text: str | Sequence[str] | None = None,
    *,
    key: str | None = None,
    case_sensitive: bool = False,
    all_required: bool = True,
) -> FunctionEvaluator:
    """Output contains ``text`` (or the task's ``expected`` when ``text`` is omitted)."""

    def check(output: Any, expected: Any) -> Score:
        needles = text if text is not None else _pick(expected, key)
        if needles is None:
            raise ValueError("no text given and task has no expected value")
        if isinstance(needles, (list, tuple, set)):
            items = [_text(n) for n in needles]
        else:  # a string, or any scalar such as a number
            items = [_text(needles)]
        haystack = _text(_pick(output, key))
        if not case_sensitive:
            haystack = haystack.casefold()
        missing = [n for n in items if (n if case_sensitive else n.casefold()) not in haystack]
        found = len(items) - len(missing)
        passed = not missing if all_required else found > 0
        reason = None if passed else f"missing {', '.join(repr(m) for m in missing[:5])}"
        return Score(score=found / len(items) if items else 1.0, passed=passed, reason=reason)

    return FunctionEvaluator(check, name="contains")


def regex(pattern: str, *, key: str | None = None, flags: int = 0) -> FunctionEvaluator:
    """Output matches ``pattern`` (``re.search``)."""
    compiled = re.compile(pattern, flags)

    def check(output: Any) -> Score:
        matched = compiled.search(_text(_pick(output, key))) is not None
        return Score(
            score=1.0 if matched else 0.0,
            passed=matched,
            reason=None if matched else f"no match for /{pattern}/",
        )

    return FunctionEvaluator(check, name="regex")


def valid_json(*, required_keys: Sequence[str] = ()) -> FunctionEvaluator:
    """Output is (or parses as) a JSON object/array, with ``required_keys`` present."""

    def check(output: Any) -> Score:
        value = output
        if isinstance(output, str):
            try:
                value = json.loads(output)
            except json.JSONDecodeError as exc:
                return Score(score=0.0, passed=False, reason=f"invalid JSON: {exc.msg}")
        if not isinstance(value, (dict, list)):
            return Score(score=0.0, passed=False, reason="not a JSON object or array")
        missing = [k for k in required_keys if not isinstance(value, dict) or k not in value]
        if missing:
            return Score(score=0.0, passed=False, reason=f"missing keys {missing}")
        return Score(score=1.0, passed=True)

    return FunctionEvaluator(check, name="valid_json")


def numeric_close(
    *, rel_tol: float = 1e-6, abs_tol: float = 0.0, key: str | None = None
) -> FunctionEvaluator:
    """Output is a number within tolerance of ``expected``."""

    def check(output: Any, expected: Any) -> Score:
        try:
            got = float(_pick(output, key))
            want = float(_pick(expected, key))
        except (TypeError, ValueError):
            return Score(score=0.0, passed=False, reason="output or expected is not a number")
        close = math.isclose(got, want, rel_tol=rel_tol, abs_tol=abs_tol)
        return Score(
            score=1.0 if close else 0.0,
            passed=close,
            reason=None if close else f"expected {want}, got {got}",
        )

    return FunctionEvaluator(check, name="numeric_close")


def no_error() -> FunctionEvaluator:
    """The run finished without an exception and no span recorded an error."""

    def check(run: RunRecord, spans: Sequence[SpanRecord]) -> Score:
        if run.status is RunStatus.ERROR:
            return Score(score=0.0, passed=False, reason=run.error)
        failed = [s for s in spans if s.status is SpanStatus.ERROR]
        if failed:
            first = failed[0]
            return Score(
                score=0.0,
                passed=False,
                reason=f"{len(failed)} span(s) failed; first: {first.name}: {first.error}",
            )
        return Score(score=1.0, passed=True)

    return FunctionEvaluator(check, name="no_error", scores_errors=True)


def max_latency(ms: float) -> FunctionEvaluator:
    """Whole run took at most ``ms`` milliseconds."""

    def check(run: RunRecord) -> Score:
        took = run.latency_ms or 0.0
        ok = took <= ms
        return Score(
            score=1.0 if ok else 0.0,
            passed=ok,
            reason=None if ok else f"took {took:.0f}ms > {ms:g}ms",
            details={"latency_ms": took},
        )

    return FunctionEvaluator(check, name="max_latency", scores_errors=True)


def max_cost(usd: float) -> FunctionEvaluator:
    """Run cost at most ``usd`` (runs with no recorded cost pass)."""

    def check(run: RunRecord) -> Score:
        cost = run.cost_usd or 0.0
        ok = cost <= usd
        return Score(
            score=1.0 if ok else 0.0,
            passed=ok,
            reason=None if ok else f"cost ${cost:.4f} > ${usd:g}",
            details={"cost_usd": cost},
        )

    return FunctionEvaluator(check, name="max_cost", scores_errors=True)


def max_tokens(total: int) -> FunctionEvaluator:
    """Input plus output tokens across all LLM calls at most ``total``."""

    def check(run: RunRecord) -> Score:
        used = (run.input_tokens or 0) + (run.output_tokens or 0)
        ok = used <= total
        return Score(
            score=1.0 if ok else 0.0,
            passed=ok,
            reason=None if ok else f"used {used:,} tokens > {total:,}",
            details={"tokens": used},
        )

    return FunctionEvaluator(check, name="max_tokens", scores_errors=True)


def tool_called(
    name: str, *, min_times: int = 1, max_times: int | None = None
) -> FunctionEvaluator:
    """The agent called tool ``name`` between ``min_times`` and ``max_times`` times."""

    def check(ctx: EvalContext) -> Score:
        n = len(ctx.tool_calls(name))
        ok = n >= min_times and (max_times is None or n <= max_times)
        bounds = f">= {min_times}" + (f" and <= {max_times}" if max_times is not None else "")
        return Score(
            score=1.0 if ok else 0.0,
            passed=ok,
            reason=None if ok else f"{name!r} called {n} time(s), wanted {bounds}",
            details={"calls": n},
        )

    return FunctionEvaluator(check, name=f"tool_called[{name}]")


def tool_not_called(name: str) -> FunctionEvaluator:
    """The agent never called tool ``name``."""
    inner = tool_called(name, min_times=0, max_times=0)
    return FunctionEvaluator(inner.func, name=f"tool_not_called[{name}]")


def max_llm_calls(n: int) -> FunctionEvaluator:
    """At most ``n`` LLM calls (catches loops and runaway retries)."""

    def check(ctx: EvalContext) -> Score:
        calls = len(ctx.llm_calls())
        ok = calls <= n
        return Score(
            score=1.0 if ok else 0.0,
            passed=ok,
            reason=None if ok else f"{calls} LLM calls > {n}",
            details={"llm_calls": calls},
        )

    return FunctionEvaluator(check, name="max_llm_calls")
