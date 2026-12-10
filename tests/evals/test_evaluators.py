from __future__ import annotations

from datetime import UTC, datetime
from uuid import UUID

import pytest

from agenteval import evals
from agenteval.evals import EvalContext, Score, Task, evaluator
from agenteval.evals.evaluators import run_evaluator, to_score
from agenteval.tracing.schema import RunRecord, RunStatus, SpanKind, SpanRecord, SpanStatus

T0 = datetime(2026, 1, 1, tzinfo=UTC)


def _ctx(output, expected=None, *, spans=(), status=RunStatus.OK, error=None, **run_fields):
    run = RunRecord(run_id=UUID(int=1), status=status, started_at=T0, error=error, **run_fields)
    return EvalContext(
        task=Task(id="t", input={"q": "?"}, expected=expected, metadata={"m": 1}),
        output=output,
        error=error,
        run=run,
        spans=list(spans),
    )


def _span(seq, name, kind, status=SpanStatus.OK):
    return SpanRecord(
        span_id=UUID(int=100 + seq),
        run_id=UUID(int=1),
        parent_id=None,
        seq=seq,
        name=name,
        kind=kind,
        status=status,
        started_at=T0,
        ended_at=T0,
        latency_ms=1.0,
        error="boom" if status is SpanStatus.ERROR else None,
    )


def test_function_evaluator_injects_only_requested_fields():
    seen = {}

    @evaluator
    def check(output, metadata, input):
        seen.update(output=output, metadata=metadata, input=input)
        return True

    score = check.evaluate(_ctx("out"))
    assert score == Score(score=1.0, passed=True)
    assert seen == {"output": "out", "metadata": {"m": 1}, "input": {"q": "?"}}
    assert check.name == "check"
    assert check("o", {}, {}) is True  # still callable as the plain function


def test_unknown_parameter_is_rejected_at_definition():
    with pytest.raises(TypeError, match="unknown argument"):

        @evaluator
        def check(output, nonsense):
            return True


def test_return_value_coercion():
    assert to_score(False) == Score(score=0.0, passed=False)
    assert to_score(0.7, threshold=0.5) == Score(score=0.7, passed=True)
    assert to_score(0.7) == Score(score=0.7, passed=None)
    assert to_score((False, "nope")) == Score(score=0.0, passed=False, reason="nope")
    assert to_score(Score(score=0.2), threshold=0.5).passed is False
    with pytest.raises(TypeError):
        to_score("yes")


def test_configured_evaluator():
    @evaluator("similarity", version="2", threshold=0.9)
    def sim(output, expected):
        return 0.8

    assert (sim.name, sim.version) == ("similarity", "2")
    assert sim.evaluate(_ctx("a", "b")).passed is False


def test_evaluator_exceptions_become_errored_scores():
    @evaluator
    def broken(output):
        return output.lower()

    score = run_evaluator(broken, _ctx(None))
    assert score.errored
    assert score.passed is None
    assert "AttributeError" in score.reason


@pytest.mark.parametrize(
    ("output", "expected", "passed"),
    [
        ("  Paris ", "paris", True),
        ("Lyon", "Paris", False),
        (["A", "b"], ["a", "B"], True),
        ({"x": "Y"}, {"x": "y"}, True),
    ],
)
def test_exact_match(output, expected, passed):
    assert evals.exact_match().evaluate(_ctx(output, expected)).passed is passed


def test_exact_match_strict_and_keyed():
    assert evals.exact_match(normalize=False).evaluate(_ctx("Paris", "paris")).passed is False
    keyed = evals.exact_match(key="answer")
    assert keyed.name == "exact_match[answer]"
    assert keyed.evaluate(_ctx({"answer": 4, "why": "x"}, {"answer": 4})).passed is True
    fail = evals.exact_match().evaluate(_ctx("Lyon", "Paris"))
    assert fail.reason == "expected Paris, got Lyon"


def test_exact_match_without_expected_errors():
    assert run_evaluator(evals.exact_match(), _ctx("x")).errored


def test_contains():
    assert evals.contains().evaluate(_ctx("The answer is PARIS.", "paris")).passed
    many = evals.contains(["a", "b", "z"]).evaluate(_ctx("a b c"))
    assert (many.passed, many.score) == (False, pytest.approx(2 / 3))
    assert "'z'" in many.reason
    assert evals.contains(["z", "a"], all_required=False).evaluate(_ctx("a")).passed
    assert not evals.contains("A", case_sensitive=True).evaluate(_ctx("a")).passed


def test_regex_and_valid_json():
    assert evals.regex(r"\d{3}").evaluate(_ctx("code 123")).passed
    assert not evals.regex(r"^\d+$").evaluate(_ctx("12a")).passed
    vj = evals.valid_json(required_keys=["a"])
    assert vj.evaluate(_ctx('{"a": 1}')).passed
    assert vj.evaluate(_ctx({"a": 1})).passed
    assert vj.evaluate(_ctx('{"b": 1}')).reason == "missing keys ['a']"
    assert "invalid JSON" in vj.evaluate(_ctx("{nope")).reason


def test_numeric_close():
    nc = evals.numeric_close(abs_tol=0.01)
    assert nc.evaluate(_ctx("3.141", 3.14)).passed
    assert not nc.evaluate(_ctx(3.2, 3.14)).passed
    assert not nc.evaluate(_ctx("pi", 3.14)).passed


def test_run_level_evaluators():
    ctx = _ctx("x", latency_ms=1500.0, cost_usd=0.02, input_tokens=900, output_tokens=200)
    assert evals.max_latency(ms=2000).evaluate(ctx).passed
    assert not evals.max_latency(ms=1000).evaluate(ctx).passed
    assert not evals.max_cost(usd=0.01).evaluate(ctx).passed
    assert evals.max_tokens(1100).evaluate(ctx).passed
    assert not evals.max_tokens(1000).evaluate(ctx).passed
    for ev in (evals.no_error(), evals.max_latency(1), evals.max_cost(1), evals.max_tokens(1)):
        assert ev.scores_errors


def test_no_error():
    assert evals.no_error().evaluate(_ctx("x")).passed
    errored = _ctx(None, status=RunStatus.ERROR, error="ValueError: bad")
    assert evals.no_error().evaluate(errored).reason == "ValueError: bad"
    span_failed = _ctx("x", spans=[_span(0, "db", SpanKind.TOOL, SpanStatus.ERROR)])
    assert "db: boom" in evals.no_error().evaluate(span_failed).reason


def test_trajectory_evaluators():
    spans = [
        _span(0, "search", SpanKind.TOOL),
        _span(1, "search", SpanKind.TOOL),
        _span(2, "llm", SpanKind.LLM),
    ]
    ctx = _ctx("x", spans=spans)
    assert evals.tool_called("search").evaluate(ctx).passed
    assert not evals.tool_called("search", max_times=1).evaluate(ctx).passed
    assert not evals.tool_called("delete").evaluate(ctx).passed
    assert evals.tool_not_called("delete").evaluate(ctx).passed
    assert not evals.tool_not_called("search").evaluate(ctx).passed
    assert evals.max_llm_calls(1).evaluate(ctx).passed
    assert not evals.max_llm_calls(0).evaluate(ctx).passed


def test_contains_with_non_string_expected():
    assert evals.contains().evaluate(_ctx("total: 42 items", 42)).passed
    assert not evals.contains().evaluate(_ctx("total: 41", 42)).passed
