from __future__ import annotations

import asyncio
import random

import pytest

import agenteval
from agenteval.evals import MutantStatus, contains, exact_match, mutant, mutation_test
from agenteval.evals.mutate import OUTPUT_MUTANTS, select_mutants, tool_mutants
from agenteval.tracing.mutation import (
    CallFault,
    FaultAction,
    Injection,
    MutationError,
    empty_like,
    injecting,
)
from agenteval.tracing.schema import SpanKind

PRICES = {f"item{i}": i + 2 for i in range(10)}


@agenteval.tool(policy="read_only")
def lookup(item: str) -> int:
    return PRICES[item]


def price_agent(item):
    try:
        price = lookup(item)
    except Exception:
        return "I could not find that price."
    return f"The {item} costs {price} dollars."


def _eval(evaluators, agent=price_agent, **kwargs):
    return agenteval.Eval(
        name="prices",
        data=[{"id": k, "input": k, "expected": f"{v} dollars"} for k, v in PRICES.items()],
        agent=agent,
        evaluators=evaluators,
        **kwargs,
    )


def _by_name(report):
    return {r.mutant.name: r for r in report.results}


def test_output_transforms():
    by = {m.name: m.output for m in OUTPUT_MUTANTS}
    assert by["empty_output"]("abc") == ""
    assert by["empty_output"]({"a": 1}) == {}
    assert by["truncate"]("one two three four") == "one two"
    assert by["truncate"]({"items": [1, 2, 3, 4], "text": "a b"}) == {"items": [1, 2], "text": "a"}
    assert by["wrong_numbers"]("costs 3 dollars or 2.50") == "costs 4 dollars or 2.85"
    assert by["wrong_numbers"]({"n": 3, "ok": True}) == {"n": 4, "ok": True}
    hallucinated = by["hallucinate"]({"short": "x", "answer": "Paris is the capital."})
    assert hallucinated["short"] == "x"
    assert hallucinated["answer"].startswith("Paris is the capital. Note:")
    assert by["refuse"]("Paris").startswith("I'm sorry")
    with pytest.raises(MutationError):
        by["crash"]("anything")


def test_empty_like():
    assert empty_like("x") == ""
    assert empty_like([1]) == []
    assert empty_like((1,)) == ()
    assert empty_like({"a": 1}) == {}
    assert empty_like(5) is None


def test_fault_injection_sync_and_async():
    @agenteval.tool(policy="read_only")
    async def fetch(key: str) -> list[str]:
        return [key]

    error = Injection("e", fault=CallFault(SpanKind.TOOL, "lookup", FaultAction.ERROR))
    with injecting(error), pytest.raises(MutationError, match="lookup failed"):
        lookup("item0")
    assert error.hits == 1
    empty = Injection("x", fault=CallFault(SpanKind.TOOL, "fetch", FaultAction.EMPTY))
    with injecting(empty):
        assert asyncio.run(fetch("k")) == []
        assert lookup("item0") == 2  # other tools are untouched
    assert empty.hits == 1
    assert asyncio.run(fetch("k")) == ["k"]  # only while injecting


def test_tool_policy_accepts_strings_and_rejects_typos():
    with pytest.raises(ValueError, match="read_only"):
        agenteval.tool(policy="readonly")


def test_contains_suite_misses_hallucination(env_settings):
    report = mutation_test(_eval([contains()]), null_runs=1)
    results = _by_name(report)
    assert set(results) == {m.name for m in OUTPUT_MUTANTS} | {
        "tool_error:lookup",
        "tool_empty:lookup",
    }
    assert results["hallucinate"].status is MutantStatus.SURVIVED
    for name in (
        "empty_output",
        "wrong_numbers",
        "crash",
        "tool_error:lookup",
        "tool_empty:lookup",
    ):
        assert results[name].status is MutantStatus.KILLED, name
        assert len(results[name].caught) == 10
    assert report.replayed
    assert report.detection_rate == pytest.approx(7 / 8)
    assert report.false_positive_rate == 0.0
    assert [r.mutant.name for r in report.survivors] == ["hallucinate"]


def test_exact_match_suite_catches_everything(env_settings):
    report = mutation_test(_eval([exact_match()], agent=lambda item: f"{PRICES[item]} dollars"))
    assert report.detection_rate == 1.0
    assert not report.survivors
    # This agent uses no tools: no tool mutants are offered.
    assert not any(r.mutant.category == "tool" for r in report.results)


def test_unchanged_output_is_not_exercised(env_settings):
    report = mutation_test(
        _eval([exact_match()], agent=lambda item: "no digits here"),
        mutants=["wrong_numbers"],
        null_runs=0,
    )
    [result] = report.results
    assert result.status is MutantStatus.NOT_EXERCISED
    assert report.detection_rate is None
    assert any("no task passed" in w for w in report.warnings)


def test_noisy_agent_shows_false_positives(env_settings):
    rng = random.Random(1)

    def flaky(item):
        return f"{PRICES[item]} dollars" if rng.random() > 0.3 else "unsure"

    report = mutation_test(_eval([exact_match()], agent=flaky), mutants=["refuse"], null_runs=3)
    assert report.false_positive_rate > 0
    assert report.flaky_tasks


def test_custom_mutant_and_selection(env_settings):
    @mutant("shout", hint="case is not checked")
    def shout(output):
        """the answer is upper-cased"""
        return output.upper()

    report = mutation_test(
        _eval([exact_match(normalize=True)], mutants=[shout]),
        mutants=["shout", "tool_*"],
        null_runs=0,
    )
    results = _by_name(report)
    assert set(results) == {"shout", "tool_error:lookup", "tool_empty:lookup"}
    assert results["shout"].status is MutantStatus.SURVIVED
    assert results["shout"].mutant.description == "the answer is upper-cased"


def test_live_mode_and_reused_baseline(env_settings):
    ev = _eval([contains()])
    base = ev.run()
    report = mutation_test(ev, baseline=base, replay=False, mutants=["tool_error:*"], null_runs=0)
    assert not report.replayed
    assert report.baseline is base
    assert _by_name(report)["tool_error:lookup"].status is MutantStatus.KILLED


def test_select_mutants_reports_unknown_patterns():
    with pytest.raises(ValueError, match="no mutant matches nope"):
        select_mutants([*OUTPUT_MUTANTS, *tool_mutants(["a"])], ["nope"])


def test_small_suite_warns_it_cannot_gate(env_settings):
    ev = agenteval.Eval(
        name="tiny",
        data=[{"input": "a", "expected": "a"}],
        agent=lambda s: s,
        evaluators=[exact_match()],
    )
    report = mutation_test(ev, mutants=["empty_output"], null_runs=0)
    assert report.results[0].status is MutantStatus.CAUGHT
    assert any("needs at least 6" in w for w in report.warnings)
