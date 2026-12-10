from __future__ import annotations

import json

import pytest

from agenteval.evals import evaluate, evaluator, exact_match, no_error
from agenteval.evals.compare import (
    COST,
    LATENCY,
    OVERALL,
    ComparisonError,
    GatePolicy,
    Verdict,
    compare,
    gate,
    load_experiment,
    to_json_payload,
)

N = 30
DATA = [{"id": f"t{i}", "input": i, "expected": i} for i in range(N)]


def _exp(agent, data=DATA, evaluators=None, **kwargs):
    return evaluate(
        "cmp",
        data=data,
        agent=agent,
        evaluators=evaluators if evaluators is not None else [exact_match(), no_error()],
        store=False,
        **kwargs,
    )


def good(i):
    return i


def broken_third(i):
    return -1 if i % 3 == 0 else i


def test_identical_experiments_pass_the_gate():
    base, cand = _exp(good), _exp(good)
    comp = compare(base, cand)
    assert comp.n_paired == N
    assert comp.regressions == []
    assert comp.fixes == []
    assert all(m.verdict is Verdict.UNCHANGED for m in comp.metrics if m.kind == "quality")
    assert gate(comp).passed


def test_regression_is_detected_with_task_detail():
    comp = compare(_exp(good), _exp(broken_third))
    overall = comp.metric(OVERALL)
    assert overall.stat.diff == pytest.approx(-1 / 3)
    assert overall.verdict is Verdict.REGRESSED
    assert comp.metric("no_error").verdict is Verdict.UNCHANGED
    assert len(comp.regressions) == 10
    first = comp.regressions[0]
    assert (first.baseline, first.candidate) == (1.0, 0.0)
    assert first.reason.startswith("exact_match: expected")
    result = gate(comp)
    assert not result.passed
    assert any(f.startswith("pass rate dropped 33.3 points") for f in result.failures)
    assert any(f.startswith("exact_match dropped") for f in result.failures)


def test_improvement_and_fixes():
    comp = compare(_exp(broken_third), _exp(good))
    assert comp.metric(OVERALL).verdict is Verdict.IMPROVED
    assert len(comp.fixes) == 10
    assert gate(comp).passed


def test_small_drop_is_not_significant():
    def one_wrong(i):
        return -1 if i == 0 else i

    comp = compare(_exp(good), _exp(one_wrong))
    assert comp.metric(OVERALL).verdict is Verdict.UNCHANGED
    assert len(comp.regressions) == 1  # still listed, just not significant
    assert gate(comp).passed


def test_max_drop_tolerates_small_significant_drops():
    comp = compare(_exp(good), _exp(broken_third))
    assert gate(comp, GatePolicy(max_drop=0.4)).passed
    assert not gate(comp, GatePolicy(max_drop=0.2)).passed


def test_overall_only_ignores_evaluator_regressions():
    # Evaluator "a" regresses only on tasks that "b" already fails: overall is unchanged.
    @evaluator("b")
    def b(output):
        return output % 3 != 0

    @evaluator("a")
    def a_good(output):
        return True

    @evaluator("a")
    def a_bad(output):
        return output % 3 != 0

    comp = compare(_exp(good, evaluators=[a_good, b]), _exp(good, evaluators=[a_bad, b]))
    assert comp.metric(OVERALL).verdict is Verdict.UNCHANGED
    assert comp.metric("a").verdict is Verdict.REGRESSED
    full = gate(comp)
    assert not full.passed
    assert full.failures[0].startswith("a dropped")
    assert gate(comp, GatePolicy(evaluators=False)).passed


def test_repeats_are_averaged_per_task():
    calls = {}

    def flaky(i):
        calls[i] = calls.get(i, 0) + 1
        return i if calls[i] % 2 else -1  # passes on 1st and 3rd repeat

    comp = compare(_exp(good, repeats=3), _exp(flaky, repeats=3))
    overall = comp.metric(OVERALL)
    assert overall.stat.candidate_mean == pytest.approx(2 / 3)
    assert comp.regressions[0].candidate == pytest.approx(2 / 3)


def test_partial_overlap_and_suite_warning():
    base = _exp(good)
    cand = _exp(good, data=[*DATA[:10], {"id": "new", "input": 99, "expected": 99}])
    comp = compare(base, cand)
    assert comp.n_paired == 10
    assert any("different suites" in w for w in comp.warnings)
    assert any("20 task(s) only in the baseline" in w for w in comp.warnings)
    assert any("1 task(s) only in the candidate" in w for w in comp.warnings)


def test_no_shared_tasks():
    other = [{"id": "x", "input": 1, "expected": 1}]
    with pytest.raises(ComparisonError, match="no task ids in common"):
        compare(_exp(good), _exp(good, data=other))


def test_evaluator_version_and_presence_warnings():
    @evaluator("check", version="1")
    def v1(output):
        return True

    @evaluator("check", version="2")
    def v2(output):
        return True

    comp = compare(
        _exp(good, evaluators=[v1, no_error()]), _exp(good, evaluators=[v2, exact_match()])
    )
    assert any("'check' changed version" in w for w in comp.warnings)
    assert any("'no_error' only ran in the baseline" in w for w in comp.warnings)
    assert any("'exact_match' only ran in the candidate" in w for w in comp.warnings)
    assert comp.metric("exact_match") is None


def test_budget_metrics_are_gated_only_with_limits():
    import agenteval
    from agenteval.tracing import SpanKind

    def priced(cost):
        def agent(i):
            with agenteval.span("m", SpanKind.LLM) as s:
                s.record_llm(model="m", input_tokens=1, output_tokens=1, cost_usd=cost)
            return i

        return agent

    comp = compare(_exp(priced(0.01)), _exp(priced(0.02)))
    cost = comp.metric(COST)
    assert cost.relative_change == pytest.approx(1.0)
    assert cost.verdict is Verdict.REGRESSED
    assert gate(comp).passed  # cost not gated by default
    failed = gate(comp, GatePolicy(max_cost_increase=0.5))
    assert not failed.passed
    assert failed.failures[0].startswith("cost rose 100%")
    assert gate(comp, GatePolicy(max_cost_increase=1.5)).passed
    assert comp.metric(LATENCY) is not None


def test_json_round_trip_and_selection(tmp_path):
    base = _exp(good)
    single = tmp_path / "one.json"
    single.write_text(json.dumps(to_json_payload(base)))
    loaded = load_experiment(str(single))
    assert loaded.summary == base.summary
    assert compare(loaded, base).n_paired == N

    other = evaluate("other", data=["a"], agent=str.upper, store=False)
    many = tmp_path / "many.json"
    many.write_text(json.dumps([to_json_payload(base), to_json_payload(other)]))
    assert load_experiment(str(many), name="other").experiment.name == "other"
    with pytest.raises(ComparisonError, match="several experiments"):
        load_experiment(str(many))
    with pytest.raises(ComparisonError, match="no experiment named 'zzz'"):
        load_experiment(str(many), name="zzz")
    with pytest.raises(ComparisonError, match="not found"):
        load_experiment(str(tmp_path / "missing.json"))
    bad = tmp_path / "bad.json"
    bad.write_text('{"nope": 1}')
    with pytest.raises(ComparisonError, match="not an agenteval experiment"):
        load_experiment(str(bad))


def test_load_experiment_from_database(env_settings):
    stored = evaluate("db", data=DATA[:3], agent=good, evaluators=[exact_match()])
    loaded = load_experiment("db")
    assert loaded.experiment.experiment_id == stored.experiment.experiment_id


def test_unchanged_evaluators_do_not_dilute_holm():
    from agenteval.evals import contains, max_latency, numeric_close

    many = [exact_match(), no_error(), max_latency(10_000), contains(), numeric_close()]
    comp = compare(_exp(good, evaluators=many), _exp(broken_third, evaluators=many))
    overall = comp.metric(OVERALL)
    # Only metrics where some task changed join the Holm family (overall, exact_match,
    # contains, numeric_close), not the always-passing ones.
    assert overall.p_adjusted == pytest.approx(4 * overall.stat.p_value)
    assert comp.metric("no_error").p_adjusted == 1.0


def test_underpowered_comparison_warns():
    small = DATA[:5]
    comp = compare(_exp(good, data=small), _exp(lambda i: -1, data=small))
    assert comp.metric(OVERALL).verdict is Verdict.UNCHANGED
    assert any("at least 6 must change" in w for w in comp.warnings)
    assert not any("at least" in w for w in compare(_exp(good), _exp(broken_third)).warnings)
