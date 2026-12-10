from __future__ import annotations

import asyncio
import threading

import pytest

import agenteval
from agenteval.evals import Eval, Suite, contains, evaluate, exact_match, no_error, tool_called
from agenteval.store.evals import SuiteVersionConflictError, open_eval_repository
from agenteval.store.repositories import open_repository
from agenteval.tracing import RunStatus, SpanKind, ToolPolicy

DATA = [
    {"id": "a", "input": {"question": "abc"}, "expected": "ABC"},
    {"id": "b", "input": {"question": "hello"}, "expected": "HELLO!"},
    {"id": "c", "input": {"question": "boom"}, "expected": "x"},
]


@agenteval.tool(policy=ToolPolicy.READ_ONLY)
def shout(text: str) -> str:
    return text.upper()


def agent(question: str) -> str:
    if question == "boom":
        raise RuntimeError("kaboom")
    return shout(question)


def test_evaluate_without_store_scores_every_run():
    result = evaluate(
        "unit",
        data=DATA,
        agent=agent,
        evaluators=[exact_match(), no_error(), tool_called("shout")],
        store=False,
    )
    assert [r.task_id for r in result.results] == ["a", "b", "c"]
    a, b, c = result.results
    assert a.passed
    assert a.output == "ABC"
    assert not b.passed
    assert b.score_for("exact_match").reason == "expected HELLO!, got HELLO"
    assert c.status is RunStatus.ERROR
    assert c.error == "RuntimeError: kaboom"
    # Output evaluators skip errored runs; run-level ones still score them.
    assert [s.evaluator for s in c.scores] == ["no_error"]
    summary = result.summary
    assert (summary.n_runs, summary.passed, summary.n_agent_errors) == (3, 1, 1)
    by_name = {e.name: e for e in summary.evaluators}
    assert (by_name["exact_match"].passed, by_name["exact_match"].failed) == (1, 1)
    assert by_name["no_error"].n == 3


def test_evaluate_stores_suite_experiment_runs_and_scores(env_settings):
    result = evaluate("stored", data=DATA, agent=agent, evaluators=[exact_match(), no_error()])
    repo = open_eval_repository()
    exp_id = repo.resolve_experiment("latest")
    assert exp_id == result.experiment.experiment_id
    assert repo.resolve_experiment("stored") == exp_id
    back = repo.get_experiment(exp_id)
    assert back.experiment.suite_name == "stored"
    assert back.experiment.config["expected_runs"] == 3
    assert [r.task_id for r in back.results] == ["a", "b", "c"]
    assert [r.output for r in back.results] == ["ABC", "HELLO", None]
    assert back.summary == result.summary

    tree = open_repository().get_tree(result.results[0].run_id)
    root = tree.roots[0]
    assert (root.span.name, root.span.kind) == ("agent", SpanKind.CHAIN)
    assert root.span.input == {"question": "abc"}
    assert root.children[0].span.name == "shout"
    assert tree.run.metadata == {"task": "a", "repeat": 0, "eval": "stored"}
    assert tree.run.experiment_id == exp_id

    # Re-running the same suite reuses it rather than failing on the unique constraint.
    evaluate("stored", data=DATA, agent=agent, evaluators=[exact_match()])
    assert len(repo.list_experiments()) == 2


def test_suite_version_conflict(env_settings):
    evaluate("v", data=Suite.from_records(DATA[:1], name="s", version="1"), agent=agent)
    with pytest.raises(SuiteVersionConflictError):
        evaluate("v", data=Suite.from_records(DATA[1:2], name="s", version="1"), agent=agent)


def test_repeats_concurrency_and_seeds():
    seeds = []
    threads = set()
    lock = threading.Lock()

    def slow(question: str) -> str:
        with lock:
            seeds.append(agenteval.current_span().run.seed)
            threads.add(threading.current_thread().name)
        return question

    result = evaluate(
        "rep",
        data=[{"id": str(i), "input": {"question": str(i)}} for i in range(4)],
        agent=slow,
        repeats=3,
        concurrency=4,
        store=False,
    )
    assert len(result.results) == 12
    assert [(r.task_id, r.repeat) for r in result.results[:4]] == [
        ("0", 0),
        ("0", 1),
        ("0", 2),
        ("1", 0),
    ]
    assert sorted(seeds) == [0] * 4 + [1] * 4 + [2] * 4
    assert result.summary.n_tasks == 4


def test_async_agent_and_input_calling_conventions():
    async def async_agent(question: str) -> str:
        await asyncio.sleep(0)
        return question[::-1]

    def positional(payload):
        return sorted(payload)

    def two_args(a: int, b: int = 10) -> int:
        return a + b

    r1 = evaluate("async", data=[{"input": {"question": "ab"}}], agent=async_agent, store=False)
    assert r1.results[0].output == "ba"
    # Dict keys that are not the agent's parameters: passed whole.
    r2 = evaluate("pos", data=[{"input": {"z": 1, "y": 2}}], agent=positional, store=False)
    assert r2.results[0].output == ["y", "z"]
    r3 = evaluate("kw", data=[{"input": {"a": 1}}], agent=two_args, store=False)
    assert r3.results[0].output == 11
    r4 = evaluate("plain", data=["hi"], agent=str.upper, store=False)
    assert r4.results[0].output == "HI"


def test_evaluate_inside_running_event_loop():
    async def main():
        return evaluate("loop", data=["x"], agent=lambda s: s * 2, store=False)

    assert asyncio.run(main()).results[0].output == "xx"


def test_on_result_limit_and_validation():
    seen = []
    result = evaluate("cb", data=DATA, agent=agent, limit=2, on_result=seen.append, store=False)
    assert len(result.results) == 2
    assert sorted(r.task_id for r in seen) == ["a", "b"]
    with pytest.raises(ValueError, match="unique"):
        evaluate("dup", data=DATA, agent=agent, evaluators=[contains(), contains()], store=False)
    with pytest.raises(ValueError, match="no tasks"):
        evaluate("none", data=[], agent=agent, store=False)
    with pytest.raises(ValueError, match="repeats"):
        evaluate("r", data=DATA, agent=agent, repeats=0, store=False)


def test_eval_object_run_with_overrides():
    ev = Eval(name="obj", data=DATA, agent=agent, evaluators=[exact_match()], repeats=2)
    result = ev.run(store=False, limit=1)
    assert len(result.results) == 2
    assert result.experiment.config["repeats"] == 2


def test_agent_spans_record_llm_usage_on_results():
    def llm_agent(question: str) -> str:
        with agenteval.span("model", SpanKind.LLM) as s:
            s.record_llm(model="m", input_tokens=10, output_tokens=5, cost_usd=0.001)
        return question

    result = evaluate("usage", data=DATA[:2], agent=llm_agent, store=False)
    assert result.results[0].input_tokens == 10
    assert result.summary.total_cost_usd == pytest.approx(0.002)
    assert result.summary.total_output_tokens == 10
