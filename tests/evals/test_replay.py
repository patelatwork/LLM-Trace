from __future__ import annotations

import pytest

import agenteval
from agenteval.evals import evaluate, exact_match
from agenteval.evals.replay import replay_plan, replay_run
from agenteval.store.repositories import open_repository
from agenteval.tracing import SpanKind, ToolPolicy

state = {"suffix": "", "tool_calls": 0}


@agenteval.tool(policy=ToolPolicy.READ_ONLY)
def search(q: str) -> str:
    state["tool_calls"] += 1
    return q[::-1]


@agenteval.trace(kind=SpanKind.LLM)
def llm(text: str) -> str:
    return text.upper() + state["suffix"]


def agent(question: str) -> str:
    return llm(search(question))


DATA = [{"id": c, "input": {"question": c * 3}, "expected": (c * 3).upper()} for c in "abcdefgh"]


@pytest.fixture(autouse=True)
def _reset():
    state.update(suffix="", tool_calls=0)


def test_experiment_replay_isolates_the_llm_change(env_settings):
    base = evaluate("rp", data=DATA, agent=agent, evaluators=[exact_match()], repeats=2)
    assert base.pass_rate == 1.0
    state.update(suffix="!", tool_calls=0)
    plan = replay_plan(base, mode="frozen-tools")
    assert len(plan.recordings) == 16
    replayed = evaluate(
        "rp", data=DATA, agent=agent, evaluators=[exact_match()], repeats=2, replay=plan
    )
    assert state["tool_calls"] == 0  # every tool call served from the recording
    assert replayed.pass_rate == 0.0
    assert replayed.experiment.config["replay"]["mode"] == "frozen-tools"
    run = open_repository().get_run(replayed.results[0].run_id)
    assert run.replay_of == base.results[0].run_id
    assert run.replay_mode == "frozen-tools"
    assert run.metadata["replay"]["served"] == 1
    assert run.metadata["replay"]["output_changes"] == [1]

    frozen = evaluate(
        "rp",
        data=DATA,
        agent=agent,
        evaluators=[exact_match()],
        replay=replay_plan(base, mode="frozen-all"),
    )
    assert frozen.pass_rate == 1.0  # the LLM output is replayed too


def test_tasks_without_recording_run_live(env_settings):
    base = evaluate("rp", data=DATA[:2], agent=agent)
    result = evaluate("rp", data=DATA[:3], agent=agent, replay=replay_plan(base))
    runs = [open_repository().get_run(r.run_id) for r in result.results]
    assert [r.replay_of is not None for r in runs] == [True, True, False]


def test_replay_run_for_eval_and_plain_runs(env_settings):
    base = evaluate("rp", data=DATA[:1], agent=agent)
    tree = open_repository().get_tree(base.results[0].run_id)
    state["tool_calls"] = 0
    result = replay_run(tree, agent, mode="frozen-tools")
    assert result.output == "AAA"
    assert state["tool_calls"] == 0
    assert result.divergence.identical
    assert open_repository().get_run(result.run.run_id).replay_of == tree.run.run_id

    with agenteval.run(name="plain") as handle:
        agenteval.trace(agent)(question="xyz")
    plain = open_repository().get_tree(handle.run_id)
    state["tool_calls"] = 0
    again = replay_run(plain, agenteval.trace(agent), mode="frozen-all", store=False)
    assert again.output == "ZYX"
    assert state["tool_calls"] == 0


def test_replay_plan_validation(env_settings):
    base = evaluate("rp", data=DATA[:1], agent=agent)
    with pytest.raises(ValueError, match="fork_at"):
        replay_plan(base, mode="fork")
