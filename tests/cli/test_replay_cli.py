from __future__ import annotations

import json
import textwrap

from typer.testing import CliRunner

from agenteval.cli.app import app

runner = CliRunner()

EVAL = """
import agenteval
from agenteval import SpanKind, ToolPolicy
from agenteval.evals import exact_match

SUFFIX = {suffix!r}

@agenteval.tool(policy=ToolPolicy.READ_ONLY)
def search(q: str) -> str:
    return q[::-1]

@agenteval.trace(kind=SpanKind.LLM)
def llm(text: str) -> str:
    return text.upper() + SUFFIX

def agent(question: str) -> str:
    return llm(search(question))

words = agenteval.Eval(
    name="words",
    data=[
        {{"id": c, "input": {{"question": c * 3}}, "expected": (c * 3).upper()}}
        for c in "abcdefgh"
    ],
    agent=agent,
    evaluators=[exact_match()],
)
"""


def _write(tmp_path, suffix=""):
    path = tmp_path / f"eval_words{'_changed' if suffix else ''}.py"
    path.write_text(textwrap.dedent(EVAL.format(suffix=suffix)), encoding="utf-8")
    return path


def _invoke(*args):
    return runner.invoke(app, [str(a) for a in args], env={"COLUMNS": "200"})


def _run_ids(experiment="latest"):
    payload = json.loads(_invoke("report", experiment, "--json").output)
    return [r["run_id"] for r in payload["results"]]


def test_replay_finds_the_agent_and_reports(env_settings, tmp_path):
    assert _invoke("run", _write(tmp_path)).exit_code == 0
    run_id = _run_ids()[0]

    steps = _invoke("replay", run_id, "--list")
    assert steps.exit_code == 0, steps.output
    assert "search" in steps.output
    assert "llm" in steps.output

    result = _invoke("replay", run_id, "--mode", "frozen-all")
    assert result.exit_code == 0, result.output
    assert "2 served from recording, 0 live" in result.output
    assert "no divergence" in result.output

    fork = _invoke("replay", run_id, "--mode", "fork", "--fork-at", "1")
    assert "1 served from recording, 1 live" in fork.output

    assert _invoke("replay", run_id, "--mode", "nope").exit_code == 2
    assert _invoke("replay", run_id, "--mode", "fork").exit_code == 2


def test_replay_with_explicit_agent_and_diff(env_settings, tmp_path):
    assert _invoke("run", _write(tmp_path)).exit_code == 0
    run_id = _run_ids()[0]
    changed = _write(tmp_path, suffix="!")
    result = _invoke("replay", run_id, "--agent", f"{changed}:agent")
    assert result.exit_code == 0, result.output
    assert "1 served from recording, 1 live" in result.output
    assert "different outputs at step(s) 1" in result.output

    diff = _invoke("diff", run_id, "latest")
    assert diff.exit_code == 0, diff.output
    assert "output differs" in diff.output
    assert _invoke("replay", run_id, "--agent", "nocolon").exit_code == 2


def test_run_replay_previous_with_baseline(env_settings, tmp_path):
    assert _invoke("run", _write(tmp_path)).exit_code == 0
    result = _invoke(
        "run", _write(tmp_path, suffix="!"), "--replay", "previous", "--baseline", "previous"
    )
    assert result.exit_code == 1, result.output
    assert "GATE FAILED" in result.output
    report = json.loads(_invoke("report", "latest", "--json").output)
    assert report["experiment"]["config"]["replay"]["mode"] == "frozen-tools"


def test_replay_requires_agent_for_plain_runs(env_settings):
    import agenteval

    with agenteval.run(name="plain"), agenteval.span("x"):
        pass
    result = _invoke("replay", "latest")
    assert result.exit_code == 2
    assert "--agent" in result.output
