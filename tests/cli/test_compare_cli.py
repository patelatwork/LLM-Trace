from __future__ import annotations

import json
import textwrap

import pytest
from typer.testing import CliRunner

from agenteval.cli.app import app

runner = CliRunner()

EVAL_TEMPLATE = """
import agenteval
from agenteval.evals import exact_match

BROKEN = {broken}

def agent(i):
    return -1 if BROKEN and i % 3 == 0 else i

nums = agenteval.Eval(
    name="nums",
    data=[{{"id": f"t{{i}}", "input": i, "expected": i}} for i in range(30)],
    agent=agent,
    evaluators=[exact_match()],
)
"""


@pytest.fixture
def make_eval(tmp_path):
    def make(broken: bool):
        # A fresh file name each time: discovery caches modules by path.
        path = tmp_path / f"eval_nums_{'broken' if broken else 'ok'}.py"
        path.write_text(textwrap.dedent(EVAL_TEMPLATE.format(broken=broken)), encoding="utf-8")
        return path

    return make


def _invoke(*args, env=None):
    return runner.invoke(app, [str(a) for a in args], env={"COLUMNS": "200", **(env or {})})


def test_run_with_baseline_file_gates_and_writes_markdown(env_settings, make_eval, tmp_path):
    baseline = tmp_path / "baseline.json"
    first = _invoke("run", make_eval(False), "-o", baseline)
    assert first.exit_code == 0, first.output
    assert json.loads(baseline.read_text())[0]["experiment"]["name"] == "nums"

    summary = tmp_path / "summary.md"
    md = tmp_path / "pr.md"
    result = _invoke(
        "run",
        make_eval(True),
        "--baseline",
        baseline,
        "--markdown",
        md,
        env={"GITHUB_STEP_SUMMARY": str(summary)},
    )
    assert result.exit_code == 1, result.output
    assert "GATE FAILED" in result.output
    assert "pass rate dropped 33.3 points" in result.output
    text = md.read_text(encoding="utf-8")
    assert "agenteval gate failed" in text
    assert "| `t0` | 100% | 0% |" in text
    assert "agenteval gate failed" in summary.read_text(encoding="utf-8")


def test_run_baseline_previous(env_settings, make_eval):
    first = _invoke("run", make_eval(False), "--baseline", "previous")
    assert first.exit_code == 0, first.output
    assert "no previous run" in first.output
    same = _invoke("run", make_eval(False), "--baseline", "previous")
    assert same.exit_code == 0, same.output
    assert "GATE PASSED" in same.output
    worse = _invoke("run", make_eval(True), "-b", "previous")
    assert worse.exit_code == 1
    assert "GATE FAILED" in worse.output


def test_tolerances_let_the_gate_pass(env_settings, make_eval, tmp_path):
    baseline = tmp_path / "b.json"
    _invoke("run", make_eval(False), "-o", baseline)
    result = _invoke("run", make_eval(True), "-b", baseline, "--max-drop", "0.5")
    assert result.exit_code == 0, result.output


def test_missing_baseline_only_warns(env_settings, make_eval, tmp_path):
    other = tmp_path / "other.json"
    other.write_text(json.dumps([]))
    result = _invoke("run", make_eval(False), "-b", other)
    assert result.exit_code == 0, result.output
    assert "no baseline" in result.output


def test_compare_and_gate_commands(env_settings, make_eval, tmp_path):
    base_file = tmp_path / "base.json"
    _invoke("run", make_eval(False), "-o", base_file)
    _invoke("run", make_eval(True))

    comp = _invoke("compare", base_file)  # candidate defaults to latest
    assert comp.exit_code == 0, comp.output
    assert "REGRESSED" in comp.output
    assert "Regressed tasks (10)" in comp.output

    md = tmp_path / "g.md"
    failed = _invoke("gate", base_file, "latest", "--markdown", md)
    assert failed.exit_code == 1
    assert "agenteval gate failed" in md.read_text(encoding="utf-8")
    assert _invoke("gate", "latest", "latest").exit_code == 0
    assert _invoke("gate", base_file, "--max-drop", "0.5").exit_code == 0

    missing = _invoke("compare", tmp_path / "nope.json")
    assert missing.exit_code == 2
    assert "not found" in missing.output
