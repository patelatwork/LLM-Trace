from __future__ import annotations

import json
import textwrap

import pytest
from typer.testing import CliRunner

from agenteval.cli.app import app

runner = CliRunner()

EVAL_FILE = """
import agenteval
from agenteval.evals import exact_match

def agent(question):
    return {"two": "2", "three": "3"}.get(question, "?")

numbers = agenteval.Eval(
    name="numbers",
    data=[
        {"id": "t2", "input": "two", "expected": "2"},
        {"id": "t3", "input": "three", "expected": "3"},
        {"id": "t4", "input": "four", "expected": "4"},
    ],
    agent=agent,
    evaluators=[exact_match()],
    min_pass_rate=0.5,
)

other = agenteval.Eval(name="other", data=["x"], agent=lambda s: s)
"""


@pytest.fixture
def eval_file(tmp_path):
    path = tmp_path / "eval_numbers.py"
    path.write_text(textwrap.dedent(EVAL_FILE), encoding="utf-8")
    return path


def _invoke(*args):
    return runner.invoke(app, list(args), env={"COLUMNS": "160"})


def test_run_prints_summary_and_failures(env_settings, eval_file):
    result = _invoke("run", str(eval_file))
    assert result.exit_code == 0, result.output
    assert "numbers" in result.output
    assert "66.7%" in result.output
    assert "2/3 runs passed" in result.output
    assert "Failures (1)" in result.output
    assert "expected 4, got ?" in result.output
    assert "other" in result.output


def test_min_pass_rate_sets_exit_code(env_settings, eval_file):
    result = _invoke("run", str(eval_file), "--eval", "numbers", "--min-pass-rate", "0.9")
    assert result.exit_code == 1
    assert "below minimum pass rate" in result.output
    assert "numbers: below minimum pass rate (66.7% < 90.0%)" in result.output


def test_eval_filter_and_limit(env_settings, eval_file):
    result = _invoke("run", str(eval_file), "-e", "numbers", "--limit", "1", "--json")
    assert result.exit_code == 0, result.output
    (payload,) = json.loads(result.output)
    assert payload["experiment"]["name"] == "numbers"
    assert payload["summary"]["n_runs"] == 1
    assert payload["results"][0]["output"] == "2"


def test_unknown_eval_and_missing_target(env_settings, eval_file, tmp_path):
    result = _invoke("run", str(eval_file), "-e", "nope")
    assert result.exit_code == 2
    assert "no eval named nope" in result.output
    result = _invoke("run", str(tmp_path / "missing.py"))
    assert result.exit_code == 2
    assert "not found" in result.output


def test_directory_discovery_and_no_store(env_settings, eval_file):
    result = _invoke("run", str(eval_file.parent), "--no-store", "-e", "other")
    assert result.exit_code == 0, result.output
    assert _invoke("experiments").output.startswith("No experiments yet")


def test_report_and_experiments(env_settings, eval_file):
    assert _invoke("run", str(eval_file), "-e", "numbers").exit_code == 0
    listing = _invoke("experiments")
    assert listing.exit_code == 0
    assert "numbers" in listing.output
    assert "66.7%" in listing.output

    report = _invoke("report")
    assert report.exit_code == 0
    assert "Failures (1)" in report.output

    by_name = _invoke("report", "numbers", "--json")
    payload = json.loads(by_name.output)
    assert payload["summary"]["passed"] == 2
    failing = next(r for r in payload["results"] if r["task_id"] == "t4")
    assert failing["scores"][0]["reason"] == "expected 4, got ?"

    show = _invoke("show", failing["run_id"])
    assert show.exit_code == 0
    assert "numbers/t4" in show.output

    assert _invoke("report", "ffffffff").exit_code == 1


def test_init_scaffold_runs_green(env_settings, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    result = _invoke("init")
    assert result.exit_code == 0, result.output
    assert (tmp_path / "evals" / "eval_example.py").is_file()
    assert _invoke("init").exit_code == 1  # refuses to overwrite
    run = _invoke("run", "evals")
    assert run.exit_code == 0, run.output
    assert "4/5 runs passed" in run.output
    assert "expected Canberra" in run.output
