from __future__ import annotations

import json
import textwrap

import pytest
from typer.testing import CliRunner

from agenteval.cli.app import app

runner = CliRunner()

EVAL_FILE = """
import agenteval
from agenteval.evals import contains

PRICES = {f"item{i}": i + 2 for i in range(8)}

@agenteval.tool(policy="read_only")
def lookup(item: str) -> int:
    return PRICES[item]

def agent(item):
    return f"The {item} costs {lookup(item)} dollars."

prices = agenteval.Eval(
    name="prices",
    data=[{"id": k, "input": k, "expected": f"{v} dollars"} for k, v in PRICES.items()],
    agent=agent,
    evaluators=[contains()],
)
"""


def _invoke(*args):
    return runner.invoke(app, list(args), env={"COLUMNS": "160"})


@pytest.fixture
def eval_file(env_settings, tmp_path):
    path = tmp_path / "eval_prices.py"
    path.write_text(textwrap.dedent(EVAL_FILE), encoding="utf-8")
    return path


def test_mutate_reports_detection_and_gaps(eval_file):
    result = _invoke("mutate", str(eval_file), "--null-runs", "1")
    assert result.exit_code == 0, result.output
    assert "Mutation testing: prices" in result.output
    assert "detection rate" in result.output
    assert "87.5%" in result.output
    assert "Gaps in the suite (1)" in result.output
    assert "hallucinate" in result.output
    assert "tool_error:lookup" in result.output


def test_min_detection_and_json(eval_file, tmp_path):
    md = tmp_path / "mutation.md"
    result = _invoke(
        "mutate",
        str(eval_file),
        "--json",
        "--null-runs",
        "0",
        "--min-detection",
        "0.9",
        "--markdown",
        str(md),
    )
    assert result.exit_code == 1
    data = json.loads(result.stdout)
    [report] = data
    assert report["detection_rate"] == pytest.approx(7 / 8)
    statuses = {m["name"]: m["status"] for m in report["mutants"]}
    assert statuses["hallucinate"] == "survived"
    assert "detection rate 87.5% < 90.0%" in result.output
    assert "Gaps in the suite" in md.read_text(encoding="utf-8")


def test_reuse_baseline_and_pick_mutants(eval_file):
    assert _invoke("run", str(eval_file)).exit_code == 0
    result = _invoke("mutate", str(eval_file), "-b", "latest", "-m", "tool_*", "--null-runs", "0")
    assert result.exit_code == 0, result.output
    assert "tool_empty:lookup" in result.output
    assert "empty_output" not in result.output
    experiments = _invoke("experiments")
    assert experiments.output.count("prices@") == 1  # mutant runs are not stored


def test_list_and_bad_pattern(eval_file):
    listed = _invoke("mutate", str(eval_file), "--list")
    assert listed.exit_code == 0
    assert "wrong_numbers" in listed.output
    bad = _invoke("mutate", str(eval_file), "-m", "nope", "--null-runs", "0")
    assert bad.exit_code == 2
    assert "no mutant matches nope" in bad.output
