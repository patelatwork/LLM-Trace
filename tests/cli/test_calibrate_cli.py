from __future__ import annotations

import csv
import json
import textwrap

import pytest
from typer.testing import CliRunner

from agenteval.cli.app import app

runner = CliRunner()

# The fake judge passes anything containing "ok"; the human below disagrees on "ok-wrong".
EVAL_FILE = """
import agenteval
from agenteval.evals import llm_judge

def fake_judge(system, prompt, schema):
    response = prompt.split("<response>")[1]
    return {"reasoning": "contains ok" if "ok" in response else "no ok",
            "verdict": "pass" if "ok" in response else "fail"}

answers = {"a": "ok", "b": "ok-wrong", "c": "bad", "d": "ok", "e": "bad"}

judged = agenteval.Eval(
    name="judged",
    data=[{"id": k, "input": k} for k in answers],
    agent=lambda key: answers[key],
    evaluators=[llm_judge("Says ok, correctly.", name="quality", backend=fake_judge)],
)
"""
HUMAN = {"a": "pass", "b": "fail", "c": "fail", "d": "pass", "e": "fail"}


def _invoke(*args, **kwargs):
    return runner.invoke(app, list(args), env={"COLUMNS": "160"}, **kwargs)


@pytest.fixture
def experiment(env_settings, tmp_path):
    path = tmp_path / "eval_judged.py"
    path.write_text(textwrap.dedent(EVAL_FILE), encoding="utf-8")
    result = _invoke("run", str(path))
    assert result.exit_code == 0, result.output
    return tmp_path


def _label_via_csv(tmp_path, *, labeler="ann"):
    out = tmp_path / "labels.csv"
    result = _invoke("labels", "export", "latest", "-o", str(out))
    assert result.exit_code == 0, result.output
    with out.open(encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    assert {r["task_id"] for r in rows} == set(HUMAN)
    for row in rows:
        row["label"] = HUMAN[row["task_id"]]
        if row["task_id"] == "b":
            row["note"] = "says ok but is wrong"
    with out.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    result = _invoke("labels", "import", str(out), "--rubric", "quality", "--labeler", labeler)
    assert result.exit_code == 0, result.output
    assert "imported 5 label(s)" in result.output


def test_calibrate_without_labels_explains_next_step(experiment):
    result = _invoke("calibrate")
    assert result.exit_code == 1
    assert "no human labels" in result.output


def test_export_import_calibrate(experiment):
    _label_via_csv(experiment)
    result = _invoke("calibrate", "--json")
    assert result.exit_code == 0, result.output
    data = json.loads(result.output)
    assert data["rubric"] == "quality"
    assert data["n"] == 5
    assert data["agreement"] == pytest.approx(0.8)
    # judge: p p f p f, human: p f f p f -> kappa = (0.8 - 0.48) / 0.52
    assert data["kappa"] == pytest.approx(0.32 / 0.52)
    [miss] = data["disagreements"]
    assert miss["task_id"] == "b"
    assert miss["human"] == "fail"
    assert miss["judge"] == "pass"
    assert miss["note"] == "says ok but is wrong"
    assert any("imprecise" in w for w in data["warnings"])

    table = _invoke("calibrate")
    assert table.exit_code == 0, table.output
    assert "kappa" in table.output
    assert "Disagreements (1)" in table.output

    gated = _invoke("calibrate", "--min-kappa", "0.8")
    assert gated.exit_code == 1


def test_relabel_replaces_and_second_labeler_gives_human_agreement(experiment):
    _label_via_csv(experiment, labeler="ann")
    _label_via_csv(experiment, labeler="ann")  # same labeler again: replaced, not duplicated
    _label_via_csv(experiment, labeler="bob")
    data = json.loads(_invoke("calibrate", "--json").output)
    assert data["n"] == 10
    assert data["labelers"] == ["ann", "bob"]
    assert data["human_kappa"] == 1.0


def test_interactive_labeling(experiment):
    # Order is shuffled; answer pass for all five, with a note on the first.
    answers = "p first note\n" + "p\n" * 4
    result = _invoke("labels", "add", "--labeler", "cat", input=answers)
    assert result.exit_code == 0, result.output
    assert "saved 5 label(s)" in result.output
    assert "Says ok, correctly." in result.output  # rubric shown
    again = _invoke("labels", "add", "--labeler", "cat", input="q\n")
    assert "0 run(s) to go" in again.output
    data = json.loads(_invoke("calibrate", "--json").output)
    assert data["n"] == 5
    assert data["agreement"] == pytest.approx(0.6)


def test_unknown_rubric_is_rejected(experiment):
    result = _invoke("calibrate", "--rubric", "nope")
    assert result.exit_code == 2
    assert "no evaluator 'nope'" in result.output


def test_import_reports_bad_rows(experiment, tmp_path):
    bad = tmp_path / "bad.csv"
    bad.write_text("run_id,label\nnot-a-uuid,pass\n", encoding="utf-8")
    result = _invoke("labels", "import", str(bad), "--rubric", "quality")
    assert result.exit_code == 1
    assert "line 2" in result.output
