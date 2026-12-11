from __future__ import annotations

import json

from typer.testing import CliRunner

from agenteval.cli.app import app

runner = CliRunner()


def _invoke(*args):
    return runner.invoke(app, list(args), env={"COLUMNS": "160"})


def test_import_list_export(env_settings, tmp_path):
    path = tmp_path / "qa.csv"
    path.write_text("id,question,answer\n1,hi,hello\n2,bye,goodbye\n")
    result = _invoke("datasets", "import", str(path))
    assert result.exit_code == 0, result.output
    assert "imported qa" in result.output
    assert "dataset:qa" in result.output
    assert "already stored" in _invoke("datasets", "import", str(path)).output

    listed = _invoke("datasets", "list")
    assert "qa" in listed.output

    out = tmp_path / "out.jsonl"
    assert _invoke("datasets", "export", "qa", "-o", str(out)).exit_code == 0
    rows = [json.loads(line) for line in out.read_text().splitlines()]
    assert rows[0] == {"id": "1", "input": "hi", "expected": "hello"}

    missing = _invoke("datasets", "export", "nope")
    assert missing.exit_code == 1
    assert "no dataset 'nope'" in missing.output


def test_list_when_empty(env_settings):
    assert "No datasets yet" in _invoke("datasets", "list").output
