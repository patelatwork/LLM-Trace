from __future__ import annotations

import json

import pytest

from agenteval.evals import Suite, SuiteFormatError, Task


def test_records_use_conventional_keys_and_keep_the_rest_as_metadata():
    suite = Suite.from_records(
        [{"id": 7, "question": "q?", "answer": "a", "difficulty": "hard"}], name="s"
    )
    (task,) = suite.tasks
    assert task == Task(id="7", input="q?", expected="a", metadata={"difficulty": "hard"})


def test_record_without_input_key_is_the_input():
    suite = Suite.from_records([{"a": 1, "b": 2}], name="s")
    assert suite.tasks[0].input == {"a": 1, "b": 2}
    assert suite.tasks[0].expected is None


def test_explicit_keys_override_conventions():
    suite = Suite.from_records(
        [{"key": "k1", "text": "hello", "label": "greeting"}],
        name="s",
        id_key="key",
        input_key="text",
        expected_key="label",
    )
    assert suite.tasks[0] == Task(id="k1", input="hello", expected="greeting")


def test_missing_explicit_input_key_is_an_error():
    with pytest.raises(SuiteFormatError, match="no 'text' key"):
        Suite.from_records([{"question": "q"}], name="s", input_key="text")


def test_derived_ids_are_stable_and_content_based():
    a = Suite.from_records([{"input": "x", "expected": 1}, {"input": "y"}], name="s")
    b = Suite.from_records([{"input": "y"}, {"input": "x", "expected": 1}], name="s")
    assert {t.id for t in a.tasks} == {t.id for t in b.tasks}
    assert a.suite_hash == b.suite_hash  # order-independent
    assert a.suite_id == b.suite_id


def test_hash_changes_with_content():
    a = Suite.from_records([{"input": "x", "expected": 1}], name="s")
    b = Suite.from_records([{"id": a.tasks[0].id, "input": "x", "expected": 2}], name="s")
    assert a.suite_hash != b.suite_hash
    assert a.resolved_version == a.suite_hash.removeprefix("sha256:")[:12]


def test_duplicate_ids_are_rejected():
    with pytest.raises(SuiteFormatError, match="duplicate task id"):
        Suite.from_records([{"id": 1, "input": "a"}, {"id": 1, "input": "b"}], name="s")


def test_load_jsonl_json_and_csv(tmp_path):
    rows = [{"id": "a", "input": "1", "expected": "x"}, {"id": "b", "input": "2"}]
    jsonl = tmp_path / "set.jsonl"
    jsonl.write_text("\n".join(json.dumps(r) for r in rows) + "\n\n", encoding="utf-8")
    as_json = tmp_path / "set.json"
    as_json.write_text(json.dumps({"name": "named", "version": "v2", "tasks": rows}))
    as_csv = tmp_path / "set.csv"
    as_csv.write_text("id,input,expected\na,1,x\nb,2,\n", encoding="utf-8")

    from_jsonl = Suite.from_file(jsonl)
    assert from_jsonl.name == "set"
    assert [t.id for t in from_jsonl.tasks] == ["a", "b"]

    from_json = Suite.from_file(as_json)
    assert (from_json.name, from_json.version) == ("named", "v2")

    from_csv = Suite.from_file(as_csv)
    assert from_csv.tasks[0] == Task(id="a", input="1", expected="x")


def test_bad_files(tmp_path):
    with pytest.raises(SuiteFormatError, match="not found"):
        Suite.from_file(tmp_path / "missing.jsonl")
    bad = tmp_path / "bad.jsonl"
    bad.write_text('{"input": 1}\n{oops\n')
    with pytest.raises(SuiteFormatError, match=r"bad\.jsonl:2"):
        Suite.from_file(bad)
    txt = tmp_path / "data.txt"
    txt.write_text("x")
    with pytest.raises(SuiteFormatError, match="unsupported"):
        Suite.from_file(txt)


def test_subset():
    suite = Suite.from_records([{"id": i, "input": i} for i in range(5)], name="s", version="v")
    assert [t.id for t in suite.subset(limit=2).tasks] == ["0", "1"]
    assert [t.id for t in suite.subset(ids=["3", "1"]).tasks] == ["1", "3"]
    assert suite.subset(limit=2).version is None  # a subset is not the named version
    assert suite.subset() is suite


def test_parse_records_formats_and_json_object_name(tmp_path):
    from agenteval.evals.suite import format_of, parse_records

    assert parse_records('{"input": 1}\n\n{"input": 2}\n', "jsonl") == [{"input": 1}, {"input": 2}]
    assert parse_records("\ufeffa,b\n1,2\n", "csv") == [{"a": "1", "b": "2"}]
    assert format_of("Data.JSONL") == "jsonl"
    with pytest.raises(SuiteFormatError, match="unsupported"):
        format_of("data.txt")
    path = tmp_path / "file.json"
    path.write_text(json.dumps({"name": "named", "tasks": [{"input": "x"}]}))
    assert Suite.from_file(path).name == "named"
    assert Suite.from_file(path, name="override").name == "override"
