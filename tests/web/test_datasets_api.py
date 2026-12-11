from __future__ import annotations

import json

import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient

import agenteval
from agenteval.evals import exact_match
from agenteval.web.server import create_app

ROWS = [
    {"id": "b", "question": "2+2", "answer": "4", "level": "easy"},
    {"id": "a", "question": "3*3", "answer": "9", "level": "easy"},
    {"id": "c", "question": "10/4", "answer": "2.5", "level": "hard"},
]
JSONL = "".join(json.dumps(r) + "\n" for r in ROWS)


@pytest.fixture
def client(env_settings):
    with TestClient(create_app(env_settings)) as c:
        yield c


def _upload(client, **extra):
    body = {"content": JSONL, "filename": "math.jsonl", **extra}
    return client.post("/api/datasets", json=body)


def test_preview_detects_columns_and_does_not_store(client):
    data = client.post(
        "/api/datasets/preview", json={"content": JSONL, "filename": "math.jsonl"}
    ).json()
    assert data["name"] == "math"
    assert data["format"] == "jsonl"
    assert data["columns"] == ["id", "question", "answer", "level"]
    assert data["n_tasks"] == 3
    assert data["tasks"][0] == {
        "id": "b",
        "input": "2+2",
        "expected": "4",
        "metadata": {"level": "easy"},
    }
    assert data["dataset_exists"] is False
    assert client.get("/api/datasets").json() == []


def test_import_list_detail_and_order(client):
    created = _upload(client)
    assert created.status_code == 201
    assert created.json()["created"] is True
    again = _upload(client).json()
    assert again["created"] is False  # same content: same version
    assert again["version"] == created.json()["version"]

    (listed,) = client.get("/api/datasets").json()
    assert (listed["name"], listed["n_tasks"], listed["n_versions"]) == ("math", 3, 1)

    page = client.get("/api/datasets/math/tasks?limit=2").json()
    assert page["total"] == 3
    assert [t["id"] for t in page["tasks"]] == ["b", "a"]  # file order, not id order
    found = client.get("/api/datasets/math/tasks?q=hard").json()
    assert [t["id"] for t in found["tasks"]] == ["c"]


def test_column_mapping_name_and_csv(client):
    csv_text = "key,text,label\nk1,hello,greeting\nk2,bye,farewell\n"
    data = client.post(
        "/api/datasets",
        json={
            "content": csv_text,
            "filename": "intents.csv",
            "name": "intents",
            "version": "v1",
            "input_key": "text",
            "expected_key": "label",
            "id_key": "key",
        },
    ).json()
    assert (data["name"], data["version"], data["n_tasks"]) == ("intents", "v1", 2)
    first = client.get("/api/datasets/intents/tasks").json()["tasks"][0]
    assert first == {"id": "k1", "input": "hello", "expected": "greeting"}


def test_new_content_makes_a_new_version_and_export_round_trips(client):
    first = _upload(client).json()["version"]
    changed = JSONL + json.dumps({"id": "d", "question": "1+1", "answer": "2"}) + "\n"
    second = client.post(
        "/api/datasets", json={"content": changed, "filename": "math.jsonl"}
    ).json()["version"]
    assert first != second
    detail = client.get("/api/datasets/math").json()
    assert detail["version"] == second
    assert [v["version"] for v in detail["versions"]] == [second, first]

    exported = client.get(f"/api/datasets/math/export?version={first}")
    assert exported.headers["content-disposition"].endswith('.jsonl"')
    rows = [json.loads(line) for line in exported.text.splitlines()]
    assert [r["id"] for r in rows] == ["b", "a", "c"]
    reimported = client.post(
        "/api/datasets", json={"content": exported.text, "filename": "math.jsonl"}
    ).json()
    assert reimported["version"] == first
    assert reimported["created"] is False


def test_bad_uploads_are_422(client):
    bad = client.post("/api/datasets/preview", json={"content": "{nope", "filename": "x.jsonl"})
    assert bad.status_code == 422
    assert "x.jsonl:1" in bad.json()["detail"]
    assert (
        client.post(
            "/api/datasets/preview", json={"content": "a,b", "filename": "x.txt"}
        ).status_code
        == 422
    )
    dupes = JSONL + json.dumps(ROWS[0]) + "\n"
    assert (
        client.post("/api/datasets", json={"content": dupes, "filename": "m.jsonl"}).status_code
        == 422
    )
    assert _upload(client, name="a/b").status_code == 422
    assert client.get("/api/datasets/nope").status_code == 404


def test_eval_runs_on_a_stored_dataset_and_delete_is_guarded(client, env_settings):
    version = _upload(client).json()["version"]
    answers = {"2+2": "4", "3*3": "9", "10/4": "2.5"}
    result = agenteval.Eval(
        name="math-eval",
        data="dataset:math",
        agent=lambda q: answers[q],
        evaluators=[exact_match()],
    ).run()
    assert result.summary.pass_rate == 1.0
    assert result.experiment.suite_version == version  # ran on the stored version

    detail = client.get("/api/datasets/math").json()
    assert detail["n_experiments"] == 1
    assert [e["name"] for e in detail["experiments"]] == ["math-eval"]
    assert client.get("/api/overview").json()["datasets"] == 1

    refused = client.delete(f"/api/datasets/math/versions/{version}")
    assert refused.status_code == 409

    other = client.post("/api/datasets", json={"content": JSONL, "filename": "spare.jsonl"}).json()
    gone = client.delete(f"/api/datasets/spare/versions/{other['version']}")
    assert gone.json() == {"ok": True, "remaining_versions": 0}
    assert client.get("/api/datasets/spare").status_code == 404


def test_missing_dataset_reference_is_a_clear_error(env_settings):
    with pytest.raises(agenteval.evals.SuiteFormatError, match="no dataset 'ghost'"):
        agenteval.Eval(name="x", data="dataset:ghost", agent=str, evaluators=[]).run()
