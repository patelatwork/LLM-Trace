from __future__ import annotations

import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient

import agenteval
from agenteval.evals import contains, llm_judge
from agenteval.web.server import create_app

ANSWERS = {f"t{i}": ("ok" if i % 4 else "bad") for i in range(16)}


def fake_judge(system, prompt, schema):
    good = "ok" in prompt.split("<response>")[1]
    return {"reasoning": "fine" if good else "not ok", "verdict": "pass" if good else "fail"}


@agenteval.tool(policy="read_only")
def fetch(key: str) -> str:
    return ANSWERS[key]


def _eval(agent):
    return agenteval.Eval(
        name="web",
        data=[{"id": k, "input": k, "expected": "ok"} for k in ANSWERS],
        agent=agent,
        evaluators=[contains(), llm_judge("Says ok.", name="quality", backend=fake_judge)],
    )


@pytest.fixture
def client(env_settings):
    baseline = _eval(fetch).run()
    candidate = _eval(lambda key: "bad").run()
    app = create_app(env_settings)
    with TestClient(app) as c:
        c.baseline_id = str(baseline.experiment.experiment_id)
        c.candidate_id = str(candidate.experiment.experiment_id)
        c.baseline = baseline
        yield c


def test_experiments_list_and_detail(client):
    listed = client.get("/api/experiments").json()
    assert [e["id"] for e in listed] == [client.candidate_id, client.baseline_id]
    assert listed[1]["summary"]["pass_rate"] == 0.75
    detail = client.get(f"/api/experiments/{client.candidate_id}").json()
    assert detail["previous_id"] == client.baseline_id
    assert detail["judges"] == ["quality"]
    first = detail["results"][0]
    assert first["input"] == "t0"
    assert first["passed"] is False
    assert {s["evaluator"] for s in first["scores"]} == {"contains", "quality"}
    assert client.get("/api/experiments?name=nomatch").json() == []
    assert client.get("/api/experiments/latest").json()["id"] == client.candidate_id


def test_unknown_experiment_is_404_json(client):
    response = client.get("/api/experiments/doesnotexist")
    assert response.status_code == 404
    assert "detail" in response.json()


def test_compare(client):
    data = client.get(
        f"/api/compare?baseline={client.baseline_id}&candidate={client.candidate_id}"
    ).json()
    assert data["n_paired"] == 16
    overall = data["metrics"][0]
    assert overall["name"] == "pass rate"
    assert overall["baseline"] == 0.75
    assert overall["candidate"] == 0.0
    assert overall["verdict"] == "regressed"
    assert data["gate"]["passed"] is False
    assert len(data["regressions"]) == 12


def test_run_detail_has_tree_scores_and_reference(client):
    run_id = str(client.baseline.results[1].run_id)
    data = client.get(f"/api/runs/{run_id}").json()
    assert data["run"]["run_id"] == run_id
    root = data["roots"][0]
    assert root["children"][0]["span"]["kind"] == "tool"
    assert root["children"][0]["span"]["name"] == "fetch"
    assert {s["evaluator"] for s in data["scores"]} == {"contains", "quality"}
    assert data["expected"] == "ok"
    assert client.get(f"/api/runs/{run_id[:-3]}").status_code == 200  # prefixes work
    ambiguous = client.get(f"/api/runs/{run_id[:4]}")
    assert ambiguous.status_code == 409
    assert "detail" in ambiguous.json()
    assert client.get("/api/runs").json()[0]["run_id"]


def test_labeling_is_blind_and_labels_drive_calibration(client):
    exp = client.baseline_id
    page = client.get(f"/api/experiments/{exp}/labeling?rubric=quality&labeler=ann").json()
    assert page["rubric_text"] == "Says ok."
    assert page["scale"] is None
    assert len(page["items"]) == 16
    item = page["items"][0]
    assert item["expected"] == "ok"
    assert "scores" not in item  # blind to the judge
    assert "passed" not in item

    for it in page["items"]:
        label = "pass" if it["output"] == "ok" else "fail"
        if it["task_id"] == "t1":
            label = "fail"  # one disagreement
        r = client.post(
            "/api/labels",
            json={"run_id": it["run_id"], "rubric": "quality", "labeler": "ann", "label": label},
        )
        assert r.status_code == 201, r.text

    again = client.get(f"/api/experiments/{exp}/labeling?rubric=quality&labeler=ann").json()
    assert all(it["label"] in ("pass", "fail") for it in again["items"])
    cal = client.get(f"/api/experiments/{exp}/calibration?rubric=quality").json()
    assert cal["n"] == 16
    assert cal["experiment_name"] == "web"
    assert cal["agreement"] == pytest.approx(15 / 16)
    assert [d["task_id"] for d in cal["disagreements"]] == ["t1"]


def test_label_validation(client):
    run_id = str(client.baseline.results[0].run_id)
    bad = client.post(
        "/api/labels",
        json={"run_id": run_id, "rubric": "quality", "labeler": "a", "label": "maybe"},
    )
    assert bad.status_code == 422
    assert "pass/fail" in bad.json()["detail"]
    missing = client.get(f"/api/experiments/{client.baseline_id}/labeling?rubric=nope&labeler=a")
    assert missing.status_code == 404


def test_label_post_needs_json_content_type(client):
    """A cross-site <form> can only send text/plain or form data: it must be refused."""
    run_id = str(client.baseline.results[0].run_id)
    response = client.post(
        "/api/labels",
        content=f'{{"run_id": "{run_id}", "rubric": "quality", "labeler": "x", "label": "pass"}}',
        headers={"Content-Type": "text/plain"},
    )
    assert response.status_code == 422


def test_foreign_host_is_rejected(client):
    assert client.get("/api/health", headers={"Host": "evil.example"}).status_code == 400
    assert client.get("/api/health", headers={"Host": "localhost:8765"}).status_code == 200


def test_spa_routes_serve_the_app(env_settings, tmp_path):
    static = tmp_path / "static"
    static.mkdir()
    (static / "index.html").write_text("<div id=root></div>", encoding="utf-8")
    with TestClient(create_app(env_settings, static_dir=static)) as c:
        assert "id=root" in c.get("/").text
        assert "id=root" in c.get("/experiments/abc/label/quality").text
        assert c.get("/api/nope").headers["content-type"].startswith("application/json")


def test_missing_frontend_explains(env_settings, tmp_path):
    with TestClient(create_app(env_settings, static_dir=tmp_path / "none")) as c:
        response = c.get("/")
        assert response.status_code == 503
        assert "npm run build" in response.json()["detail"]
        assert c.get("/api/health").json()["ok"] is True
