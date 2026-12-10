from __future__ import annotations

from datetime import UTC, datetime, timedelta
from uuid import UUID

import pytest

from agenteval.store.repositories import AmbiguousRunIdError, RunNotFoundError
from agenteval.store.sink import StoreSink
from agenteval.tracing import RunStatus, SpanKind, SpanStatus, ToolPolicy, run, span, tool
from agenteval.tracing.schema import RunRecord, SpanRecord

T0 = datetime(2026, 1, 1, tzinfo=UTC)


def _run(run_id: UUID, started: datetime = T0) -> RunRecord:
    return RunRecord(run_id=run_id, status=RunStatus.OK, started_at=started, ended_at=started)


def _span(run_id: UUID, seq: int, **kwargs) -> SpanRecord:
    defaults = {
        "span_id": UUID(int=1000 + seq),
        "run_id": run_id,
        "parent_id": None,
        "seq": seq,
        "name": f"s{seq}",
        "kind": SpanKind.TOOL,
        "started_at": T0,
        "ended_at": T0 + timedelta(milliseconds=5),
        "latency_ms": 5.0,
    }
    return SpanRecord(**{**defaults, **kwargs})


def test_save_and_load_roundtrip(repo):
    run_id = UUID(int=1)
    child = _span(
        run_id,
        1,
        parent_id=UUID(int=1000),
        status=SpanStatus.ERROR,
        error="boom",
        input={"q": "x"},
        output=[1, 2],
        model="m",
        input_tokens=3,
        output_tokens=4,
        cost_usd=0.01,
        input_hash="sha256:ab",
        attributes={"k": "v"},
    )
    repo.save(_run(run_id), [child, _span(run_id, 0)])  # insertion order must not matter

    tree = repo.get_tree(run_id)
    assert tree.run == _run(run_id)
    [root] = tree.roots
    assert root.span == _span(run_id, 0)
    assert root.children[0].span == child


def test_large_payloads_go_to_blob_store(repo):
    run_id = UUID(int=2)
    big = {"rows": ["x" * 50] * 20}  # > 256 byte inline limit of the fixture
    repo.save(_run(run_id), [_span(run_id, 0, input=big, output="small")])

    [stored] = repo.get_spans(run_id, resolve_payloads=False)
    assert stored.input["$blob"].startswith("sha256:")
    assert stored.output == "small"
    [loaded] = repo.get_spans(run_id)
    assert loaded.input == big


def test_resolve_id(repo):
    first = UUID("01900000-0000-7000-8000-000000000001")
    second = UUID("01900000-0000-7000-8000-000000000002")
    other = UUID("01910000-0000-7000-8000-000000000003")
    repo.save(_run(first, T0), [])
    repo.save(_run(second, T0 + timedelta(seconds=1)), [])
    repo.save(_run(other, T0 + timedelta(seconds=2)), [])

    assert repo.resolve_id(str(second)) == second
    assert repo.resolve_id("0191") == other
    assert repo.resolve_id(str(first).replace("-", "").upper()) == first
    assert repo.resolve_id("latest") == other
    with pytest.raises(AmbiguousRunIdError):
        repo.resolve_id("0190")
    with pytest.raises(RunNotFoundError):
        repo.resolve_id("ffff")
    with pytest.raises(RunNotFoundError):
        repo.resolve_id("not-hex")


def test_list_runs_newest_first(repo):
    for i in range(3):
        repo.save(_run(UUID(int=10 + i), T0 + timedelta(minutes=i)), [])
    assert [r.run_id.int for r in repo.list_runs(limit=2)] == [12, 11]


def test_run_without_sink_persists_to_configured_database(env_settings):
    @tool(policy=ToolPolicy.READ_ONLY)
    def lookup(key: str) -> str:
        return key * 2

    with run(name="e2e") as handle, span("step"):
        lookup("ab")

    from agenteval.store.repositories import open_repository

    tree = open_repository().get_tree(handle.run_id)
    assert tree.run.name == "e2e"
    [step] = tree.roots
    assert step.children[0].span.output == "abab"


def test_failed_run_is_still_persisted(repo):
    with pytest.raises(KeyError), run(sink=StoreSink(repo)) as handle, span("step"):
        raise KeyError("missing")
    assert repo.get_run(handle.run_id).status is RunStatus.ERROR
    assert repo.get_spans(handle.run_id)[0].status is SpanStatus.ERROR
