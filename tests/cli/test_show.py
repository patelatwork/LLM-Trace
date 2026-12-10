from __future__ import annotations

import io
import json
from datetime import UTC, datetime, timedelta
from uuid import UUID

import pytest
from rich.console import Console
from typer.testing import CliRunner

from agenteval.cli.app import app
from agenteval.cli.render import format_cost, format_duration, render_run
from agenteval.tracing import SpanKind, SpanStatus, ToolPolicy, run, span, tool
from agenteval.tracing.schema import RunRecord, RunStatus, RunTree, SpanRecord

T0 = datetime(2026, 1, 1, 12, 0, tzinfo=UTC)
RUN_ID = UUID("01940000-0000-7000-8000-0000000000aa")
runner = CliRunner()


def _span(seq, name, kind, parent=None, **kwargs) -> SpanRecord:
    return SpanRecord(
        span_id=UUID(int=seq + 1),
        run_id=RUN_ID,
        parent_id=UUID(int=parent + 1) if parent is not None else None,
        seq=seq,
        name=name,
        kind=kind,
        started_at=T0,
        ended_at=T0,
        **kwargs,
    )


def _fixed_tree() -> RunTree:
    spans = [
        _span(0, "LangGraph", SpanKind.CHAIN, latency_ms=1532.4),
        _span(1, "agent", SpanKind.AGENT_STEP, 0, latency_ms=1210.0),
        _span(
            2,
            "ChatOpenAI",
            SpanKind.LLM,
            1,
            latency_ms=1180.2,
            model="gpt-4o-mini",
            input_tokens=1204,
            output_tokens=87,
            cost_usd=0.00023,
            input={"messages": [{"role": "user", "content": "How many singers are there?"}]},
            output={"content": "SELECT count(*) FROM singer"},
        ),
        _span(
            3,
            "execute_sql",
            SpanKind.TOOL,
            0,
            latency_ms=4.2,
            status=SpanStatus.ERROR,
            error="OperationalError: no such table: singer",
            input={"sql": "SELECT count(*) FROM singer"},
        ),
    ]
    record = RunRecord(
        run_id=RUN_ID,
        name="spider-dev-0001",
        status=RunStatus.ERROR,
        started_at=T0,
        ended_at=T0 + timedelta(seconds=1.6),
        latency_ms=1601.0,
        seed=3,
        input_tokens=1204,
        output_tokens=87,
        cost_usd=0.00023,
        error="OperationalError: no such table: singer",
    )
    return RunTree.build(record, spans)


def _plain(renderable) -> str:
    # legacy_windows=False: same box characters on every OS (Windows would swap in square corners).
    console = Console(
        file=io.StringIO(), width=110, color_system=None, record=True, legacy_windows=False
    )
    console.print(renderable)
    return console.export_text()


def test_render_snapshot(snapshot):
    assert _plain(render_run(_fixed_tree())) == snapshot


def test_render_with_io_snapshot(snapshot):
    assert _plain(render_run(_fixed_tree(), show_io=True, io_chars=40)) == snapshot


@pytest.mark.parametrize(
    ("ms", "expected"),
    [(None, "-"), (0.25, "250us"), (12.34, "12.3ms"), (1532.4, "1.53s"), (61_500, "1m01.5s")],
)
def test_format_duration(ms, expected):
    assert format_duration(ms) == expected


def test_format_cost():
    assert (format_cost(None), format_cost(0.00023), format_cost(12.5)) == (
        "-",
        "$0.0002",
        "$12.50",
    )


@pytest.fixture
def recorded_run(env_settings):
    @tool(policy=ToolPolicy.READ_ONLY)
    def execute_sql(sql: str) -> list[int]:
        return [42]

    with run(name="cli-demo") as handle, span("agent"):
        execute_sql("SELECT 42")
    return handle.run_id


def test_show_latest(recorded_run):
    result = runner.invoke(app, ["show", "latest"])
    assert result.exit_code == 0, result.output
    assert str(recorded_run) in result.output
    assert "execute_sql" in result.output
    assert "TOOL" in result.output


def test_show_by_prefix_with_io(recorded_run):
    result = runner.invoke(app, ["show", str(recorded_run)[:13], "--io"])
    assert result.exit_code == 0, result.output
    assert "SELECT 42" in result.output


def test_show_json(recorded_run):
    result = runner.invoke(app, ["show", str(recorded_run), "--json"])
    assert result.exit_code == 0, result.output
    payload = json.loads(result.output)
    assert payload["run"]["name"] == "cli-demo"
    assert payload["roots"][0]["children"][0]["span"]["output"] == [42]


def test_show_unknown_run_exits_nonzero(recorded_run):
    result = runner.invoke(app, ["show", "ffffffff"])
    assert result.exit_code == 1
    assert "no run matches" in result.output


def test_runs_lists_recent(recorded_run):
    result = runner.invoke(app, ["runs"])
    assert result.exit_code == 0, result.output
    assert "cli-demo" in result.output


def test_db_commands(env_settings):
    assert runner.invoke(app, ["db", "upgrade"]).exit_code == 0
    result = runner.invoke(app, ["db", "current"])
    assert result.exit_code == 0
    from agenteval.store.db import head_revision

    assert f"current: {head_revision()}" in result.output
