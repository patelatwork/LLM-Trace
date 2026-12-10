from __future__ import annotations

import contextlib
from dataclasses import dataclass

import pytest

from agenteval.tracing import MemorySink, SpanKind, ToolPolicy, run, tool, trace
from agenteval.tracing.replay import (
    RecordedError,
    ReplayMissError,
    ReplayMode,
    ReplaySession,
    diverge,
    replayable_steps,
    replaying,
)

calls: dict[str, int] = {}


def _count(name):
    calls[name] = calls.get(name, 0) + 1


@dataclass
class Row:
    name: str
    size: int


@tool(policy=ToolPolicy.READ_ONLY)
def lookup(key: str) -> list[tuple[str, int]]:
    _count("lookup")
    return [(key, len(key))]


@tool(policy=ToolPolicy.READ_ONLY)
def row(key: str) -> Row:
    _count("row")
    return Row(key, len(key))


@tool(policy=ToolPolicy.SIDE_EFFECTING)
def send(to: str) -> str:
    _count("send")
    return f"sent:{to}"


@tool(policy=ToolPolicy.READ_ONLY)
def flaky(key: str) -> str:
    _count("flaky")
    raise ConnectionError("db down")


@tool(policy=ToolPolicy.READ_ONLY, capture_output=False)
def secret(key: str) -> str:
    _count("secret")
    return "s3cret"


@trace(kind=SpanKind.LLM)
def model(prompt: str) -> str:
    _count("model")
    return prompt.upper()


@pytest.fixture(autouse=True)
def _reset():
    calls.clear()


def _record(fn):
    sink = MemorySink()
    with run(sink=sink) as handle, contextlib.suppress(Exception):
        fn()
    return sink.spans_for(handle.run_id)


def _replay(spans, fn, mode, **kw):
    sink = MemorySink()
    session = ReplaySession(spans, mode, **kw)
    result = None
    with run(sink=sink) as handle, replaying(session):
        result = fn()
    return result, session, sink.spans_for(handle.run_id)


def agent():
    rows = lookup("abc")
    send("boss")
    return model(f"{rows[0][0]}-{rows[0][1]}")


def test_llm_traces_are_hashed_and_replayable():
    spans = _record(agent)
    steps = replayable_steps(spans)
    assert [(s.kind, s.name) for s in steps] == [
        (SpanKind.TOOL, "lookup"),
        (SpanKind.TOOL, "send"),
        (SpanKind.LLM, "model"),
    ]
    assert all(s.input_hash for s in steps)


def test_frozen_tools_serves_tools_and_runs_llms_live():
    spans = _record(agent)
    calls.clear()
    result, session, new = _replay(spans, agent, ReplayMode.FROZEN_TOOLS)
    assert result == "ABC-3"
    assert calls == {"model": 1}
    assert session.stats.served == 2
    assert session.stats.live == 1
    sources = [s.attributes["agenteval.replay.source"] for s in replayable_steps(new)]
    assert sources == ["recorded", "recorded", "live"]
    assert diverge(spans, new).identical


def test_frozen_all_executes_nothing():
    spans = _record(agent)
    calls.clear()
    result, session, _ = _replay(spans, agent, ReplayMode.FROZEN_ALL)
    assert result == "ABC-3"
    assert calls == {}
    assert session.stats.served == 3


def test_fork_serves_steps_before_fork_point():
    spans = _record(agent)
    calls.clear()
    _, session, _ = _replay(spans, agent, ReplayMode.FORK, fork_at=1)
    assert calls == {"send": 1, "model": 1}
    assert (session.stats.served, session.stats.live) == (1, 2)
    with pytest.raises(ValueError, match="fork_at"):
        ReplaySession(spans, ReplayMode.FORK)


def test_recorded_values_are_restored_to_annotated_types():
    spans = _record(lambda: (lookup("ab"), row("xyz")))
    calls.clear()
    (rows, r), _, _ = _replay(spans, lambda: (lookup("ab"), row("xyz")), ReplayMode.FROZEN_ALL)
    assert rows == [("ab", 2)]
    assert isinstance(rows[0], tuple)
    assert r == Row("xyz", 3)
    assert calls == {}


def test_unrecorded_side_effect_is_blocked_but_read_only_falls_through():
    spans = _record(agent)
    calls.clear()

    def different():
        lookup("zzz")  # not recorded, read-only: runs live
        send("someone-else")  # not recorded, side-effecting: refused

    with pytest.raises(ReplayMissError, match="send"):
        _replay(spans, different, ReplayMode.FROZEN_TOOLS)
    assert calls == {"lookup": 1}


def test_fork_mode_allows_unrecorded_side_effects():
    spans = _record(agent)
    calls.clear()
    _replay(spans, lambda: send("new"), ReplayMode.FORK, fork_at=5)
    assert calls == {"send": 1}


def test_recorded_errors_are_reraised():
    spans = _record(lambda: flaky("k"))
    calls.clear()
    with pytest.raises(RecordedError, match="ConnectionError: db down"):
        _replay(spans, lambda: flaky("k"), ReplayMode.FROZEN_TOOLS)
    assert calls == {}


def test_uncaptured_outputs_run_live():
    spans = _record(lambda: secret("k"))
    calls.clear()
    result, session, _ = _replay(spans, lambda: secret("k"), ReplayMode.FROZEN_TOOLS)
    assert result == "s3cret"
    assert session.stats.unfaithful == 1
    assert calls == {"secret": 1}


def test_repeated_identical_calls_are_served_in_order():
    counter = iter(range(100))

    @tool(policy=ToolPolicy.READ_ONLY)
    def tick() -> int:
        return next(counter)

    spans = _record(lambda: [tick(), tick()])
    result, session, _ = _replay(spans, lambda: [tick(), tick(), tick()], ReplayMode.FROZEN_TOOLS)
    assert result[:2] == [0, 1]  # recorded, in order
    assert result[2] == 2  # third call had no recording: live
    assert session.stats.missed == 1


def test_divergence_points_at_the_first_different_call():
    a = _record(agent)
    b = _record(lambda: (lookup("abc"), lookup("other")))
    div = diverge(a, b)
    assert div.first.step == 1
    assert div.first.description == "called tool 'lookup' instead of tool 'send'"
    shorter = diverge(a, _record(lambda: lookup("abc")))
    assert shorter.first.step == 1
    assert shorter.first.description == "missing call tool 'send'"


def test_divergence_reports_output_changes_on_same_calls():
    a = _record(agent)
    b = _record(agent)
    b[-1] = b[-1].model_copy(update={"output": "different"})
    div = diverge(a, b)
    assert div.first is None
    assert div.output_changes == [2]
    assert not div.identical


def test_async_tools_are_replayed():
    import asyncio

    @tool(policy=ToolPolicy.READ_ONLY)
    async def fetch(url: str) -> str:
        _count("fetch")
        return url[::-1]

    spans = _record(lambda: asyncio.run(fetch("abc")))
    calls.clear()
    result, _, _ = _replay(spans, lambda: asyncio.run(fetch("abc")), ReplayMode.FROZEN_TOOLS)
    assert result == "cba"
    assert calls == {}


def test_trace_replayable_validation():
    with pytest.raises(ValueError, match="only LLM and tool"):
        trace(kind=SpanKind.CHAIN, replayable=True)
