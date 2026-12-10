from __future__ import annotations

import asyncio
import contextvars
import threading
from typing import TYPE_CHECKING

import pytest

from agenteval.tracing import (
    RunStatus,
    RunTree,
    SpanKind,
    SpanStatus,
    ToolPolicy,
    current_span,
    get_tool_spec,
    run,
    semconv,
    span,
    tool,
    trace,
)

if TYPE_CHECKING:
    from agenteval.tracing import MemorySink


@tool(policy=ToolPolicy.READ_ONLY, hash_exclude=["request_id"])
def lookup(table: str, limit: int = 10, request_id: str = "") -> list[str]:
    return [f"{table}:{i}" for i in range(min(limit, 2))]


@trace
def plan(question: str) -> str:
    lookup("users", request_id="r1")
    return f"plan for {question}"


@trace("agent", kind=SpanKind.CHAIN)
def agent(question: str) -> str:
    return plan(question)


def _tree(sink: MemorySink, handle_run_id) -> RunTree:
    return RunTree.build(sink.runs[handle_run_id], sink.spans_for(handle_run_id))


def test_nested_spans_form_a_tree(sink):
    with run(sink=sink, name="demo", seed=7) as handle:
        assert agent("how many users?") == "plan for how many users?"

    tree = _tree(sink, handle.run_id)
    assert tree.run.status is RunStatus.OK
    assert tree.run.seed == 7
    [root] = tree.roots
    assert (root.span.name, root.span.kind) == ("agent", SpanKind.CHAIN)
    [plan_node] = root.children
    assert plan_node.span.name.endswith("plan")
    assert plan_node.span.kind is SpanKind.AGENT_STEP
    [tool_node] = plan_node.children
    assert tool_node.span.kind is SpanKind.TOOL
    assert [s.seq for s in sink.spans_for(handle.run_id)] == [0, 1, 2]


def test_span_captures_input_output_and_tool_metadata(sink):
    with run(sink=sink) as handle:
        lookup("orders", limit=1)

    [record] = sink.spans_for(handle.run_id)
    assert record.input == {"table": "orders", "limit": 1, "request_id": ""}
    assert record.output == ["orders:0"]
    assert record.attributes[semconv.AGENTEVAL_TOOL_POLICY] == "read_only"
    assert record.attributes[semconv.GEN_AI_TOOL_NAME] == "lookup"
    assert record.input_hash is not None
    assert record.input_hash.startswith("sha256:")
    assert record.latency_ms >= 0
    assert record.ended_at >= record.started_at


def test_tool_hash_ignores_excluded_args_and_defaults(sink):
    with run(sink=sink) as handle:
        lookup("users", request_id="a")
        lookup("users", 10, request_id="b")  # explicit default, different request id
        lookup("orders", request_id="a")

    hashes = [s.input_hash for s in sink.spans_for(handle.run_id)]
    assert hashes[0] == hashes[1]
    assert hashes[0] != hashes[2]


def test_get_tool_spec():
    spec = get_tool_spec(lookup)
    assert spec is not None
    assert spec.policy is ToolPolicy.READ_ONLY
    assert spec.hash_exclude == ("request_id",)
    assert get_tool_spec(plan) is None


def test_exception_marks_span_and_run_as_error(sink):
    @tool(policy=ToolPolicy.SIDE_EFFECTING)
    def write_row(value: int) -> None:
        raise ValueError(f"bad value {value}")

    with pytest.raises(ValueError, match="bad value 3"), run(sink=sink) as handle:
        write_row(3)

    [record] = sink.spans_for(handle.run_id)
    assert record.status is SpanStatus.ERROR
    assert record.error == "ValueError: bad value 3"
    [event] = record.events
    assert event.name == semconv.EXCEPTION_EVENT
    assert "Traceback" in event.attributes[semconv.EXCEPTION_STACKTRACE]
    assert sink.runs[handle.run_id].status is RunStatus.ERROR
    assert sink.runs[handle.run_id].error == "ValueError: bad value 3"


def test_spans_outside_a_run_are_detached(sink):
    assert agent("q") == "plan for q"
    with span("loose") as active:
        assert current_span() is active
    assert current_span() is None
    assert sink.spans == []


def test_methods_do_not_record_self(sink):
    class Agent:
        @trace
        def answer(self, question: str) -> str:
            return question.upper()

    with run(sink=sink) as handle:
        Agent().answer("hi")
    [record] = sink.spans_for(handle.run_id)
    assert record.input == {"question": "hi"}


def test_unhashable_tool_input_records_event_instead_of_failing(sink):
    class Opaque:
        pass

    @tool(policy=ToolPolicy.READ_ONLY)
    def use(obj: object) -> str:
        return "ok"

    with run(sink=sink) as handle:
        assert use(Opaque()) == "ok"
    [record] = sink.spans_for(handle.run_id)
    assert record.input_hash is None
    assert [e.name for e in record.events] == [semconv.AGENTEVAL_HASH_ERROR_EVENT]


def test_generators_are_rejected():
    with pytest.raises(TypeError, match="generator"):

        @trace
        def gen():  # pragma: no cover - never called
            yield 1


def test_runs_cannot_nest(sink):
    with run(sink=sink), pytest.raises(RuntimeError, match="nested"), run(sink=sink):
        pass


def test_llm_usage_is_totalled_on_the_run(sink):
    with run(sink=sink) as handle:
        for tokens in (10, 20):
            with span("call", SpanKind.LLM) as active:
                active.record_llm(
                    model="m", input_tokens=tokens, output_tokens=1, cost_usd=0.5, temperature=0
                )
        with span("not-llm", SpanKind.TOOL) as active:
            active.record_llm(input_tokens=1000)  # ignored: only LLM spans count

    record = sink.runs[handle.run_id]
    assert (record.input_tokens, record.output_tokens, record.cost_usd) == (30, 2, 1.0)
    first = sink.spans_for(handle.run_id)[0]
    assert first.model == "m"
    assert first.attributes[semconv.GEN_AI_REQUEST_TEMPERATURE] == 0


def test_async_tasks_nest_under_the_span_that_created_them(sink):
    @tool(policy=ToolPolicy.READ_ONLY)
    async def fetch(key: str) -> str:
        await asyncio.sleep(0.01)
        return key

    @trace
    async def fan_out() -> list[str]:
        return list(await asyncio.gather(fetch("a"), fetch("b"), fetch("c")))

    async def main():
        async with run(sink=sink) as handle:
            assert await fan_out() == ["a", "b", "c"]
        return handle

    handle = asyncio.run(main())
    tree = _tree(sink, handle.run_id)
    [root] = tree.roots
    assert sorted(child.span.output for child in root.children) == ["a", "b", "c"]
    assert all(not child.children for child in root.children)


def test_threads_keep_nesting_with_copied_context(sink):
    with run(sink=sink) as handle, span("parent") as parent:
        ctx = contextvars.copy_context()
        thread = threading.Thread(target=ctx.run, args=(lookup, "users"))
        thread.start()
        thread.join()

    child = next(s for s in sink.spans_for(handle.run_id) if s.kind is SpanKind.TOOL)
    assert child.parent_id == parent.span_id
