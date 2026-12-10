from __future__ import annotations

import asyncio
from typing import TypedDict

import pytest
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.outputs import ChatGeneration, LLMResult
from langgraph.graph import END, START, StateGraph

from agenteval.tracing import (
    RunTree,
    SpanKind,
    SpanNode,
    SpanStatus,
    ToolPolicy,
    run,
    semconv,
    tool,
    trace,
)
from agenteval.tracing.context import start_span
from agenteval.tracing.langgraph import AgentevalCallbackHandler, _record_llm_result


class State(TypedDict, total=False):
    question: str
    sql: str
    rows: list[str]


@tool(policy=ToolPolicy.READ_ONLY)
def execute_sql(sql: str) -> list[str]:
    return [f"row for {sql}"]


def _fake_llm(*replies: str) -> GenericFakeChatModel:
    return GenericFakeChatModel(
        messages=iter(
            AIMessage(
                content=r,
                usage_metadata={"input_tokens": 7, "output_tokens": 3, "total_tokens": 10},
            )
            for r in replies
        )
    )


def _build_graph(llm: GenericFakeChatModel, *, fail_in_tools: bool = False):
    @trace("write_sql")
    def write_sql(question: str) -> str:
        return str(llm.invoke([HumanMessage(content=question)]).content)

    def agent(state: State) -> State:
        return {"sql": write_sql(state["question"])}

    def tools(state: State) -> State:
        if fail_in_tools:
            raise RuntimeError("database is locked")
        return {"rows": execute_sql(state["sql"])}

    graph = StateGraph(State)
    graph.add_node("agent", agent)
    graph.add_node("tools", tools)
    graph.add_edge(START, "agent")
    graph.add_edge("agent", "tools")
    graph.add_edge("tools", END)
    return graph.compile()


def _find(nodes: list[SpanNode], name: str) -> SpanNode:
    for node in nodes:
        if node.span.name == name:
            return node
        try:
            return _find(node.children, name)
        except LookupError:
            continue
    raise LookupError(name)


def _names(nodes: list[SpanNode]) -> list[str]:
    return [n.span.name for n in nodes]


def test_graph_is_recorded_without_edits(sink):
    graph = _build_graph(_fake_llm("SELECT 1"))
    with run(sink=sink) as handle:
        result = graph.invoke(
            {"question": "how many?"}, config={"callbacks": [AgentevalCallbackHandler()]}
        )
    assert result["rows"] == ["row for SELECT 1"]

    tree = RunTree.build(sink.runs[handle.run_id], sink.spans_for(handle.run_id))
    [root] = tree.roots
    assert root.span.kind is SpanKind.CHAIN
    assert _names(root.children) == ["agent", "tools"]  # hidden plumbing runnables skipped

    agent_node = root.children[0]
    assert agent_node.span.kind is SpanKind.AGENT_STEP
    assert agent_node.span.attributes[semconv.AGENTEVAL_LANGGRAPH_NODE] == "agent"

    # @trace inside the node nests under the node; the LLM call nests under @trace.
    [write_sql] = agent_node.children
    assert write_sql.span.name == "write_sql"
    [llm] = write_sql.children
    assert llm.span.kind is SpanKind.LLM
    assert llm.span.input["messages"][0]["content"] == "how many?"
    assert llm.span.output["content"] == "SELECT 1"
    assert (llm.span.input_tokens, llm.span.output_tokens) == (7, 3)
    assert llm.span.input_hash is not None

    tools_node = root.children[1]
    [tool_span] = tools_node.children
    assert tool_span.span.kind is SpanKind.TOOL
    assert tool_span.span.output == ["row for SELECT 1"]

    assert sink.runs[handle.run_id].input_tokens == 7


def test_llm_input_hash_is_stable_across_runs(sink):
    hashes = []
    for _ in range(2):
        graph = _build_graph(_fake_llm("SELECT 1"))
        with run(sink=sink) as handle:
            graph.invoke({"question": "q"}, config={"callbacks": [AgentevalCallbackHandler()]})
        tree = RunTree.build(sink.runs[handle.run_id], sink.spans_for(handle.run_id))
        hashes.append(_find(tree.roots, "GenericFakeChatModel").span.input_hash)
    assert hashes[0] == hashes[1]


def test_async_graph_nests_the_same_way(sink):
    graph = _build_graph(_fake_llm("SELECT 2"))

    async def main():
        async with run(sink=sink) as handle:
            await graph.ainvoke(
                {"question": "q"}, config={"callbacks": [AgentevalCallbackHandler()]}
            )
        return handle

    handle = asyncio.run(main())
    tree = RunTree.build(sink.runs[handle.run_id], sink.spans_for(handle.run_id))
    [root] = tree.roots
    assert _names(root.children) == ["agent", "tools"]
    assert _names(_find(tree.roots, "write_sql").children) == ["GenericFakeChatModel"]
    assert _names(_find(tree.roots, "tools").children) == ["execute_sql"]


def test_node_errors_are_recorded(sink):
    graph = _build_graph(_fake_llm("SELECT 1"), fail_in_tools=True)
    with (
        pytest.raises(RuntimeError, match="database is locked"),
        run(sink=sink) as handle,
    ):
        graph.invoke({"question": "q"}, config={"callbacks": [AgentevalCallbackHandler()]})

    tree = RunTree.build(sink.runs[handle.run_id], sink.spans_for(handle.run_id))
    tools_node = _find(tree.roots, "tools")
    assert tools_node.span.status is SpanStatus.ERROR
    assert tools_node.span.error == "RuntimeError: database is locked"


def test_graph_invoked_inside_a_traced_function_nests_under_it(sink):
    graph = _build_graph(_fake_llm("SELECT 1"))

    @trace("pipeline")
    def pipeline() -> None:
        graph.invoke({"question": "q"}, config={"callbacks": [AgentevalCallbackHandler()]})

    with run(sink=sink) as handle:
        pipeline()
    tree = RunTree.build(sink.runs[handle.run_id], sink.spans_for(handle.run_id))
    [root] = tree.roots
    assert root.span.name == "pipeline"
    assert root.children[0].span.kind is SpanKind.CHAIN


def test_llm_result_usage_fallback_and_cost(sink):
    response = LLMResult(
        generations=[
            [
                ChatGeneration(
                    message=AIMessage(content="hi"), generation_info={"finish_reason": "stop"}
                )
            ]
        ],
        llm_output={
            "token_usage": {"prompt_tokens": 100, "completion_tokens": 20},
            "model_name": "gpt-x",
        },
    )
    with run(sink=sink) as handle:
        active = start_span("llm", SpanKind.LLM)
        _record_llm_result(active, response, lambda model, i, o: (i + o) / 1000)
        active.end()

    [record] = sink.spans_for(handle.run_id)
    assert (record.input_tokens, record.output_tokens) == (100, 20)
    assert record.model == "gpt-x"
    assert record.cost_usd == pytest.approx(0.12)
    assert record.attributes[semconv.GEN_AI_RESPONSE_FINISH_REASONS] == ["stop"]
    assert sink.runs[handle.run_id].cost_usd == pytest.approx(0.12)


def test_langchain_tools_retrievers_and_completion_llms(sink):
    from langchain_core.documents import Document
    from langchain_core.language_models.fake import FakeListLLM
    from langchain_core.retrievers import BaseRetriever
    from langchain_core.tools import tool as lc_tool

    @lc_tool
    def list_tables(database: str) -> list[str]:
        """List tables in a database."""
        return ["singer", "concert"]

    class StaticRetriever(BaseRetriever):
        def _get_relevant_documents(self, query, *, run_manager):
            return [Document(page_content=f"doc about {query}")]

    config = {
        "callbacks": [AgentevalCallbackHandler()],
        "metadata": {semconv.AGENTEVAL_TOOL_POLICY: "read_only"},
    }
    with run(sink=sink) as handle:
        list_tables.invoke({"database": "main"}, config=config)
        StaticRetriever().invoke("singers", config=config)
        FakeListLLM(responses=["SELECT 1"]).invoke("write sql", config=config)

    tool_span, retriever_span, llm_span = sink.spans_for(handle.run_id)
    assert (tool_span.kind, tool_span.name) == (SpanKind.TOOL, "list_tables")
    assert tool_span.attributes[semconv.AGENTEVAL_TOOL_POLICY] == "read_only"
    assert tool_span.input == {"database": "main"}
    assert tool_span.output == ["singer", "concert"]
    assert tool_span.input_hash is not None

    assert retriever_span.kind is SpanKind.RETRIEVER
    assert retriever_span.input == {"query": "singers"}
    assert retriever_span.output[0]["page_content"] == "doc about singers"

    assert llm_span.kind is SpanKind.LLM
    assert llm_span.input["prompts"] == ["write sql"]
    assert llm_span.output == "SELECT 1"
    assert llm_span.attributes[semconv.GEN_AI_OPERATION_NAME] == semconv.OP_TEXT_COMPLETION


def test_langchain_tool_errors_are_recorded(sink):
    from langchain_core.tools import tool as lc_tool

    @lc_tool
    def broken(x: int) -> int:
        """Always fails."""
        raise ValueError("nope")

    with pytest.raises(ValueError, match="nope"), run(sink=sink) as handle:
        broken.invoke({"x": 1}, config={"callbacks": [AgentevalCallbackHandler()]})
    [span_record] = sink.spans_for(handle.run_id)
    assert span_record.status is SpanStatus.ERROR
