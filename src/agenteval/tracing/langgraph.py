"""LangChain/LangGraph callback handler that records graph execution as spans.

Attach it at invocation time; the graph itself needs no edits::

    with agenteval.run():
        graph.invoke(state, config={"callbacks": [AgentevalCallbackHandler()]})

Requires the ``langgraph`` extra (``langchain-core``).
"""

from __future__ import annotations

import threading
from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING, Any

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.outputs import ChatGeneration

from agenteval.tracing import semconv
from agenteval.tracing.context import ActiveSpan, _current_span, open_ancestor, start_span
from agenteval.tracing.hashing import input_hash
from agenteval.tracing.schema import SpanKind, ToolPolicy
from agenteval.tracing.serialize import NotSerializableError, to_jsonable

if TYPE_CHECKING:
    from uuid import UUID

    from langchain_core.documents import Document
    from langchain_core.messages import BaseMessage
    from langchain_core.outputs import LLMResult

CostFn = Callable[[str, int, int], float | None]
"""(model, input_tokens, output_tokens) -> cost in USD, or None if unknown."""

TAG_HIDDEN = "langgraph:hidden"  # langgraph.constants.TAG_HIDDEN; internal plumbing runnables
TOOL_POLICY_METADATA_KEY = semconv.AGENTEVAL_TOOL_POLICY
# Fields that differ between otherwise identical LLM calls (LangChain assigns fresh ids).
LLM_HASH_EXCLUDE = ("messages.id",)


class AgentevalCallbackHandler(BaseCallbackHandler):
    """Maps LangChain runs (``run_id``/``parent_run_id``) onto agenteval spans.

    While a chain, LLM or tool run is open its span is also the *current* span, so
    ``@trace``/``@tool`` functions called inside a graph node nest under that node.
    The handler never raises into the graph.
    """

    run_inline = True  # keep callbacks on the caller's thread/task so context propagates
    raise_error = False

    def __init__(self, *, cost_fn: CostFn | None = None) -> None:
        self._cost_fn = cost_fn
        self._lock = threading.Lock()
        self._open: dict[UUID, tuple[ActiveSpan, ActiveSpan | None]] = {}
        # Hidden LangGraph runs are not recorded; their children attach to this span instead.
        self._hidden: dict[UUID, ActiveSpan | None] = {}

    # -- chains / graph nodes -------------------------------------------------------------

    def on_chain_start(
        self,
        serialized: dict[str, Any],
        inputs: dict[str, Any],
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        tags: list[str] | None = None,
        metadata: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        metadata = metadata or {}
        name = _run_name(serialized, kwargs, default="chain")
        if TAG_HIDDEN in (tags or []):
            with self._lock:
                self._hidden[run_id] = self._parent_for(parent_run_id)
            return
        attributes: dict[str, Any] = {}
        kind = SpanKind.CHAIN
        node = metadata.get("langgraph_node")
        if node is not None and node == name:
            kind = SpanKind.AGENT_STEP
            attributes[semconv.AGENTEVAL_LANGGRAPH_NODE] = node
            if (step := metadata.get("langgraph_step")) is not None:
                attributes[semconv.AGENTEVAL_LANGGRAPH_STEP] = step
        active = self._start(run_id, parent_run_id, name, kind, attributes)
        active.set_input(inputs)

    def on_chain_end(
        self,
        outputs: dict[str, Any],
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        **kwargs: Any,
    ) -> None:
        self._end(run_id, output=outputs)

    def on_chain_error(
        self,
        error: BaseException,
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        **kwargs: Any,
    ) -> None:
        self._end(run_id, error=error)

    # -- models ---------------------------------------------------------------------------

    def on_chat_model_start(
        self,
        serialized: dict[str, Any],
        messages: list[list[BaseMessage]],
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        tags: list[str] | None = None,
        metadata: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        batch: Any = messages[0] if len(messages) == 1 else messages
        self._start_llm(
            serialized,
            {"messages": batch},
            semconv.OP_CHAT,
            run_id,
            parent_run_id,
            metadata,
            kwargs,
        )

    def on_llm_start(
        self,
        serialized: dict[str, Any],
        prompts: list[str],
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        tags: list[str] | None = None,
        metadata: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        self._start_llm(
            serialized,
            {"prompts": prompts},
            semconv.OP_TEXT_COMPLETION,
            run_id,
            parent_run_id,
            metadata,
            kwargs,
        )

    def on_llm_end(
        self,
        response: LLMResult,
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        tags: list[str] | None = None,
        **kwargs: Any,
    ) -> None:
        with self._lock:
            entry = self._open.get(run_id)
        if entry is not None:
            _record_llm_result(entry[0], response, self._cost_fn)
        self._end(run_id)

    def on_llm_error(
        self,
        error: BaseException,
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        tags: list[str] | None = None,
        **kwargs: Any,
    ) -> None:
        self._end(run_id, error=error)

    # -- tools ----------------------------------------------------------------------------

    def on_tool_start(
        self,
        serialized: dict[str, Any],
        input_str: str,
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        tags: list[str] | None = None,
        metadata: dict[str, Any] | None = None,
        inputs: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        name = _run_name(serialized, kwargs, default="tool")
        attributes: dict[str, Any] = {
            semconv.GEN_AI_OPERATION_NAME: semconv.OP_EXECUTE_TOOL,
            semconv.GEN_AI_TOOL_NAME: name,
        }
        policy = (metadata or {}).get(TOOL_POLICY_METADATA_KEY)
        if policy is not None:
            attributes[semconv.AGENTEVAL_TOOL_POLICY] = ToolPolicy(policy).value
        if (call_id := kwargs.get("tool_call_id")) is not None:
            attributes[semconv.GEN_AI_TOOL_CALL_ID] = call_id
        active = self._start(run_id, parent_run_id, name, SpanKind.TOOL, attributes)
        tool_input: Any = inputs if inputs is not None else input_str
        active.set_input(tool_input)
        _set_hash(active, tool_input, ())

    def on_tool_end(
        self,
        output: Any,
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        **kwargs: Any,
    ) -> None:
        self._end(run_id, output=output)

    def on_tool_error(
        self,
        error: BaseException,
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        **kwargs: Any,
    ) -> None:
        self._end(run_id, error=error)

    # -- retrievers -----------------------------------------------------------------------

    def on_retriever_start(
        self,
        serialized: dict[str, Any],
        query: str,
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        tags: list[str] | None = None,
        metadata: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        name = _run_name(serialized, kwargs, default="retriever")
        active = self._start(run_id, parent_run_id, name, SpanKind.RETRIEVER, {})
        active.set_input({"query": query})
        _set_hash(active, {"query": query}, ())

    def on_retriever_end(
        self,
        documents: Sequence[Document],
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        **kwargs: Any,
    ) -> None:
        self._end(run_id, output=list(documents))

    def on_retriever_error(
        self,
        error: BaseException,
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        **kwargs: Any,
    ) -> None:
        self._end(run_id, error=error)

    # -- internals ------------------------------------------------------------------------

    def _parent_for(self, parent_run_id: UUID | None) -> ActiveSpan | None:
        """Pick the parent span: LangChain's parent, unless a deeper agenteval span is current.

        A ``@trace`` function inside a node that calls a model is not a LangChain run, so
        LangChain reports the node as the parent. The current span is preferred whenever
        it sits below that parent, which keeps such calls nested correctly.
        """
        lc_parent: ActiveSpan | None = None
        if parent_run_id is not None:
            if parent_run_id in self._open:
                lc_parent = self._open[parent_run_id][0]
            elif parent_run_id in self._hidden:
                lc_parent = self._hidden[parent_run_id]
        current = open_ancestor(_current_span.get())
        if lc_parent is None:
            return current
        if current is not None and (current is lc_parent or current.is_descendant_of(lc_parent)):
            return current
        return lc_parent

    def _start(
        self,
        run_id: UUID,
        parent_run_id: UUID | None,
        name: str,
        kind: SpanKind,
        attributes: dict[str, Any],
    ) -> ActiveSpan:
        with self._lock:
            parent = self._parent_for(parent_run_id)
        active = start_span(name, kind, parent=parent, attributes=attributes)
        previous = _current_span.get()
        _current_span.set(active)
        with self._lock:
            self._open[run_id] = (active, previous)
        return active

    def _start_llm(
        self,
        serialized: dict[str, Any],
        payload: dict[str, Any],
        operation: str,
        run_id: UUID,
        parent_run_id: UUID | None,
        metadata: dict[str, Any] | None,
        kwargs: dict[str, Any],
    ) -> None:
        metadata = metadata or {}
        params: dict[str, Any] = dict(kwargs.get("invocation_params") or {})
        model = params.get("model") or params.get("model_name") or metadata.get("ls_model_name")
        name = _run_name(serialized, kwargs, default="llm")
        active = self._start(
            run_id, parent_run_id, name, SpanKind.LLM, {semconv.GEN_AI_OPERATION_NAME: operation}
        )
        temperature = params.get("temperature", metadata.get("ls_temperature"))
        active.record_llm(
            model=str(model) if model is not None else None,
            provider=metadata.get("ls_provider"),
            temperature=float(temperature) if temperature is not None else None,
            seed=params.get("seed"),
        )
        recorded = {**payload, "params": params}
        active.set_input(recorded)
        _set_hash(active, recorded, LLM_HASH_EXCLUDE)

    def _end(self, run_id: UUID, *, output: Any = None, error: BaseException | None = None) -> None:
        with self._lock:
            self._hidden.pop(run_id, None)
            entry = self._open.pop(run_id, None)
        if entry is None:
            return
        active, previous = entry
        if error is not None:
            active.record_exception(error)
        elif output is not None:
            active.set_output(output)
        if _current_span.get() is active:
            _current_span.set(previous)
        active.end()


def _run_name(serialized: dict[str, Any] | None, kwargs: dict[str, Any], *, default: str) -> str:
    if name := kwargs.get("name"):
        return str(name)
    if serialized:
        if name := serialized.get("name"):
            return str(name)
        ident = serialized.get("id")
        if isinstance(ident, list) and ident:
            return str(ident[-1])
    return default


def _set_hash(active: ActiveSpan, value: Any, exclude: Sequence[str]) -> None:
    try:
        active.input_hash = input_hash(value, exclude=exclude)
    except NotSerializableError as exc:
        active.add_event(semconv.AGENTEVAL_HASH_ERROR_EVENT, reason=str(exc))


def _record_llm_result(active: ActiveSpan, response: LLMResult, cost_fn: CostFn | None) -> None:
    llm_output = response.llm_output or {}
    generations = response.generations[0] if response.generations else []
    outputs: list[Any] = []
    finish_reasons: list[str] = []
    input_tokens: int | None = None
    output_tokens: int | None = None
    response_model: Any = llm_output.get("model_name") or llm_output.get("model")
    for generation in generations:
        info = generation.generation_info or {}
        if reason := info.get("finish_reason"):
            finish_reasons.append(str(reason))
        if isinstance(generation, ChatGeneration):
            message = generation.message
            outputs.append(to_jsonable(message))
            usage = getattr(message, "usage_metadata", None)
            if usage:
                input_tokens = (input_tokens or 0) + int(usage.get("input_tokens", 0))
                output_tokens = (output_tokens or 0) + int(usage.get("output_tokens", 0))
            response_model = response_model or message.response_metadata.get("model_name")
        else:
            outputs.append(generation.text)
    if input_tokens is None and (usage := llm_output.get("token_usage")):
        input_tokens = int(usage.get("prompt_tokens", 0))
        output_tokens = int(usage.get("completion_tokens", 0))
    active.set_output(outputs[0] if len(outputs) == 1 else outputs)
    if response_model:
        active.set_attribute(semconv.GEN_AI_RESPONSE_MODEL, str(response_model))
    if finish_reasons:
        active.set_attribute(semconv.GEN_AI_RESPONSE_FINISH_REASONS, finish_reasons)
    model = active.model or (str(response_model) if response_model else None)
    cost: float | None = None
    if cost_fn is not None and model is not None and input_tokens is not None:
        cost = cost_fn(model, input_tokens, output_tokens or 0)
    active.record_llm(
        model=model, input_tokens=input_tokens, output_tokens=output_tokens, cost_usd=cost
    )
