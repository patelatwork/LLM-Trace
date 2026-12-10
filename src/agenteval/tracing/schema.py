"""Pydantic records produced by the tracer and persisted by the store."""

from __future__ import annotations

from datetime import datetime
from enum import StrEnum
from typing import Any
from uuid import UUID

from pydantic import BaseModel, Field

JSONValue = Any
"""A value made only of dict[str, ...], list, str, int, float, bool and None."""


class SpanKind(StrEnum):
    LLM = "llm"
    TOOL = "tool"
    AGENT_STEP = "agent_step"
    RETRIEVER = "retriever"
    CHAIN = "chain"


class SpanStatus(StrEnum):
    OK = "ok"
    ERROR = "error"


class RunStatus(StrEnum):
    RUNNING = "running"
    OK = "ok"
    ERROR = "error"


class ToolPolicy(StrEnum):
    """How replay treats a tool call that has no recorded match."""

    READ_ONLY = "read_only"  # safe to fall through to the live tool
    SIDE_EFFECTING = "side_effecting"  # must be stubbed or raise


class SpanEvent(BaseModel):
    name: str
    timestamp: datetime
    attributes: dict[str, JSONValue] = Field(default_factory=dict)


class SpanRecord(BaseModel):
    span_id: UUID
    run_id: UUID  # also serves as the OpenTelemetry trace id
    parent_id: UUID | None
    seq: int  # start order within the run
    name: str
    kind: SpanKind
    status: SpanStatus = SpanStatus.OK
    started_at: datetime
    ended_at: datetime
    latency_ms: float
    input: JSONValue = None
    output: JSONValue = None
    error: str | None = None
    model: str | None = None
    input_tokens: int | None = None
    output_tokens: int | None = None
    cost_usd: float | None = None
    input_hash: str | None = None
    attributes: dict[str, JSONValue] = Field(default_factory=dict)
    events: list[SpanEvent] = Field(default_factory=list)


class RunRecord(BaseModel):
    run_id: UUID
    name: str | None = None
    experiment_id: UUID | None = None
    task_id: UUID | None = None
    replay_of: UUID | None = None
    replay_mode: str | None = None
    seed: int | None = None
    status: RunStatus
    started_at: datetime
    ended_at: datetime | None = None
    latency_ms: float | None = None
    input_tokens: int | None = None
    output_tokens: int | None = None
    cost_usd: float | None = None
    error: str | None = None
    metadata: dict[str, JSONValue] = Field(default_factory=dict)


class SpanNode(BaseModel):
    span: SpanRecord
    children: list[SpanNode] = Field(default_factory=list)


class RunTree(BaseModel):
    run: RunRecord
    roots: list[SpanNode]

    @classmethod
    def build(cls, run: RunRecord, spans: list[SpanRecord]) -> RunTree:
        """Assemble spans into a tree ordered by ``seq``; orphans become roots."""
        nodes = {s.span_id: SpanNode(span=s) for s in sorted(spans, key=lambda s: s.seq)}
        roots: list[SpanNode] = []
        for node in nodes.values():
            parent = nodes.get(node.span.parent_id) if node.span.parent_id else None
            (parent.children if parent else roots).append(node)
        return cls(run=run, roots=roots)
