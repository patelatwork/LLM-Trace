"""SQLAlchemy 2.0 models for the full data model.

Portable across SQLite and Postgres: enums are stored as short strings (no native enum
types), JSON uses the generic ``JSON`` type and ids use the generic ``Uuid`` type.
Large span payloads live in the blob store and are referenced by ``*_ref`` columns.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any
from uuid import UUID

from sqlalchemy import (
    JSON,
    Boolean,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    LargeBinary,
    MetaData,
    String,
    Text,
    UniqueConstraint,
    Uuid,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column

NAMING_CONVENTION = {
    "ix": "ix_%(table_name)s_%(column_0_N_name)s",
    "uq": "uq_%(table_name)s_%(column_0_N_name)s",
    "ck": "ck_%(table_name)s_%(constraint_name)s",
    "fk": "fk_%(table_name)s_%(column_0_name)s_%(referred_table_name)s",
    "pk": "pk_%(table_name)s",
}

Json = JSON(none_as_null=True)
Timestamp = DateTime(timezone=True)


class Base(DeclarativeBase):
    metadata = MetaData(naming_convention=NAMING_CONVENTION)


class Suite(Base):
    __tablename__ = "suites"

    id: Mapped[UUID] = mapped_column(Uuid, primary_key=True)
    name: Mapped[str] = mapped_column(String(200))
    version: Mapped[str] = mapped_column(String(64))
    # Hash over the task set; experiments are only comparable on the same suite_hash.
    suite_hash: Mapped[str] = mapped_column(String(80), index=True)
    description: Mapped[str | None] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(Timestamp)

    __table_args__ = (UniqueConstraint("name", "version"),)


class Task(Base):
    __tablename__ = "tasks"

    id: Mapped[UUID] = mapped_column(Uuid, primary_key=True)
    suite_id: Mapped[UUID] = mapped_column(ForeignKey("suites.id", ondelete="CASCADE"))
    external_id: Mapped[str] = mapped_column(String(200))
    input_json: Mapped[Any] = mapped_column(Json)
    expected_json: Mapped[Any] = mapped_column(Json, nullable=True)
    metadata_json: Mapped[dict[str, Any] | None] = mapped_column(Json)
    # Order in the source data (null for tasks stored before agenteval recorded it).
    position: Mapped[int | None] = mapped_column(Integer)

    __table_args__ = (UniqueConstraint("suite_id", "external_id"),)


class Experiment(Base):
    __tablename__ = "experiments"

    id: Mapped[UUID] = mapped_column(Uuid, primary_key=True)
    name: Mapped[str] = mapped_column(String(200))
    suite_id: Mapped[UUID | None] = mapped_column(ForeignKey("suites.id"))
    config_json: Mapped[dict[str, Any]] = mapped_column(Json)
    git_sha: Mapped[str | None] = mapped_column(String(64))
    prompt_hash: Mapped[str | None] = mapped_column(String(80))
    baseline_of: Mapped[UUID | None] = mapped_column(ForeignKey("experiments.id"))
    created_at: Mapped[datetime] = mapped_column(Timestamp)


class Run(Base):
    __tablename__ = "runs"

    id: Mapped[UUID] = mapped_column(Uuid, primary_key=True)
    name: Mapped[str | None] = mapped_column(String(200))
    experiment_id: Mapped[UUID | None] = mapped_column(
        ForeignKey("experiments.id", ondelete="CASCADE"), index=True
    )
    task_id: Mapped[UUID | None] = mapped_column(ForeignKey("tasks.id"), index=True)
    replay_of: Mapped[UUID | None] = mapped_column(ForeignKey("runs.id"), index=True)
    replay_mode: Mapped[str | None] = mapped_column(String(32))
    seed: Mapped[int | None] = mapped_column(Integer)
    status: Mapped[str] = mapped_column(String(16))
    started_at: Mapped[datetime] = mapped_column(Timestamp, index=True)
    ended_at: Mapped[datetime | None] = mapped_column(Timestamp)
    latency_ms: Mapped[float | None] = mapped_column(Float)
    input_tokens: Mapped[int | None] = mapped_column(Integer)
    output_tokens: Mapped[int | None] = mapped_column(Integer)
    cost_usd: Mapped[float | None] = mapped_column(Float)
    # Version of the model price table used for cost_usd, so costs stay reproducible.
    pricing_version: Mapped[str | None] = mapped_column(String(64))
    error: Mapped[str | None] = mapped_column(Text)
    metadata_json: Mapped[dict[str, Any] | None] = mapped_column(Json)


class Span(Base):
    __tablename__ = "spans"

    id: Mapped[UUID] = mapped_column(Uuid, primary_key=True)
    run_id: Mapped[UUID] = mapped_column(ForeignKey("runs.id", ondelete="CASCADE"))
    # No FK on parent_id: spans of one run are inserted together, in any order.
    parent_id: Mapped[UUID | None] = mapped_column(Uuid)
    seq: Mapped[int] = mapped_column(Integer)
    name: Mapped[str] = mapped_column(String(200))
    kind: Mapped[str] = mapped_column(String(16))
    status: Mapped[str] = mapped_column(String(16))
    started_at: Mapped[datetime] = mapped_column(Timestamp)
    ended_at: Mapped[datetime] = mapped_column(Timestamp)
    latency_ms: Mapped[float] = mapped_column(Float)
    input_json: Mapped[Any] = mapped_column(Json, nullable=True)
    input_ref: Mapped[str | None] = mapped_column(String(80))
    output_json: Mapped[Any] = mapped_column(Json, nullable=True)
    output_ref: Mapped[str | None] = mapped_column(String(80))
    error: Mapped[str | None] = mapped_column(Text)
    model: Mapped[str | None] = mapped_column(String(200))
    input_tokens: Mapped[int | None] = mapped_column(Integer)
    output_tokens: Mapped[int | None] = mapped_column(Integer)
    cost_usd: Mapped[float | None] = mapped_column(Float)
    input_hash: Mapped[str | None] = mapped_column(String(80))
    attributes_json: Mapped[dict[str, Any] | None] = mapped_column(Json)
    events_json: Mapped[list[Any] | None] = mapped_column(Json)

    __table_args__ = (
        UniqueConstraint("run_id", "seq"),
        Index(None, "kind", "input_hash"),
    )


class Score(Base):
    __tablename__ = "scores"

    id: Mapped[UUID] = mapped_column(Uuid, primary_key=True)
    run_id: Mapped[UUID] = mapped_column(ForeignKey("runs.id", ondelete="CASCADE"), index=True)
    evaluator: Mapped[str] = mapped_column(String(100))
    evaluator_version: Mapped[str] = mapped_column(String(32))
    score: Mapped[float | None] = mapped_column(Float)
    passed: Mapped[bool | None] = mapped_column(Boolean)
    reason: Mapped[str | None] = mapped_column(Text)
    judge_model: Mapped[str | None] = mapped_column(String(200))
    details_json: Mapped[dict[str, Any] | None] = mapped_column(Json)
    created_at: Mapped[datetime] = mapped_column(Timestamp)

    __table_args__ = (UniqueConstraint("run_id", "evaluator", "evaluator_version"),)


class HumanLabel(Base):
    __tablename__ = "human_labels"

    id: Mapped[UUID] = mapped_column(Uuid, primary_key=True)
    run_id: Mapped[UUID] = mapped_column(ForeignKey("runs.id", ondelete="CASCADE"), index=True)
    # The judge rubric / evaluator this label calibrates against.
    rubric: Mapped[str] = mapped_column(String(100))
    labeler: Mapped[str] = mapped_column(String(100))
    score: Mapped[float | None] = mapped_column(Float)
    passed: Mapped[bool | None] = mapped_column(Boolean)
    note: Mapped[str | None] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(Timestamp)

    __table_args__ = (UniqueConstraint("run_id", "rubric", "labeler"),)


class Blob(Base):
    """Large span payloads, when they live in the database (any server database: every
    client reads the same blobs). SQLite setups keep them as files instead."""

    __tablename__ = "blobs"

    ref: Mapped[str] = mapped_column(String(71), primary_key=True)  # "sha256:<hex>"
    data: Mapped[bytes] = mapped_column(LargeBinary)
    size: Mapped[int] = mapped_column(Integer)
    created_at: Mapped[datetime] = mapped_column(Timestamp)
