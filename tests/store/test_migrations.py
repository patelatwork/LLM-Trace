from __future__ import annotations

import pytest
from alembic.autogenerate import compare_metadata
from alembic.migration import MigrationContext
from sqlalchemy import inspect

from agenteval.store import db
from agenteval.store.models import Base

TABLES = {"suites", "tasks", "experiments", "runs", "spans", "scores", "human_labels", "blobs"}


def test_upgrade_downgrade_upgrade(db_url):
    engine = db.make_engine(db_url)
    db.upgrade(engine)
    assert set(inspect(engine).get_table_names()) >= TABLES
    assert db.current_revision(engine) == db.head_revision()
    db.downgrade(engine, "base")
    assert not TABLES & set(inspect(engine).get_table_names())
    db.upgrade(engine)
    assert db.current_revision(engine) == db.head_revision()
    engine.dispose()


def test_migrations_match_models(db_url):
    engine = db.make_engine(db_url)
    db.upgrade(engine)
    with engine.connect() as conn:
        diff = compare_metadata(MigrationContext.configure(conn), Base.metadata)
    engine.dispose()
    assert diff == []


def test_ensure_schema_creates_empty_database_and_rejects_outdated(db_url):
    engine = db.make_engine(db_url)
    db.ensure_schema(engine)
    assert db.current_revision(engine) == db.head_revision()
    db.ensure_schema(engine)  # idempotent

    db.downgrade(engine, "base")
    with engine.begin() as conn:  # a non-empty DB that was never migrated
        conn.exec_driver_sql("CREATE TABLE unrelated (id INTEGER)")
    with pytest.raises(db.SchemaOutOfDateError, match="agenteval db upgrade"):
        db.ensure_schema(engine)
    engine.dispose()


def test_older_database_is_upgraded_or_refused(db_url):
    engine = db.make_engine(db_url)
    db.upgrade(engine, "0001")
    if engine.dialect.name == "sqlite":
        db.ensure_schema(engine)  # a local database from an older agenteval: upgraded
        assert db.current_revision(engine) == db.head_revision()
    else:
        with pytest.raises(db.SchemaOutOfDateError, match="agenteval db upgrade"):
            db.ensure_schema(engine)
    engine.dispose()


def test_database_from_a_newer_agenteval_is_refused(db_url):
    engine = db.make_engine(db_url)
    db.upgrade(engine)
    with engine.begin() as conn:
        conn.exec_driver_sql("UPDATE alembic_version SET version_num = '9999'")
    with pytest.raises(db.SchemaOutOfDateError):
        db.ensure_schema(engine)
    engine.dispose()
