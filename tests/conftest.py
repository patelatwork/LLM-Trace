from __future__ import annotations

import os
from collections.abc import Iterator
from pathlib import Path

import pytest
from sqlalchemy import create_engine

from agenteval.config import Settings, get_settings
from agenteval.store import repositories
from agenteval.store.blobs import FileBlobStore
from agenteval.store.db import ensure_schema, make_engine, session_factory
from agenteval.store.repositories import RunRepository
from agenteval.tracing import MemorySink


@pytest.fixture
def sink() -> MemorySink:
    return MemorySink()


# Set AGENTEVAL_TEST_DB_URL (e.g. postgresql+psycopg://user:pw@localhost/agenteval_test) to
# run the suite against a server database. Its public schema is wiped before each test.
SERVER_DB_URL = os.environ.get("AGENTEVAL_TEST_DB_URL")


@pytest.fixture
def db_url(tmp_path: Path) -> str:
    if not SERVER_DB_URL:
        return f"sqlite:///{(tmp_path / 'agenteval.db').as_posix()}"
    engine = create_engine(SERVER_DB_URL)
    with engine.begin() as conn:
        conn.exec_driver_sql("DROP SCHEMA public CASCADE")
        conn.exec_driver_sql("CREATE SCHEMA public")
    engine.dispose()
    return SERVER_DB_URL


@pytest.fixture
def repo(db_url: str, tmp_path: Path) -> Iterator[RunRepository]:
    engine = make_engine(db_url)
    ensure_schema(engine)
    yield RunRepository(
        session_factory(engine), FileBlobStore(tmp_path / "blobs"), inline_limit=256
    )
    engine.dispose()


@pytest.fixture
def env_settings(db_url: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Settings:
    """Point the default settings (used by run() and the CLI) at a temp database."""
    monkeypatch.setenv("AGENTEVAL_DB_URL", db_url)
    monkeypatch.setenv("AGENTEVAL_BLOB_DIR", str(tmp_path / "blobs"))
    get_settings.cache_clear()
    repositories.close_all()
    yield get_settings()
    get_settings.cache_clear()
    repositories.close_all()
