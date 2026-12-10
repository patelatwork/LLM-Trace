from __future__ import annotations

from pathlib import Path

import pytest

from agenteval.config import Settings, get_settings
from agenteval.store import repositories
from agenteval.store.blobs import FileBlobStore
from agenteval.store.db import ensure_schema, make_engine, session_factory
from agenteval.store.repositories import RunRepository
from agenteval.tracing import MemorySink


@pytest.fixture
def sink() -> MemorySink:
    return MemorySink()


@pytest.fixture
def db_url(tmp_path: Path) -> str:
    return f"sqlite:///{(tmp_path / 'agenteval.db').as_posix()}"


@pytest.fixture
def repo(db_url: str, tmp_path: Path) -> RunRepository:
    engine = make_engine(db_url)
    ensure_schema(engine)
    return RunRepository(
        session_factory(engine), FileBlobStore(tmp_path / "blobs"), inline_limit=256
    )


@pytest.fixture
def env_settings(db_url: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Settings:
    """Point the default settings (used by run() and the CLI) at a temp database."""
    monkeypatch.setenv("AGENTEVAL_DB_URL", db_url)
    monkeypatch.setenv("AGENTEVAL_BLOB_DIR", str(tmp_path / "blobs"))
    get_settings.cache_clear()
    repositories._open.cache_clear()
    yield get_settings()
    get_settings.cache_clear()
    repositories._open.cache_clear()
