from __future__ import annotations

import pytest

from agenteval.config import Settings
from agenteval.store import repositories
from agenteval.store.blobs import BlobNotFoundError, DbBlobStore, FileBlobStore
from agenteval.store.db import ensure_schema, make_engine, session_factory
from agenteval.tracing import run, span


@pytest.fixture
def sessions(db_url):
    engine = make_engine(db_url)
    ensure_schema(engine)
    yield session_factory(engine)
    engine.dispose()


def test_db_blob_store_round_trip_and_dedupes(sessions):
    store = DbBlobStore(sessions)
    ref = store.put(b"hello" * 1000)
    assert ref.startswith("sha256:")
    assert store.put(b"hello" * 1000) == ref  # content-addressed: stored once
    assert store.get(ref) == b"hello" * 1000
    with pytest.raises(BlobNotFoundError):
        store.get("sha256:" + "0" * 64)
    with pytest.raises(ValueError, match="malformed"):
        store.get("sha256:nothex")


@pytest.mark.parametrize(("setting", "expected"), [("db", DbBlobStore), ("files", FileBlobStore)])
def test_blob_store_setting(db_url, tmp_path, setting, expected):
    settings = Settings(db_url=db_url, blob_dir=tmp_path / "blobs", blob_store=setting)
    try:
        repo = repositories.open_repository(settings)
        assert isinstance(repo._blobs, expected)
    finally:
        repositories.close_all()


def test_auto_uses_files_for_sqlite_and_the_database_otherwise(db_url, tmp_path):
    settings = Settings(db_url=db_url, blob_dir=tmp_path / "blobs", inline_payload_limit=64)
    try:
        repo = repositories.open_repository(settings)
        sqlite = db_url.startswith("sqlite")
        assert isinstance(repo._blobs, FileBlobStore if sqlite else DbBlobStore)
        block = run(name="big", sink=repo_sink(repo))
        with block, span("s") as s:
            s.set_output("x" * 1000)
        assert block.record is not None
        [stored] = repo.get_spans(block.record.run_id)
        assert stored.output == "x" * 1000
        assert (tmp_path / "blobs").exists() is sqlite
    finally:
        repositories.close_all()


def repo_sink(repo):
    from agenteval.store.sink import StoreSink

    return StoreSink(repo)
