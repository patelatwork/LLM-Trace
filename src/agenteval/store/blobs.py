"""Content-addressed blob storage for large span payloads."""

from __future__ import annotations

import hashlib
import os
import tempfile
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Protocol

if TYPE_CHECKING:
    from sqlalchemy.orm import Session, sessionmaker

PREFIX = "sha256:"


class BlobNotFoundError(KeyError):
    pass


class BlobStore(Protocol):
    def put(self, data: bytes) -> str: ...

    def get(self, ref: str) -> bytes: ...


class FileBlobStore:
    """Stores each blob once at ``<root>/<ab>/<cd>/<sha256>``. Writes are atomic."""

    def __init__(self, root: Path) -> None:
        self.root = root

    def put(self, data: bytes) -> str:
        digest = hashlib.sha256(data).hexdigest()
        path = self._path(digest)
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=".tmp-")
            try:
                with os.fdopen(fd, "wb") as fh:
                    fh.write(data)
                os.replace(tmp, path)
            except BaseException:
                Path(tmp).unlink(missing_ok=True)
                raise
        return PREFIX + digest

    def get(self, ref: str) -> bytes:
        try:
            return self._path(_digest(ref)).read_bytes()
        except FileNotFoundError:
            raise BlobNotFoundError(ref) from None

    def _path(self, digest: str) -> Path:
        return self.root / digest[:2] / digest[2:4] / digest


class DbBlobStore:
    """Stores blobs in the ``blobs`` table, so every client of a shared database sees them."""

    def __init__(self, sessions: sessionmaker[Session]) -> None:
        self._sessions = sessions

    def put(self, data: bytes) -> str:
        from sqlalchemy.exc import IntegrityError

        from agenteval.store.models import Blob

        ref = PREFIX + hashlib.sha256(data).hexdigest()
        with self._sessions() as session:
            if session.get(Blob, ref) is not None:
                return ref
            session.add(Blob(ref=ref, data=data, size=len(data), created_at=datetime.now(UTC)))
            try:
                session.commit()
            except IntegrityError:  # stored concurrently by another writer: same bytes
                session.rollback()
        return ref

    def get(self, ref: str) -> bytes:
        from agenteval.store.models import Blob

        _digest(ref)
        with self._sessions() as session:
            row = session.get(Blob, ref)
            if row is None:
                raise BlobNotFoundError(ref)
            return bytes(row.data)


def _digest(ref: str) -> str:
    if not ref.startswith(PREFIX):
        raise ValueError(f"not a blob reference: {ref!r}")
    digest = ref.removeprefix(PREFIX)
    if len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
        raise ValueError(f"malformed blob reference: {ref!r}")
    return digest
