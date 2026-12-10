from __future__ import annotations

import pytest

from agenteval.store.blobs import BlobNotFoundError, FileBlobStore


def test_put_get_roundtrip_and_dedup(tmp_path):
    store = FileBlobStore(tmp_path)
    ref = store.put(b"hello")
    assert ref == "sha256:2cf24dba5fb0a30e26e83b2ac5b9e29e1b161e5c1fa7425e73043362938b9824"
    assert store.put(b"hello") == ref
    assert store.get(ref) == b"hello"
    assert len([p for p in tmp_path.rglob("*") if p.is_file()]) == 1


def test_missing_blob(tmp_path):
    with pytest.raises(BlobNotFoundError):
        FileBlobStore(tmp_path).get("sha256:" + "0" * 64)


@pytest.mark.parametrize("ref", ["md5:abc", "sha256:../../etc/passwd", "sha256:" + "z" * 64])
def test_malformed_refs_are_rejected(tmp_path, ref):
    with pytest.raises(ValueError, match="blob reference"):
        FileBlobStore(tmp_path).get(ref)
