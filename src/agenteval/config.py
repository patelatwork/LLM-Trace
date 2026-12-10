"""Runtime settings, read from ``AGENTEVAL_*`` environment variables."""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

from pydantic import BaseModel, Field

DEFAULT_HOME = Path(".agenteval")


class Settings(BaseModel):
    db_url: str = Field(default=f"sqlite:///{(DEFAULT_HOME / 'agenteval.db').as_posix()}")
    blob_dir: Path = DEFAULT_HOME / "blobs"
    # Span payloads whose JSON encoding exceeds this many bytes go to the blob store.
    inline_payload_limit: int = 16_384

    @classmethod
    def from_env(cls) -> Settings:
        values: dict[str, object] = {}
        if url := os.environ.get("AGENTEVAL_DB_URL"):
            values["db_url"] = url
        if blob_dir := os.environ.get("AGENTEVAL_BLOB_DIR"):
            values["blob_dir"] = Path(blob_dir)
        if limit := os.environ.get("AGENTEVAL_INLINE_PAYLOAD_LIMIT"):
            values["inline_payload_limit"] = int(limit)
        return cls.model_validate(values)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings.from_env()
