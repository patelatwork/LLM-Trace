"""Convert arbitrary Python values into JSON-compatible trees."""

from __future__ import annotations

import base64
import dataclasses
import json
import math
from collections.abc import Mapping
from datetime import date, datetime, time, timedelta
from decimal import Decimal
from enum import Enum
from pathlib import PurePath
from typing import Any
from uuid import UUID

from pydantic import BaseModel

from agenteval.tracing.schema import JSONValue

MAX_DEPTH = 64


class NotSerializableError(TypeError):
    """Raised in strict mode when a value has no faithful JSON representation."""


def to_jsonable(value: Any, *, strict: bool = False) -> JSONValue:
    """Return a JSON-compatible copy of ``value``.

    Non-strict mode never raises: unknown objects become ``{"$repr": ...}``. Strict mode
    raises :class:`NotSerializableError` instead, because a ``repr`` (which may embed a
    memory address) must never feed a hash.
    """
    return _convert(value, strict, 0)


def _convert(value: Any, strict: bool, depth: int) -> JSONValue:
    if depth > MAX_DEPTH:
        if strict:
            raise NotSerializableError(f"nesting deeper than {MAX_DEPTH}")
        return {"$truncated": True}
    if isinstance(value, Enum):  # before str/int: StrEnum and IntEnum subclass them
        return _convert(value.value, strict, depth + 1)
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else repr(value)  # 'nan', 'inf', '-inf'
    if isinstance(value, BaseModel):
        return _convert(value.model_dump(mode="json"), strict, depth + 1)
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return {
            f.name: _convert(getattr(value, f.name), strict, depth + 1)
            for f in dataclasses.fields(value)
        }
    if isinstance(value, Mapping):
        return {_key(k, strict): _convert(v, strict, depth + 1) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_convert(v, strict, depth + 1) for v in value]
    if isinstance(value, (set, frozenset)):
        items = [_convert(v, strict, depth + 1) for v in value]
        return sorted(items, key=lambda v: json.dumps(v, sort_keys=True))
    if isinstance(value, (bytes, bytearray)):
        return {"$bytes": base64.b64encode(bytes(value)).decode("ascii")}
    if isinstance(value, (datetime, date, time)):
        return value.isoformat()
    if isinstance(value, timedelta):
        return value.total_seconds()
    if isinstance(value, (UUID, Decimal)):
        return str(value)
    if isinstance(value, PurePath):
        return value.as_posix()
    if strict:
        raise NotSerializableError(f"cannot serialize {type(value).__qualname__}")
    return {"$repr": _safe_repr(value)}


def _key(key: Any, strict: bool) -> str:
    if isinstance(key, str):
        return key
    if isinstance(key, Enum):
        key = key.value
    if isinstance(key, (int, float, bool, UUID)) or key is None:
        return str(key)
    if strict:
        raise NotSerializableError(f"unsupported mapping key type {type(key).__qualname__}")
    return _safe_repr(key)


def _safe_repr(value: Any) -> str:
    try:
        return repr(value)[:1000]
    except Exception:  # a broken __repr__ must not break tracing
        return f"<unreprable {type(value).__qualname__}>"
