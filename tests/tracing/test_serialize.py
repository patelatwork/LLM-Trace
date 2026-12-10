from __future__ import annotations

import dataclasses
import enum
import math
from datetime import UTC, datetime
from pathlib import PurePosixPath
from uuid import UUID

import pytest
from pydantic import BaseModel

from agenteval.tracing.serialize import NotSerializableError, to_jsonable


class Color(enum.StrEnum):
    RED = "red"


class Level(enum.IntEnum):
    HIGH = 3


class Model(BaseModel):
    name: str
    tags: list[str]


@dataclasses.dataclass
class Point:
    x: int
    color: Color


class Opaque:
    def __repr__(self) -> str:
        return "Opaque()"


def test_converts_common_types():
    value = {
        "model": Model(name="m", tags=["a"]),
        "point": Point(1, Color.RED),
        "level": Level.HIGH,
        "when": datetime(2026, 1, 2, 3, 4, 5, tzinfo=UTC),
        "id": UUID(int=1),
        "path": PurePosixPath("a/b"),
        "bytes": b"\x00\x01",
        "tuple": (1, 2),
        3: "int key",
    }
    assert to_jsonable(value) == {
        "model": {"name": "m", "tags": ["a"]},
        "point": {"x": 1, "color": "red"},
        "level": 3,
        "when": "2026-01-02T03:04:05+00:00",
        "id": "00000000-0000-0000-0000-000000000001",
        "path": "a/b",
        "bytes": {"$bytes": "AAE="},
        "tuple": [1, 2],
        "3": "int key",
    }


def test_sets_are_sorted_deterministically():
    assert to_jsonable({"b", "a", "c"}) == ["a", "b", "c"]


def test_non_finite_floats_become_strings():
    assert to_jsonable([math.nan, math.inf, -math.inf]) == ["nan", "inf", "-inf"]


def test_unknown_objects_fall_back_to_repr_in_lenient_mode():
    assert to_jsonable({"x": Opaque()}) == {"x": {"$repr": "Opaque()"}}


def test_strict_mode_rejects_unknown_objects():
    with pytest.raises(NotSerializableError):
        to_jsonable({"x": Opaque()}, strict=True)


def test_deep_nesting_is_truncated_or_rejected():
    value: list[object] = []
    for _ in range(100):
        value = [value]
    assert "$truncated" in str(to_jsonable(value))
    with pytest.raises(NotSerializableError):
        to_jsonable(value, strict=True)
