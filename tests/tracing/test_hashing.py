from __future__ import annotations

import json
import random

from hypothesis import given
from hypothesis import strategies as st

from agenteval.tracing.hashing import canonical_json, canonicalize, input_hash

json_scalars = (
    st.none()
    | st.booleans()
    | st.integers(min_value=-(2**53), max_value=2**53)
    | st.floats(allow_nan=False, allow_infinity=False)
    | st.text(max_size=20)
)
json_values = st.recursive(
    json_scalars,
    lambda children: (
        st.lists(children, max_size=5) | st.dictionaries(st.text(max_size=8), children, max_size=5)
    ),
    max_leaves=30,
)


def _shuffle_keys(value: object, rng: random.Random) -> object:
    if isinstance(value, dict):
        items = list(value.items())
        rng.shuffle(items)
        return {k: _shuffle_keys(v, rng) for k, v in items}
    if isinstance(value, list):
        return [_shuffle_keys(v, rng) for v in value]
    return value


@given(json_values, st.randoms(use_true_random=False))
def test_hash_ignores_key_order(value, rng):
    assert input_hash(value) == input_hash(_shuffle_keys(value, rng))


@given(json_values)
def test_canonicalization_is_idempotent(value):
    once = canonicalize(value)
    assert canonicalize(once) == once
    assert canonical_json(once) == canonical_json(value)


@given(json_values)
def test_canonical_json_is_valid_compact_json(value):
    encoded = canonical_json(value)
    assert json.loads(encoded) == canonicalize(value)


@given(st.dictionaries(st.text(max_size=8), json_values, max_size=5), json_values, json_values)
def test_excluded_key_never_affects_hash(base, first, second):
    a = {**base, "request_id": first}
    b = {**base, "request_id": second}
    assert input_hash(a, exclude=["request_id"]) == input_hash(b, exclude=["request_id"])


def test_non_excluded_change_changes_hash():
    assert input_hash({"sql": "SELECT 1"}) != input_hash({"sql": "SELECT 2"})


def test_nested_and_wildcard_exclusion_through_lists():
    a = {"messages": [{"id": "x", "text": "hi"}], "headers": {"date": "1", "trace": "2"}}
    b = {"messages": [{"id": "y", "text": "hi"}], "headers": {"date": "9", "trace": "8"}}
    exclude = ["messages.id", "headers.*"]
    assert canonicalize(a, exclude=exclude) == {"messages": [{"text": "hi"}], "headers": {}}
    assert input_hash(a, exclude=exclude) == input_hash(b, exclude=exclude)


def test_representation_noise_is_removed():
    assert input_hash({"n": 1.0}) == input_hash({"n": 1})
    assert input_hash({"n": -0.0}) == input_hash({"n": 0})
    nfd, nfc = "e" + chr(0x301), chr(0xE9)
    assert input_hash({"s": nfd}) == input_hash({"s": nfc})
    assert input_hash((1, 2)) == input_hash([1, 2])


def test_uuid_lookalike_values_are_not_stripped():
    sql = "SELECT * FROM t WHERE id = '123e4567-e89b-12d3-a456-426614174000'"
    assert "123e4567" in canonical_json({"sql": sql}).decode()


def test_reference_value():
    # Pinned so any change to canonicalization is a deliberate, visible decision:
    # it invalidates every recorded input_hash.
    value = {"b": [1, 2.0, "x"], "a": {"z": None, "y": True}}
    assert canonical_json(value) == b'{"a":{"y":true,"z":null},"b":[1,2,"x"]}'
    assert input_hash(value) == (
        "sha256:8b825dda1b539cdb9aeac80f9af1d5c2bf01f3ea7c38276c04fcd93cb454cf31"
    )
