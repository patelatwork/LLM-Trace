"""Canonical JSON encoding and input hashing used to key recorded tool calls.

Canonicalization is deliberately conservative: it only removes representation noise
(key order, unicode normalization form, ``1`` vs ``1.0``, ``-0.0``). Volatile fields such
as request ids or timestamps are *not* guessed by pattern; each tool declares them via
``hash_exclude`` so a SQL literal that happens to look like a UUID is never stripped.
"""

from __future__ import annotations

import hashlib
import json
import unicodedata
from collections.abc import Collection
from typing import Any

from agenteval.tracing.schema import JSONValue
from agenteval.tracing.serialize import to_jsonable

WILDCARD = "*"


def canonicalize(value: Any, *, exclude: Collection[str] = ()) -> JSONValue:
    """Return the canonical JSON tree for ``value``.

    ``exclude`` holds dotted key paths (``"request_id"``, ``"messages.id"``,
    ``"headers.*"``). List elements are traversed transparently, so ``"messages.id"``
    drops ``id`` from every element of ``messages``.
    """
    paths = [tuple(p.split(".")) for p in exclude]
    return _normalize(to_jsonable(value, strict=True), paths)


def canonical_json(value: Any, *, exclude: Collection[str] = ()) -> bytes:
    return json.dumps(
        canonicalize(value, exclude=exclude),
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")


def input_hash(value: Any, *, exclude: Collection[str] = ()) -> str:
    return "sha256:" + hashlib.sha256(canonical_json(value, exclude=exclude)).hexdigest()


def _normalize(node: JSONValue, paths: list[tuple[str, ...]]) -> JSONValue:
    if isinstance(node, dict):
        out: dict[str, JSONValue] = {}
        for raw_key, child in node.items():
            key = unicodedata.normalize("NFC", raw_key)
            matching = [p for p in paths if p[0] in (key, WILDCARD)]
            if any(len(p) == 1 for p in matching):
                continue
            out[key] = _normalize(child, [p[1:] for p in matching])
        return out
    if isinstance(node, list):
        return [_normalize(child, paths) for child in node]
    if isinstance(node, str):
        return unicodedata.normalize("NFC", node)
    if isinstance(node, float) and not isinstance(node, bool) and node.is_integer():
        return int(node)  # also folds -0.0 into 0
    return node
