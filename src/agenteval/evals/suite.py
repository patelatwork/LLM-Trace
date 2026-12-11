"""Eval datasets: a :class:`Suite` is a named, versioned, hashed list of :class:`Task`.

Task ids are stable across runs (taken from the data, or derived from a hash of the
input), so results from two experiments on the same suite can be paired task by task.
"""

from __future__ import annotations

import csv
import hashlib
import json
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any
from uuid import NAMESPACE_URL, UUID, uuid5

from pydantic import BaseModel, Field

from agenteval.tracing.hashing import canonical_json
from agenteval.tracing.serialize import to_jsonable

if TYPE_CHECKING:
    from agenteval.config import Settings

ID_KEYS = ("id", "task_id", "external_id")
INPUT_KEYS = ("input", "inputs", "question", "prompt", "query")
EXPECTED_KEYS = ("expected", "expected_output", "answer", "target", "reference", "output")
_SUITE_NAMESPACE = uuid5(NAMESPACE_URL, "https://agenteval.dev/suite")
# ``data="dataset:support"`` (or ``dataset:support@<version>``) loads a dataset stored in
# the database, e.g. one imported in the web UI or with `agenteval datasets import`.
DATASET_PREFIX = "dataset:"
FORMATS = ("jsonl", "json", "csv")


class SuiteFormatError(ValueError):
    """A dataset file or record could not be turned into tasks."""


class Task(BaseModel):
    """One eval case: what the agent receives and, optionally, what it should produce."""

    id: str
    input: Any
    expected: Any = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class Suite(BaseModel):
    name: str
    tasks: list[Task]
    version: str | None = None
    description: str | None = None

    def __init__(self, **data: Any) -> None:
        super().__init__(**data)
        # Checked here, not in a validator, so callers get SuiteFormatError itself.
        seen: set[str] = set()
        for task in self.tasks:
            if task.id in seen:
                raise SuiteFormatError(f"suite {self.name!r} has duplicate task id {task.id!r}")
            seen.add(task.id)

    @property
    def suite_hash(self) -> str:
        """Hash over every task's id, input and expected value (order-independent)."""
        digest = hashlib.sha256()
        for task in sorted(self.tasks, key=lambda t: t.id):
            digest.update(canonical_json([task.id, task.input, task.expected]))
            digest.update(b"\n")
        return "sha256:" + digest.hexdigest()

    @property
    def resolved_version(self) -> str:
        return self.version or self.suite_hash.removeprefix("sha256:")[:12]

    @property
    def suite_id(self) -> UUID:
        return uuid5(_SUITE_NAMESPACE, f"{self.name}\x00{self.suite_hash}")

    def task_uuid(self, task: Task) -> UUID:
        return uuid5(self.suite_id, task.id)

    def __len__(self) -> int:
        return len(self.tasks)

    def subset(self, limit: int | None = None, ids: Iterable[str] | None = None) -> Suite:
        """A suite with only some tasks. It hashes differently, as it should."""
        tasks = self.tasks
        if ids is not None:
            wanted = set(ids)
            tasks = [t for t in tasks if t.id in wanted]
        if limit is not None:
            tasks = tasks[:limit]
        if tasks is self.tasks:
            return self
        return Suite(name=self.name, tasks=list(tasks), description=self.description)

    # -- constructors ------------------------------------------------------------------

    @classmethod
    def from_records(
        cls,
        records: Iterable[Any],
        *,
        name: str,
        version: str | None = None,
        description: str | None = None,
        input_key: str | None = None,
        expected_key: str | None = None,
        id_key: str | None = None,
    ) -> Suite:
        """Build a suite from dicts (or :class:`Task` objects, or bare inputs).

        A dict with an ``input`` key (or ``question``/``prompt``/``query``) uses that as the
        task input and ``expected`` (or ``answer``/``target``/...) as the expected value;
        every other key goes to ``metadata``. A dict with none of those keys is the input
        itself. Pass ``input_key``/``expected_key``/``id_key`` to choose explicitly.
        """
        tasks = [
            _to_task(r, i, input_key=input_key, expected_key=expected_key, id_key=id_key)
            for i, r in enumerate(records)
        ]
        return cls(name=name, tasks=tasks, version=version, description=description)

    @classmethod
    def from_file(
        cls,
        path: str | Path,
        *,
        name: str | None = None,
        version: str | None = None,
        input_key: str | None = None,
        expected_key: str | None = None,
        id_key: str | None = None,
    ) -> Suite:
        """Load ``.jsonl``, ``.json`` (a list, or ``{"tasks": [...]}``) or ``.csv``."""
        path = Path(path)
        return cls.from_parsed(
            _read_records(path),
            name=name,
            default_name=path.stem,
            version=version,
            input_key=input_key,
            expected_key=expected_key,
            id_key=id_key,
        )

    @classmethod
    def from_parsed(
        cls,
        records: Any,
        *,
        name: str | None = None,
        default_name: str = "dataset",
        version: str | None = None,
        description: str | None = None,
        input_key: str | None = None,
        expected_key: str | None = None,
        id_key: str | None = None,
    ) -> Suite:
        """Build a suite from :func:`parse_records` output. A JSON object's own ``name``,
        ``version`` and ``description`` apply where the arguments leave them out."""
        if isinstance(records, Mapping):
            name = name or records.get("name")
            version = version or records.get("version")
            description = description or records.get("description")
            records = records.get("tasks", [])
        return cls.from_records(
            records,
            name=name or default_name,
            version=version,
            description=description,
            input_key=input_key,
            expected_key=expected_key,
            id_key=id_key,
        )


def load_suite(
    data: Suite | str | Path | Iterable[Any], *, name: str, settings: Settings | None = None
) -> Suite:
    """Coerce whatever an :class:`~agenteval.evals.Eval` was given into a suite."""
    if isinstance(data, Suite):
        return data
    if isinstance(data, str) and data.startswith(DATASET_PREFIX):
        return load_dataset(data.removeprefix(DATASET_PREFIX), settings=settings)
    if isinstance(data, (str, Path)):
        return Suite.from_file(data)
    return Suite.from_records(data, name=name)


def load_dataset(ref: str, *, settings: Settings | None = None) -> Suite:
    """Load a stored dataset: ``"name"`` (its newest version) or ``"name@version"``."""
    from agenteval.store.evals import open_eval_repository

    name, _, version = ref.partition("@")
    if not name:
        raise SuiteFormatError("a dataset reference needs a name: 'dataset:<name>[@<version>]'")
    return open_eval_repository(settings).load_dataset(name, version or None)


def parse_records(text: str, fmt: str, *, source: str = "<data>") -> Any:
    """Parse dataset text in one of :data:`FORMATS` into records (or a ``{"tasks": ...}``
    mapping, for JSON)."""
    text = text.removeprefix("\ufeff")
    if fmt == "jsonl":
        records = []
        for lineno, line in enumerate(text.splitlines(), 1):
            if not line.strip():
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise SuiteFormatError(f"{source}:{lineno}: invalid JSON: {exc.msg}") from None
        return records
    if fmt == "json":
        try:
            data = json.loads(text)
        except json.JSONDecodeError as exc:
            raise SuiteFormatError(f"{source}: invalid JSON: {exc}") from None
        if not isinstance(data, (list, dict)):
            raise SuiteFormatError(f"{source}: expected a list of tasks or an object with 'tasks'")
        return data
    if fmt == "csv":
        return list(csv.DictReader(text.splitlines()))
    raise SuiteFormatError(f"unsupported dataset format {fmt!r}; use .jsonl, .json or .csv")


def format_of(filename: str) -> str:
    """The dataset format a file name implies (``.jsonl``, ``.json`` or ``.csv``)."""
    suffix = Path(filename).suffix.lower().lstrip(".")
    if suffix not in FORMATS:
        raise SuiteFormatError(
            f"unsupported dataset format {('.' + suffix) if suffix else filename!r}; "
            "use .jsonl, .json or .csv"
        )
    return suffix


def _read_records(path: Path) -> Any:
    if not path.is_file():
        raise SuiteFormatError(f"dataset file not found: {path}")
    fmt = format_of(path.name)
    return parse_records(path.read_text(encoding="utf-8-sig"), fmt, source=str(path))


def _to_task(
    record: Any,
    index: int,
    *,
    input_key: str | None,
    expected_key: str | None,
    id_key: str | None,
) -> Task:
    if isinstance(record, Task):
        return record
    if not isinstance(record, Mapping):
        value = to_jsonable(record)
        return Task(id=_derived_id(value, None), input=value)
    record = dict(record)
    task_id = _pop_first(record, (id_key,) if id_key else ID_KEYS)
    if input_key is not None:
        if input_key not in record:
            raise SuiteFormatError(f"task #{index} has no {input_key!r} key")
        task_input = record.pop(input_key)
    else:
        found = [k for k in INPUT_KEYS if k in record]
        task_input = record.pop(found[0]) if found else None
    expected = _pop_first(record, (expected_key,) if expected_key else EXPECTED_KEYS)
    metadata = record.pop("metadata", None)
    if task_input is None:  # no designated input key: the rest of the record is the input
        task_input, record = record, {}
    meta = {**(metadata if isinstance(metadata, Mapping) else {}), **record}
    task_input = to_jsonable(task_input)
    expected = to_jsonable(expected)
    resolved_id = str(task_id) if task_id is not None else _derived_id(task_input, expected)
    return Task(id=resolved_id, input=task_input, expected=expected, metadata=to_jsonable(meta))


def _pop_first(record: dict[str, Any], keys: Iterable[str | None]) -> Any:
    for key in keys:
        if key is not None and key in record:
            return record.pop(key)
    return None


def _derived_id(task_input: Any, expected: Any) -> str:
    return hashlib.sha256(canonical_json([task_input, expected])).hexdigest()[:12]
