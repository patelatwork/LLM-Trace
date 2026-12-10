"""Find :class:`Eval` definitions in a Python file, a directory, or ``module:attr``."""

from __future__ import annotations

import hashlib
import importlib
import importlib.util
import sys
from collections.abc import Callable
from pathlib import Path
from types import ModuleType
from typing import Any, cast

from agenteval.evals.runner import Eval


class DiscoveryError(LookupError):
    pass


def discover(target: str) -> list[Eval]:
    """Every :class:`Eval` in ``target``, in definition order.

    ``target`` is a ``.py`` file, a directory (searched for ``eval_*.py`` and
    ``*_eval.py``), or ``package.module[:name]``.
    """
    path = Path(target)
    if path.is_dir():
        files = sorted({*path.rglob("eval_*.py"), *path.rglob("*_eval.py")})
        if not files:
            raise DiscoveryError(f"no eval_*.py or *_eval.py files under {path}")
        found = [_tag(e, f) for f in files for e in _evals_in(_load_file(f))]
    elif path.suffix == ".py" or path.is_file():
        if not path.is_file():
            raise DiscoveryError(f"file not found: {path}")
        found = [_tag(e, path) for e in _evals_in(_load_file(path))]
    else:
        module_name, _, attr = target.partition(":")
        try:
            module = importlib.import_module(module_name)
        except ImportError as exc:
            raise DiscoveryError(f"cannot import {module_name!r}: {exc}") from exc
        if attr:
            obj = getattr(module, attr, None)
            if not isinstance(obj, Eval):
                raise DiscoveryError(f"{target} is not an agenteval.Eval")
            return [obj]
        found = _evals_in(module)
    if not found:
        raise DiscoveryError(f"no agenteval.Eval objects defined in {target}")
    return found


def _tag(ev: Eval, path: Path) -> Eval:
    if ev.source is None:
        ev.source = str(path.resolve())
    return ev


def load_callable(ref: str) -> Callable[..., Any]:
    """``file.py:name`` or ``module:name``; an :class:`Eval` resolves to its agent."""
    target, sep, attr = ref.rpartition(":")
    if not sep or not target or not attr:
        raise DiscoveryError(f"expected file.py:name or module:name, got {ref!r}")
    if target.endswith(".py"):
        path = Path(target)
        if not path.is_file():
            raise DiscoveryError(f"file not found: {path}")
        module = _load_file(path)
    else:
        try:
            module = importlib.import_module(target)
        except ImportError as exc:
            raise DiscoveryError(f"cannot import {target!r}: {exc}") from exc
    obj = getattr(module, attr, None)
    if isinstance(obj, Eval):
        return obj.agent
    if not callable(obj):
        raise DiscoveryError(f"{ref} is not a function or agenteval.Eval")
    return cast("Callable[..., Any]", obj)


def agent_for_experiment(source: str, eval_name: str) -> Callable[..., Any]:
    """Re-load the eval file an experiment ran from and return that eval's agent."""
    if not Path(source).is_file():
        raise DiscoveryError(f"the eval file {source} no longer exists; pass --agent")
    for ev in discover(source):
        if ev.name == eval_name:
            return ev.agent
    raise DiscoveryError(f"{source} no longer defines an eval named {eval_name!r}; pass --agent")


def _evals_in(module: ModuleType) -> list[Eval]:
    seen: set[int] = set()
    found = []
    for value in vars(module).values():
        if isinstance(value, Eval) and id(value) not in seen:
            seen.add(id(value))
            found.append(value)
    return found


def _load_file(path: Path) -> ModuleType:
    path = path.resolve()
    digest = hashlib.sha1(str(path).encode()).hexdigest()[:8]
    name = f"agenteval_user_{path.stem}_{digest}"
    if name in sys.modules:
        return sys.modules[name]
    # Let the eval file import its neighbours (``from my_agent import answer``).
    for entry in (str(path.parent), str(Path.cwd())):
        if entry not in sys.path:
            sys.path.insert(0, entry)
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise DiscoveryError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    try:
        spec.loader.exec_module(module)
    except BaseException:
        del sys.modules[name]
        raise
    return module
