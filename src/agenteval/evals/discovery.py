"""Find :class:`Eval` definitions in a Python file, a directory, or ``module:attr``."""

from __future__ import annotations

import hashlib
import importlib
import importlib.util
import sys
from pathlib import Path
from types import ModuleType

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
        found = [e for f in files for e in _evals_in(_load_file(f))]
    elif path.suffix == ".py" or path.is_file():
        if not path.is_file():
            raise DiscoveryError(f"file not found: {path}")
        found = _evals_in(_load_file(path))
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
