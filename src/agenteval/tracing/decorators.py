"""``@trace`` and ``@tool`` decorators for sync and async functions."""

from __future__ import annotations

import functools
import inspect
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass, field
from typing import Any, ParamSpec, TypeVar, cast, overload

from agenteval.tracing import semconv
from agenteval.tracing.context import ActiveSpan, span
from agenteval.tracing.hashing import input_hash
from agenteval.tracing.schema import SpanKind, ToolPolicy
from agenteval.tracing.serialize import NotSerializableError

P = ParamSpec("P")
R = TypeVar("R")

TOOL_SPEC_ATTR = "__agenteval_tool__"
_SKIPPED_PARAMS = frozenset({"self", "cls"})


@dataclass(frozen=True)
class ToolSpec:
    """What replay needs to know about a tool, attached to the decorated function."""

    name: str
    policy: ToolPolicy
    hash_exclude: tuple[str, ...] = ()


@dataclass(frozen=True)
class _Options:
    name: str
    kind: SpanKind
    capture_input: bool = True
    capture_output: bool = True
    hash_input: bool = False
    hash_exclude: tuple[str, ...] = ()
    attributes: dict[str, Any] = field(default_factory=dict)


@overload
def trace(func: Callable[P, R], /) -> Callable[P, R]: ...


@overload
def trace(
    name: str | None = None,
    /,
    *,
    kind: SpanKind = SpanKind.AGENT_STEP,
    capture_input: bool = True,
    capture_output: bool = True,
) -> Callable[[Callable[P, R]], Callable[P, R]]: ...


def trace(
    func_or_name: Callable[P, R] | str | None = None,
    /,
    *,
    kind: SpanKind = SpanKind.AGENT_STEP,
    capture_input: bool = True,
    capture_output: bool = True,
) -> Callable[P, R] | Callable[[Callable[P, R]], Callable[P, R]]:
    """Record each call of the decorated function as a span.

    Usable bare (``@trace``) or configured (``@trace("plan", kind=SpanKind.CHAIN)``).
    """

    def decorate(func: Callable[P, R]) -> Callable[P, R]:
        name = func_or_name if isinstance(func_or_name, str) else func.__qualname__
        return _wrap(
            func,
            _Options(
                name=name,
                kind=kind,
                capture_input=capture_input,
                capture_output=capture_output,
            ),
        )

    if callable(func_or_name):
        return decorate(func_or_name)
    return decorate


def tool(
    name: str | None = None,
    /,
    *,
    policy: ToolPolicy,
    hash_exclude: Sequence[str] = (),
    capture_output: bool = True,
) -> Callable[[Callable[P, R]], Callable[P, R]]:
    """Record calls as ``tool`` spans keyed by a canonical hash of the bound arguments.

    ``policy`` is required: replay must know whether a call it has no recording for is
    safe to run live. ``hash_exclude`` names argument paths (``"request_id"``,
    ``"options.trace_id"``) that vary between runs without changing the call's meaning.
    """

    def decorate(func: Callable[P, R]) -> Callable[P, R]:
        spec = ToolSpec(name or func.__name__, policy, tuple(hash_exclude))
        wrapper = _wrap(
            func,
            _Options(
                name=spec.name,
                kind=SpanKind.TOOL,
                capture_output=capture_output,
                hash_input=True,
                hash_exclude=spec.hash_exclude,
                attributes={
                    semconv.GEN_AI_OPERATION_NAME: semconv.OP_EXECUTE_TOOL,
                    semconv.GEN_AI_TOOL_NAME: spec.name,
                    semconv.AGENTEVAL_TOOL_POLICY: spec.policy.value,
                },
            ),
        )
        setattr(wrapper, TOOL_SPEC_ATTR, spec)
        return wrapper

    return decorate


def get_tool_spec(func: Callable[..., Any]) -> ToolSpec | None:
    spec = getattr(func, TOOL_SPEC_ATTR, None)
    return spec if isinstance(spec, ToolSpec) else None


def _wrap(func: Callable[P, R], opts: _Options) -> Callable[P, R]:
    if inspect.isgeneratorfunction(func) or inspect.isasyncgenfunction(func):
        raise TypeError(f"agenteval cannot trace generator function {func.__qualname__!r}")
    signature = inspect.signature(func)

    if inspect.iscoroutinefunction(func):
        async_func = cast("Callable[P, Awaitable[Any]]", func)

        @functools.wraps(func)
        async def async_wrapper(*args: P.args, **kwargs: P.kwargs) -> Any:
            with span(opts.name, opts.kind, **opts.attributes) as active:
                _on_start(active, signature, args, kwargs, opts)
                result = await async_func(*args, **kwargs)
                if opts.capture_output:
                    active.set_output(result)
                return result

        return cast("Callable[P, R]", async_wrapper)

    @functools.wraps(func)
    def wrapper(*args: P.args, **kwargs: P.kwargs) -> R:
        with span(opts.name, opts.kind, **opts.attributes) as active:
            _on_start(active, signature, args, kwargs, opts)
            result = func(*args, **kwargs)
            if opts.capture_output:
                active.set_output(result)
            return result

    return wrapper


def _on_start(
    active: ActiveSpan,
    signature: inspect.Signature,
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
    opts: _Options,
) -> None:
    if not (opts.capture_input or opts.hash_input):
        return
    try:
        bound = signature.bind(*args, **kwargs)
    except TypeError:
        return  # the call itself will raise the real error
    bound.apply_defaults()
    arguments = {k: v for k, v in bound.arguments.items() if k not in _SKIPPED_PARAMS}
    if opts.capture_input:
        active.set_input(arguments)
    if opts.hash_input:
        try:
            active.input_hash = input_hash(arguments, exclude=opts.hash_exclude)
        except NotSerializableError as exc:
            active.add_event(semconv.AGENTEVAL_HASH_ERROR_EVENT, reason=str(exc))
