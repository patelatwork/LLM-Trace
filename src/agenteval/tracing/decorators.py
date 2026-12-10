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
from agenteval.tracing.mutation import FaultAction, MutationError, empty_like, fault_for
from agenteval.tracing.replay import RecordedError, current_session, mark_span, restore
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
    replayable: bool = False
    policy: ToolPolicy | None = None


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
    replayable: bool | None = None,
) -> Callable[[Callable[P, R]], Callable[P, R]]: ...


def trace(
    func_or_name: Callable[P, R] | str | None = None,
    /,
    *,
    kind: SpanKind = SpanKind.AGENT_STEP,
    capture_input: bool = True,
    capture_output: bool = True,
    replayable: bool | None = None,
) -> Callable[P, R] | Callable[[Callable[P, R]], Callable[P, R]]:
    """Record each call of the decorated function as a span.

    Usable bare (``@trace``) or configured (``@trace("plan", kind=SpanKind.CHAIN)``).
    ``kind=SpanKind.LLM`` functions are *replayable* by default: their inputs are hashed
    so ``frozen-all`` replay can serve their recorded outputs. Wrap your model call in
    one to make it replayable.
    """
    is_replayable = kind is SpanKind.LLM if replayable is None else replayable
    if is_replayable and kind not in (SpanKind.LLM, SpanKind.TOOL):
        raise ValueError("only LLM and tool spans can be replayable")

    def decorate(func: Callable[P, R]) -> Callable[P, R]:
        name = func_or_name if isinstance(func_or_name, str) else func.__qualname__
        return _wrap(
            func,
            _Options(
                name=name,
                kind=kind,
                capture_input=capture_input,
                capture_output=capture_output,
                hash_input=is_replayable,
                replayable=is_replayable,
            ),
        )

    if callable(func_or_name):
        return decorate(func_or_name)
    return decorate


def tool(
    name: str | None = None,
    /,
    *,
    policy: ToolPolicy | str,
    hash_exclude: Sequence[str] = (),
    capture_output: bool = True,
) -> Callable[[Callable[P, R]], Callable[P, R]]:
    """Record calls as ``tool`` spans keyed by a canonical hash of the bound arguments.

    ``policy`` is required: replay must know whether a call it has no recording for is
    safe to run live (``"read_only"`` or ``"side_effecting"``). ``hash_exclude`` names
    argument paths (``"request_id"``, ``"options.trace_id"``) that vary between runs
    without changing the call's meaning.
    """

    try:
        resolved = ToolPolicy(policy)
    except ValueError:
        choices = ", ".join(repr(p.value) for p in ToolPolicy)
        raise ValueError(f"tool policy must be one of {choices}, got {policy!r}") from None

    def decorate(func: Callable[P, R]) -> Callable[P, R]:
        spec = ToolSpec(name or func.__name__, resolved, tuple(hash_exclude))
        wrapper = _wrap(
            func,
            _Options(
                name=spec.name,
                kind=SpanKind.TOOL,
                capture_output=capture_output,
                hash_input=True,
                hash_exclude=spec.hash_exclude,
                replayable=True,
                policy=spec.policy,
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
                served = _from_recording(active, opts, func)
                faulty = _inject_fault(active, opts)
                if served is not _LIVE:
                    result = served
                else:
                    result = await async_func(*args, **kwargs)
                return _finish(active, opts, result, live=served is _LIVE, faulty=faulty)

        return cast("Callable[P, R]", async_wrapper)

    @functools.wraps(func)
    def wrapper(*args: P.args, **kwargs: P.kwargs) -> R:
        with span(opts.name, opts.kind, **opts.attributes) as active:
            _on_start(active, signature, args, kwargs, opts)
            served = _from_recording(active, opts, func)
            faulty = _inject_fault(active, opts)
            result = served if served is not _LIVE else func(*args, **kwargs)
            return cast("R", _finish(active, opts, result, live=served is _LIVE, faulty=faulty))

    return wrapper


def _on_start(
    active: ActiveSpan,
    signature: inspect.Signature,
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
    opts: _Options,
) -> None:
    if not opts.capture_output:
        active.set_attribute(semconv.AGENTEVAL_OUTPUT_CAPTURED, False)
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


_LIVE: Any = object()


def _inject_fault(active: ActiveSpan, opts: _Options) -> bool:
    """Under mutation testing, fail this call or mark it to return empty."""
    found = fault_for(opts.kind, opts.name)
    if found is None:
        return False
    injection, fault = found
    injection.hit()
    active.set_attribute(semconv.AGENTEVAL_MUTATION, injection.name)
    if fault.action is FaultAction.ERROR:
        raise MutationError(f"{opts.name} failed (injected by mutant {injection.name!r})")
    return True


def _finish(active: ActiveSpan, opts: _Options, result: Any, *, live: bool, faulty: bool) -> Any:
    if faulty:
        result = empty_like(result)
        active.set_output(result)
    elif live and opts.capture_output:
        active.set_output(result)
    return result


def _from_recording(active: ActiveSpan, opts: _Options, func: Callable[..., Any]) -> Any:
    """Under replay, the recorded result for this call, or ``_LIVE`` to execute it."""
    if not opts.replayable:
        return _LIVE
    session = current_session()
    if session is None:
        return _LIVE
    position, served = session.lookup(opts.kind, opts.name, active.input_hash, opts.policy)
    mark_span(active, position, served)
    if served is None:
        return _LIVE
    if served.error is not None:
        raise RecordedError(served.error)
    active.set_output(served.output)
    return restore(served.output, func)
