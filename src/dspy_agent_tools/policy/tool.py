"""Signature-preserving adapters for functions and ``dspy.Tool`` objects."""

from __future__ import annotations

import copy
import functools
import inspect
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

from .exceptions import PolicyConfigurationError
from .models import PolicyScope

_MARKER = "__policy_wrapper__"
_NAME = "__policy_name__"


@dataclass(frozen=True)
class ToolPolicy:
    """Resolved policy behavior for one exposed tool name."""

    name: str
    action: str
    input: Callable[[str, Mapping[str, Any], PolicyScope], Mapping[str, Any]]
    resource: Callable[[PolicyScope], str]
    outcome: Callable[[Any], str] | None = None
    on_denied: str = "raise"


def tool_name(target: Any) -> str:
    """Return the name a tool is exposed under."""
    name = getattr(target, "name", None)
    if isinstance(name, str) and name:
        return name
    name = getattr(target, "__name__", None)
    if isinstance(name, str) and name:
        return name
    return type(target).__name__


def is_async_callable(target: Any) -> bool:
    """Return whether *target* is an async function or async callable object."""
    if inspect.iscoroutinefunction(target):
        return True
    return inspect.iscoroutinefunction(type(target).__call__)


def wrap_target(target: Any, policy: Any, spec: ToolPolicy) -> Any:
    """Return a policy-protected replacement without mutating *target*.

    The original function's signature, defaults, annotations, docstring, and
    ``dspy.Tool`` schema stay attached. Wrapping the same object twice with the
    same policy is idempotent; a second, different policy is rejected rather
    than silently stacking enforcement boundaries.
    """
    dspy_tool_class = _dspy_tool_class()
    if dspy_tool_class is not None and isinstance(target, dspy_tool_class):
        function = target.func
        existing = getattr(function, _MARKER, None)
        if existing is not None:
            if existing is not policy:
                raise PolicyConfigurationError(
                    f"tool {spec.name!r} is already protected by a different Policy"
                )
            return target
        wrapped = _wrap_callable(function, policy, spec)
        result = copy.copy(target)
        result.func = wrapped
        if spec.name != target.name:
            result.name = spec.name
        return result

    if not callable(target):
        raise TypeError(
            "Policy.wrap() takes functions, dspy.Tool objects, Toolboxes, or "
            f"iterables of them; got {type(target).__name__}"
        )
    existing = getattr(target, _MARKER, None)
    if existing is not None:
        if existing is not policy:
            raise PolicyConfigurationError(
                f"tool {spec.name!r} is already protected by a different Policy"
            )
        return target
    return _wrap_callable(target, policy, spec)


def _wrap_callable(fn: Callable[..., Any], policy: Any, spec: ToolPolicy) -> Any:
    signature = _signature(fn)
    exposed = spec.name

    if is_async_callable(fn):

        async def wrapped(*args: Any, **kwargs: Any) -> Any:
            payload = _bind(signature, args, kwargs)
            return await policy._invoke_async(
                spec, payload, lambda: fn(*args, **kwargs)
            )

    else:

        def wrapped(*args: Any, **kwargs: Any) -> Any:
            payload = _bind(signature, args, kwargs)
            return policy._invoke_sync(spec, payload, lambda: fn(*args, **kwargs))

    functools.update_wrapper(wrapped, fn)
    vars(wrapped)[_MARKER] = policy
    vars(wrapped)[_NAME] = exposed
    vars(wrapped)["__policy_checkpoint__"] = policy._checkpoint
    vars(wrapped)["__policy_restore__"] = policy._restore_checkpoint
    return wrapped


def _signature(fn: Callable[..., Any]) -> inspect.Signature | None:
    try:
        return inspect.signature(fn)
    except (TypeError, ValueError):
        return None


def _bind(
    signature: inspect.Signature | None,
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
) -> dict[str, Any]:
    """Bind exactly what executes, including defaults and variadic groups."""
    if signature is None:
        return {"args": list(args), "kwargs": dict(kwargs)}
    bound = signature.bind(*args, **kwargs)
    bound.apply_defaults()
    return dict(bound.arguments)


def _dspy_tool_class() -> type[Any] | None:
    try:
        from dspy import Tool
    except ImportError:  # pragma: no cover - depends on the environment
        return None
    return Tool
