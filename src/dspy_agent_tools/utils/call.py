"""Run one tool callable from both synchronous and asynchronous code."""

from __future__ import annotations

import asyncio
import functools
import inspect
from collections.abc import Callable
from typing import Any, cast


def _running_loop() -> bool:
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return False
    return True


async def _call_off_loop(
    func: Callable[..., Any], args: tuple[Any, ...], kwargs: dict[str, Any]
) -> Any:
    result = await asyncio.to_thread(func, *args, **kwargs)
    if inspect.isawaitable(result):
        return await result
    return result


async def _await(value: Any) -> Any:
    return await value


def unwrap_dual(func: Any) -> Any:
    """Return the callable wrapped by :func:`dual`, when applicable."""
    if getattr(func, "__dspy_agent_tools_dual__", None) is func:
        return getattr(func, "__wrapped__", func)
    return func


def dual[F: Callable[..., Any]](func: F) -> F:
    """Make a callable usable from sync and async code.

    In synchronous code the call runs directly and returns the function's
    result. From a running event loop the call returns an awaitable that runs
    blocking work in a worker thread, so tools do not stall the loop. An async
    callable keeps its async body on the loop and is run with ``asyncio.run``
    when called synchronously.

    DSPy's ``dspy.Tool.acall`` awaits a returned coroutine, so wrapping a
    plain tool function makes ``agent(...)`` and ``await agent.acall(...)``
    both work without enabling DSPy's async-to-sync tool conversion globally.
    """
    if getattr(func, "__dspy_agent_tools_dual__", None) is func:
        return func

    @functools.wraps(func)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        if _running_loop():
            return _call_off_loop(func, args, kwargs)
        result = func(*args, **kwargs)
        if inspect.isawaitable(result):
            return asyncio.run(_await(result))
        return result

    vars(wrapper)["__dspy_agent_tools_dual__"] = wrapper
    return cast(F, wrapper)
