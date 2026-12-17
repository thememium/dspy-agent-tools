"""Contract tests for dspy_agent_tools.utils.call.dual."""

import asyncio
import functools
import inspect
import threading

import dspy

from dspy_agent_tools import bash_exec
from dspy_agent_tools.utils.call import dual


def test_dual_runs_sync_inline_and_preserves_metadata():
    def echo(value: str) -> str:
        """Echo a value."""
        return value

    wrapped = dual(echo)

    assert wrapped("x") == "x"
    assert wrapped.__name__ == "echo"
    assert wrapped.__doc__ == "Echo a value."
    assert str(inspect.signature(wrapped)) == "(value: str) -> str"
    assert dual(wrapped) is wrapped

    @functools.wraps(wrapped)
    def rebound(value: str) -> str:
        return wrapped(value)

    assert dual(rebound) is not rebound


def test_dual_offloads_sync_calls_from_event_loop():
    thread_ids: list[int] = []

    def where(value: str) -> str:
        thread_ids.append(threading.get_ident())
        return value

    wrapped = dual(where)

    async def run() -> tuple[int, str]:
        caller = threading.get_ident()
        result = await wrapped("async")  # ty: ignore[invalid-await]
        return caller, result

    caller, result = asyncio.run(run())

    assert result == "async"
    assert thread_ids == [thread_ids[0]]
    assert thread_ids[0] != caller


def test_dual_supports_async_functions_both_ways():
    async def double(value: int) -> int:
        return value * 2

    wrapped = dual(double)

    assert wrapped(2) == 4

    async def run() -> int:
        return await wrapped(3)

    assert asyncio.run(run()) == 6


def test_dual_exported_tool_runs_from_event_loop():
    async def run() -> str:
        return await bash_exec("printf hi")  # ty: ignore[invalid-await]

    assert asyncio.run(run()).startswith("hi")


def test_dual_function_works_through_dspy_tool():
    @dual
    def add(a: int, b: int) -> int:
        """Add two integers."""
        return a + b

    tool = dspy.Tool(add)

    assert tool(a=1, b=2) == 3
    assert asyncio.run(tool.acall(a=2, b=3)) == 5
