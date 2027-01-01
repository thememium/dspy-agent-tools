"""Checkpoint arbitrary tools as DBOS steps."""

from __future__ import annotations

import asyncio
import contextvars
import dataclasses
import functools
import inspect
import threading
from collections.abc import Awaitable, Callable, Generator
from contextlib import contextmanager
from datetime import date, datetime, time
from typing import TYPE_CHECKING, Any

from ._tracing import set_span_attributes
from .context import (
    check_pause,
    check_pause_async,
    emit,
    has_workflow_state,
    in_workflow_body,
    next_operation_id,
    operation_scope,
)
from .events import EventType

_SYNC_CALL: contextvars.ContextVar[bool] = contextvars.ContextVar(
    "durable_sync_call", default=False
)


@contextmanager
def _sync_call_scope() -> Generator[None]:
    """Make wrapped tools return values, not coroutines, inside sync code in async bodies."""
    token = _SYNC_CALL.set(True)
    try:
        yield
    finally:
        _SYNC_CALL.reset(token)


if TYPE_CHECKING:
    from dbos import StepOptions


def tool_name(target: Any) -> str:
    """Return the name a tool is exposed under."""
    name = getattr(target, "name", None)
    if isinstance(name, str) and name:
        return name
    name = getattr(target, "__name__", None)
    if isinstance(name, str) and name:
        return name
    return type(target).__name__


def summarize(value: Any, *, limit: int = 500) -> Any:
    """Reduce a value to JSON-ish data for event streams."""
    if value is None or isinstance(value, (bool, int, float)):
        return value
    if isinstance(value, (datetime, date, time)):
        return value.isoformat()
    if isinstance(value, str):
        return value if len(value) <= limit else value[:limit] + "..."
    if isinstance(value, (list, tuple)):
        return [summarize(item, limit=limit) for item in value[:20]]
    if isinstance(value, dict):
        return {
            str(key): summarize(item, limit=limit)
            for key, item in list(value.items())[:20]
        }
    to_dict = getattr(value, "toDict", None)
    if callable(to_dict):
        try:
            return summarize(to_dict(), limit=limit)
        except Exception:  # noqa: BLE001 - fall back to the type name
            return f"<{type(value).__name__}>"
    return f"<{type(value).__name__}>"


def run_coroutine(coro: Any) -> Any:
    """Run a coroutine from synchronous code, even inside a running loop."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)

    result: list[Any] = []
    error: list[BaseException] = []
    context = contextvars.copy_context()

    def target() -> None:
        try:
            result.append(context.run(asyncio.run, coro))
        except BaseException as exc:  # noqa: BLE001 - re-raised in the caller
            error.append(exc)

    thread = threading.Thread(target=target, daemon=True)
    thread.start()
    thread.join()
    if error:
        raise error[0]
    return result[0]


def _running_loop() -> bool:
    """Whether the caller is running inside an asyncio event loop."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return False
    return True


def _step_options(
    name: str,
    retries: int,
    retry_on: Callable[[BaseException], bool] | None = None,
) -> StepOptions:
    from dbos import StepOptions

    return StepOptions(
        name=name,
        retries_allowed=retries > 0,
        max_attempts=retries + 1,
        should_retry=retry_on,
    )


_TOOL_CHECKPOINT = "__durable_tool_checkpoint__"


def checkpoint_value(value: Any) -> Any:
    """Validate a replay value without replacing it with lossy diagnostics."""
    try:
        from .serializer import _dumps

        _dumps(value)
    except Exception as exc:
        from .exceptions import DurableError

        raise DurableError(
            f"durable checkpoint cannot serialize {type(value).__name__}: {exc}"
        ) from exc
    return value


def jsonable(value: Any) -> Any:
    """Render *value* as plain data the DBOS viewer can decode.

    Inputs and raw model responses are diagnostic payloads: replay never reads
    them, so converting DSPy objects (History, Tool, Prediction) to plain
    fields is safe and keeps the step output inspectable instead of pickled.
    """
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, (datetime, date, time)):
        return value.isoformat()
    if isinstance(value, bytes):
        return f"<bytes:{len(value)}>"
    if isinstance(value, (list, tuple, set)):
        return [jsonable(item) for item in value]
    if isinstance(value, dict):
        return {str(key): jsonable(item) for key, item in value.items()}
    for attribute in ("toDict", "model_dump", "dict"):
        method = getattr(value, attribute, None)
        if callable(method):
            try:
                converted = method()
            except Exception:  # noqa: BLE001 - try the next representation
                converted = None
            if converted is not None and converted is not value:
                return jsonable(converted)
    if dataclasses.is_dataclass(value):
        return jsonable(dataclasses.asdict(value))
    name = getattr(value, "name", None)
    if isinstance(name, str) and name:
        return f"<{type(value).__name__}:{name}>"
    return f"<{type(value).__name__}>"


def _tool_checkpoint(tool: str, args: tuple[Any, ...], kwargs: dict[str, Any]) -> Any:
    return {
        _TOOL_CHECKPOINT: True,
        "tool": tool,
        "input": {
            "args": jsonable(args),
            "kwargs": jsonable(kwargs),
        },
    }


def call_tool(
    fn: Callable[..., Any],
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
    *,
    name: str | None = None,
    retries: int = 0,
    retry_on: Callable[[BaseException], bool] | None = None,
) -> Any:
    """Execute *fn*, checkpointing it when a durable workflow is active."""
    if not in_workflow_body():
        result = fn(*args, **kwargs)
        return run_coroutine(result) if inspect.iscoroutine(result) else result
    if is_workflow_tool(fn):
        result = fn(*args, **kwargs)
        return run_coroutine(result) if inspect.iscoroutine(result) else result

    step_name = name or tool_name(fn)
    check_pause()
    # A host DBOS application may call a Durable step from its own workflow.
    # Checkpoint it, but leave Durable's operation IDs and event stream alone.
    managed = has_workflow_state()
    operation_id = next_operation_id() if managed else None
    input_data = {"args": args, "kwargs": kwargs}
    if managed:
        emit(
            EventType.TOOL_STARTED,
            tool=step_name,
            input=summarize(input_data),
            arguments=summarize(kwargs),
        )
    try:
        if inspect.iscoroutinefunction(fn):

            async def body() -> Any:
                with operation_scope(operation_id):
                    output = await fn(*args, **kwargs)
                payload = {
                    **_tool_checkpoint(step_name, args, kwargs),
                    "output": checkpoint_value(output),
                }
                set_span_attributes(
                    input=payload["input"],
                    output=jsonable(payload["output"]),
                )
                return payload

            result = _run_async_step(step_name, body, retries, retry_on)
        else:

            def body() -> Any:
                with operation_scope(operation_id):
                    output = fn(*args, **kwargs)
                payload = {
                    **_tool_checkpoint(step_name, args, kwargs),
                    "output": checkpoint_value(output),
                }
                set_span_attributes(
                    input=payload["input"],
                    output=jsonable(payload["output"]),
                )
                return payload

            result = _run_sync_step(step_name, body, retries, retry_on)
    except BaseException as exc:
        if managed:
            emit(
                EventType.TOOL_FAILED,
                tool=step_name,
                input=summarize(input_data),
                error=f"{type(exc).__name__}: {exc}",
            )
        raise
    if isinstance(result, dict) and result.get(_TOOL_CHECKPOINT) is True:
        result = result["output"]
    if managed:
        emit(EventType.TOOL_COMPLETED, tool=step_name, output=summarize(result))
    return result


async def call_tool_async(
    fn: Callable[..., Any],
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
    *,
    name: str | None = None,
    retries: int = 0,
    retry_on: Callable[[BaseException], bool] | None = None,
) -> Any:
    """Async variant of :func:`call_tool` for event-loop callers."""
    if not in_workflow_body():
        result = fn(*args, **kwargs)
        if inspect.isawaitable(result):
            result = await result
        return result
    if is_workflow_tool(fn):
        result = fn(*args, **kwargs)
        if inspect.isawaitable(result):
            result = await result
        return result

    step_name = name or tool_name(fn)
    await check_pause_async()
    managed = has_workflow_state()
    operation_id = next_operation_id() if managed else None
    input_data = {"args": args, "kwargs": kwargs}
    if managed:
        emit(
            EventType.TOOL_STARTED,
            tool=step_name,
            input=summarize(input_data),
            arguments=summarize(kwargs),
        )
    try:
        if inspect.iscoroutinefunction(fn):

            async def async_body() -> Any:
                with operation_scope(operation_id):
                    output = await fn(*args, **kwargs)
                payload = {
                    **_tool_checkpoint(step_name, args, kwargs),
                    "output": checkpoint_value(output),
                }
                set_span_attributes(
                    input=payload["input"],
                    output=jsonable(payload["output"]),
                )
                return payload

            result = await _run_step_async(step_name, async_body, retries, retry_on)
        else:

            def body() -> Any:
                with operation_scope(operation_id):
                    output = fn(*args, **kwargs)
                payload = {
                    **_tool_checkpoint(step_name, args, kwargs),
                    "output": checkpoint_value(output),
                }
                set_span_attributes(
                    input=payload["input"],
                    output=jsonable(payload["output"]),
                )
                return payload

            result = await _run_step_async(step_name, body, retries, retry_on)
    except BaseException as exc:
        if managed:
            emit(
                EventType.TOOL_FAILED,
                tool=step_name,
                input=summarize(input_data),
                error=f"{type(exc).__name__}: {exc}",
            )
        raise
    if isinstance(result, dict) and result.get(_TOOL_CHECKPOINT) is True:
        result = result["output"]
    if managed:
        emit(EventType.TOOL_COMPLETED, tool=step_name, output=summarize(result))
    return result


def _dispatch(
    fn: Callable[..., Any],
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
    *,
    name: str | None = None,
    retries: int = 0,
    retry_on: Callable[[BaseException], bool] | None = None,
) -> Any:
    """Return the result in sync code and an awaitable on a running loop."""
    if _running_loop():
        coro = call_tool_async(
            fn,
            args,
            kwargs,
            name=name,
            retries=retries,
            retry_on=retry_on,
        )
        if _SYNC_CALL.get():
            return run_coroutine(coro)
        return coro
    return call_tool(
        fn,
        args,
        kwargs,
        name=name,
        retries=retries,
        retry_on=retry_on,
    )


def _run_sync_step(
    name: str,
    body: Callable[[], Any],
    retries: int,
    retry_on: Callable[[BaseException], bool] | None = None,
) -> Any:
    from dbos import DBOS

    return DBOS.run_step(_step_options(name, retries, retry_on), body)


def _run_async_step(
    name: str,
    body: Callable[[], Any],
    retries: int,
    retry_on: Callable[[BaseException], bool] | None = None,
) -> Any:
    from dbos import DBOS

    return DBOS.run_step(_step_options(name, retries, retry_on), body)


async def _run_step_async(
    name: str,
    body: Callable[[], Any],
    retries: int,
    retry_on: Callable[[BaseException], bool] | None = None,
) -> Any:
    from dbos import DBOS

    return await DBOS.run_step_async(_step_options(name, retries, retry_on), body)


def _wrap_callable(
    fn: Callable[..., Any],
    *,
    name: str | None = None,
    retries: int = 0,
    retry_on: Callable[[BaseException], bool] | None = None,
    recover: Callable[..., Any] | None = None,
) -> Callable[..., Any]:
    exposed = name or tool_name(fn)

    @functools.wraps(fn)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        return _dispatch(
            fn,
            args,
            kwargs,
            name=exposed,
            retries=retries,
            retry_on=retry_on,
        )

    vars(wrapper)["__durable_tool__"] = True
    vars(wrapper)["__durable_name__"] = exposed
    if recover is not None:
        vars(wrapper)["__durable_recover__"] = recover
    return wrapper


def _dspy_tool_class() -> type[Any] | None:
    try:
        from dspy import Tool
    except ImportError:  # pragma: no cover - depends on the environment
        return None
    return Tool


def wrap_tool(
    target: Any,
    *,
    name: str | None = None,
    retries: int = 0,
    retry_on: Callable[[BaseException], bool] | None = None,
    recover: Callable[..., Any] | None = None,
    approval: bool | Callable[..., bool | Awaitable[bool]] | None = None,
    when: Callable[..., bool | Awaitable[bool]] | None = None,
    message: str | None = None,
    timeout: float = 86_400,
    idempotent: bool = True,
) -> Any:
    """Return a durable replacement for a function or ``dspy.Tool``.

    ``approval`` (or ``when``) installs a :class:`~dspy_agent_tools.Human`
    gate before the checkpointed call. Metadata, signatures, and docstrings are
    preserved by ``functools.wraps`` or by copying the ``dspy.Tool``.
    """
    if getattr(target, "__human__", None) is not None:
        return target
    if is_durable_tool(getattr(target, "func", None)) or is_workflow_tool(target):
        return target
    if recover is None:
        recover = getattr(getattr(target, "func", target), "__durable_recover__", None)

    from .human import Human

    policy = when
    if approval is True:

        def policy(*_args: Any, **_kwargs: Any) -> bool:
            return True
    elif callable(approval):
        policy = approval

    tool_cls = _dspy_tool_class()
    is_tool = tool_cls is not None and isinstance(target, tool_cls)
    exposed = name or tool_name(target)

    if is_tool:
        wrapped = functools.wraps(target.func)(
            lambda *args, **kwargs: _dispatch(
                target.func,
                args,
                kwargs,
                name=exposed,
                retries=0 if not idempotent else retries,
                retry_on=retry_on,
            )
        )
        vars(wrapped)["__durable_tool__"] = True
        vars(wrapped)["__durable_name__"] = exposed
        if policy is not None:
            wrapped = Human(
                type(target)(
                    wrapped,
                    name=target.name,
                    desc=target.desc,
                    args=target.args,
                    arg_types=target.arg_types,
                ),
                when=policy,
                message=message,
                timeout=timeout,
            ).func
        import copy

        result = copy.copy(target)
        result.func = wrapped
        if recover is not None:
            vars(result.func)["__durable_recover__"] = recover
        return result

    if not callable(target):
        raise TypeError(
            f"expected a callable or dspy.Tool, got {type(target).__name__}"
        )

    wrapped_fn = _wrap_callable(
        target,
        name=exposed,
        retries=0 if not idempotent else retries,
        retry_on=retry_on,
        recover=recover,
    )
    if policy is not None:
        wrapped_fn = Human(
            wrapped_fn,
            when=policy,
            message=message,
            timeout=timeout,
            _already_durable=True,
        )
        if recover is not None:
            vars(wrapped_fn)["__durable_recover__"] = recover
    return wrapped_fn


def is_durable_tool(value: Any) -> bool:
    """Return whether *value* is already checkpointed."""
    return bool(getattr(value, "__durable_tool__", False))


def _workflow_tool_target(value: Any) -> Any:
    """Return the function object carrying workflow-tool markers."""
    target = getattr(value, "func", value)
    return getattr(target, "__func__", target)


def _is_durable_object_workflow(value: Any) -> bool:
    """Return whether *value* is a bound durable-object workflow method."""
    target = getattr(value, "func", value)
    owner = getattr(target, "__self__", None)
    function = getattr(target, "__func__", target)
    name = getattr(function, "dbos_function_name", None)
    if owner is None or not isinstance(name, str):
        return False
    try:
        from dbos import DurableObject
        from dbos._dbos import _get_or_create_dbos_registry
    except ImportError:  # pragma: no cover - older DBOS has no durable objects
        return False
    if not isinstance(owner, DurableObject):
        return False
    return _get_or_create_dbos_registry().workflow_info_map.get(name) is function


def unwrap_workflow_method(value: Any) -> Any | None:
    """Return the plain bound callable behind a durable-object workflow method."""
    if not _is_durable_object_workflow(value):
        return None
    target = getattr(value, "func", value)
    owner = getattr(target, "__self__", None)
    function = getattr(target, "__func__", target)
    while hasattr(function, "__wrapped__"):
        wrapped = getattr(function, "__wrapped__", None)
        if wrapped is None or wrapped is function:
            break
        function = wrapped
    if owner is not None and hasattr(function, "__get__"):
        return function.__get__(owner, type(owner))
    return function


def mark_workflow_tool(value: Any) -> Any:
    """Mark a tool as workflow-level so instrumentation does not wrap it in a step.

    Starting a child workflow is only legal in a workflow body; DBOS asserts if
    ``start_workflow`` runs inside ``run_step``. Worker, orchestration, and
    durable-object workflow tools therefore carry this marker and are called
    directly by the agent loop.
    """
    vars(_workflow_tool_target(value))["__durable_workflow_tool__"] = True
    return value


def is_workflow_tool(value: Any) -> bool:
    """Return whether *value* must execute at workflow level, not in a step."""
    target = getattr(value, "func", value)
    function = getattr(target, "__func__", target)
    if bool(
        getattr(value, "__durable_workflow_tool__", False)
        or getattr(target, "__durable_workflow_tool__", False)
        or getattr(function, "__durable_workflow_tool__", False)
    ):
        return True
    return _is_durable_object_workflow(value)
