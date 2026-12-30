"""Durable wrappers for plain Python functions and workers."""

from __future__ import annotations

import functools
import inspect
from collections.abc import Callable, Mapping
from contextlib import ExitStack
from datetime import datetime
from typing import TYPE_CHECKING, Any, Literal

from ._dbos import load_dbos
from ._tracing import set_span_attributes
from .context import (
    check_pause,
    emit,
    in_workflow_body,
    set_workflow_event,
    workflow_state,
)
from .events import EventType
from .exceptions import AgentExecutionError, DurableError
from .runtime import runtime
from .schedule import Schedule, ScheduleConflict, merge_context, pick_option, register
from .tool import jsonable, tool_name

if TYPE_CHECKING:
    from .run import Run

_FUNCTIONS: dict[str, DurableFunction] = {}


def _function_name(function: Callable[..., Any], name: str | None) -> str:
    if name:
        return name
    return f"{getattr(function, '__module__', 'function')}.{getattr(function, '__qualname__', tool_name(function))}"


class DurableFunction:
    """A plain callable executed as a DBOS workflow.

    The function body runs at the workflow level, so it can call ``Human``,
    start child agents, or schedule work. Wrap individual side effects with
    :meth:`Durable.tool` when each one needs its own checkpoint.

    Example:
        >>> from dspy_agent_tools import Durable
        >>> @Durable.worker(queue="indexing", concurrency=5)
        ... def index_repository(repo: str) -> dict:
        ...     return {"repo": repo}
        >>> run = index_repository.enqueue(repo="thememium/dspy-agent-tools")
        >>> run.result()
    """

    def __init__(
        self,
        function: Callable[..., Any],
        *,
        name: str | None = None,
        version: str | None = None,
        tenant: str | None = None,
        queue: str | None = None,
        retries: int = 0,
        concurrency: int | None = None,
        worker: bool = False,
        verbose: bool | None = None,
    ) -> None:
        if not callable(function):
            raise TypeError(
                f"Durable() expected a callable, got {type(function).__name__}"
            )
        load_dbos()
        if verbose is not None:
            runtime().set_verbose(verbose)
        self.function: Callable[..., Any] = function
        self.name = _function_name(function, name)
        self.version = version
        self.tenant = tenant
        self.queue = queue or (self.name if worker else None)
        if retries:
            raise DurableError(
                "workflow retries are not supported; wrap retryable operations "
                "with Durable.step(retries=...) instead"
            )
        self.retries = 0
        self.concurrency = concurrency
        self.worker = worker
        functools.update_wrapper(self, function)

        key = f"{self.name}@{self.version}" if self.version else self.name
        existing = _FUNCTIONS.get(key)
        if existing is not None and existing is not self:
            raise DurableError(
                f"a durable function named {self.name!r} already exists; pass name=..."
            )
        _FUNCTIONS[key] = self

        self._register_workflows()
        if self.queue:
            runtime().register_queue(self.queue, concurrency=concurrency)

    def _register_workflows(self) -> None:
        from dbos import DBOS

        base = f"dspy-agent:fn:{self.name}"
        if self.version:
            base = f"{base}@{self.version}"
        scheduled_name = f"{base}:scheduled"

        @DBOS.workflow(name=base)
        def run(**inputs: Any) -> Any:
            return self._execute(**inputs)

        @DBOS.workflow(name=scheduled_name)
        def scheduled(scheduled_at: datetime, context: Any) -> Any:
            return self._execute_scheduled(scheduled_at, context)

        self._run_workflow_name = base
        self._scheduled_workflow_name = scheduled_name
        self._run_workflow = run
        self._scheduled_workflow = scheduled

    def _execute(self, **inputs: Any) -> Any:
        return self._run(inputs, lambda: self._call(inputs))

    def _execute_scheduled(self, scheduled_at: datetime, context: Any) -> Any:
        if isinstance(context, Mapping):
            inputs = dict(context)
            try:
                params = inspect.signature(self.function).parameters
            except (TypeError, ValueError):  # pragma: no cover - builtins/C funcs
                params = {}
            if "scheduled_time" in params and "scheduled_time" not in inputs:
                inputs["scheduled_time"] = scheduled_at
            if "scheduled_at" in params and "scheduled_at" not in inputs:
                inputs["scheduled_at"] = scheduled_at
            if "context" in params and "context" not in inputs:
                inputs["context"] = context
            return self._execute(**inputs)
        return self._run(
            {"scheduled_time": scheduled_at, "context": context},
            lambda: self._call_scheduled(scheduled_at, context),
        )

    def _run(self, event_inputs: Mapping[str, Any], call: Callable[[], Any]) -> Any:
        if not in_workflow_body():
            return call()
        with workflow_state(self.name, self.tenant):
            check_pause()
            input_data = jsonable(event_inputs)
            emit(EventType.RUN_STARTED, agent=self.name, input=input_data)
            set_workflow_event("function.input", input_data)
            set_span_attributes(input=input_data)
            try:
                result = call()
            except Exception as exc:
                if type(exc).__name__ == "DBOSWorkflowCancelledError":
                    raise  # pragma: no cover - DBOS cancellation
                error = f"{type(exc).__name__}: {exc}"
                emit(
                    EventType.RUN_FAILED,
                    agent=self.name,
                    input=input_data,
                    error=error,
                )
                set_workflow_event("function.error", {"error": error})
                raise AgentExecutionError(
                    self.name, type(exc).__name__, str(exc)
                ) from None
            output_data = jsonable(result)
            emit(
                EventType.RUN_COMPLETED,
                agent=self.name,
                input=input_data,
                output=output_data,
            )
            set_workflow_event("function.output", output_data)
            set_span_attributes(output=output_data)
            return result

    def _call(self, inputs: dict[str, Any]) -> Any:
        result = self.function(**inputs)
        if inspect.iscoroutine(result):
            from .tool import run_coroutine

            return run_coroutine(result)
        return result

    def _call_scheduled(self, scheduled_at: datetime, context: Any) -> Any:
        result = self.function(scheduled_at, context)
        if inspect.iscoroutine(result):
            from .tool import run_coroutine

            return run_coroutine(result)
        return result

    def __call__(self, **inputs: Any) -> Any:
        return self.start(**inputs).result()

    async def acall(self, **inputs: Any) -> Any:
        run = await self.astart(**inputs)
        return await run.aresult()

    async def astart(
        self,
        *,
        workflow_id: str | None = None,
        timeout: float | None = None,
        **inputs: Any,
    ) -> Run:
        return self.start(workflow_id=workflow_id, timeout=timeout, **inputs)

    def start(
        self,
        *,
        workflow_id: str | None = None,
        timeout: float | None = None,
        **inputs: Any,
    ) -> Run:
        runtime().ensure_launched()
        from dbos import SetWorkflowID, SetWorkflowTimeout

        with ExitStack() as stack:
            if workflow_id is not None:
                stack.enter_context(SetWorkflowID(workflow_id))
            if timeout is not None:
                stack.enter_context(SetWorkflowTimeout(timeout))
            handle = load_dbos().DBOS.start_workflow(self._run_workflow, **inputs)
        from .run import Run

        return Run(handle.get_workflow_id(), agent=self.name, tenant=self.tenant)

    def enqueue(
        self,
        *,
        queue: str | None = None,
        delay: float | None = None,
        priority: int | None = None,
        deduplication_id: str | None = None,
        duplication_policy: Literal["reject", "return-existing"] | None = None,
        workflow_id: str | None = None,
        queue_partition_key: str | None = None,
        timeout: float | None = None,
        **inputs: Any,
    ) -> Run:
        queue_name = queue or self.queue
        if not queue_name:
            raise DurableError(
                "enqueue() needs a queue: pass queue=... or construct the worker "
                "with queue=..."
            )
        runtime().ensure_launched()
        runtime().register_queue(queue_name)
        from dbos import SetEnqueueOptions, SetWorkflowID, SetWorkflowTimeout

        with ExitStack() as stack:
            if any(
                value is not None
                for value in (
                    delay,
                    priority,
                    deduplication_id,
                    duplication_policy,
                    queue_partition_key,
                )
            ):
                stack.enter_context(
                    SetEnqueueOptions(
                        delay_seconds=delay,
                        priority=priority,
                        deduplication_id=deduplication_id,
                        duplication_policy=duplication_policy,
                        queue_partition_key=queue_partition_key,
                    )
                )
            if workflow_id is not None:
                stack.enter_context(SetWorkflowID(workflow_id))
            if timeout is not None:
                stack.enter_context(SetWorkflowTimeout(timeout))
            handle = load_dbos().DBOS.enqueue_workflow(
                queue_name, self._run_workflow, **inputs
            )
        from .run import Run

        return Run(handle.get_workflow_id(), agent=self.name, tenant=self.tenant)

    async def aenqueue(
        self,
        *,
        queue: str | None = None,
        delay: float | None = None,
        priority: int | None = None,
        deduplication_id: str | None = None,
        duplication_policy: Literal["reject", "return-existing"] | None = None,
        workflow_id: str | None = None,
        queue_partition_key: str | None = None,
        timeout: float | None = None,
        **inputs: Any,
    ) -> Run:
        """Async variant of :meth:`enqueue`."""
        import asyncio

        return await asyncio.to_thread(
            lambda: self.enqueue(
                queue=queue,
                delay=delay,
                priority=priority,
                deduplication_id=deduplication_id,
                duplication_policy=duplication_policy,
                workflow_id=workflow_id,
                queue_partition_key=queue_partition_key,
                timeout=timeout,
                **inputs,
            )
        )

    def schedule(
        self,
        *,
        cron: str | None = None,
        schedule: str | None = None,
        inputs: Mapping[str, Any] | None = None,
        context: Any = None,
        name: str | None = None,
        schedule_name: str | None = None,
        timezone: str | None = None,
        cron_timezone: str | None = None,
        queue: str | None = None,
        queue_name: str | None = None,
        queue_partition_key: str | None = None,
        shard_key: str | None = None,
        automatic_backfill: bool = False,
        on_conflict: ScheduleConflict = "if-changed",
        application_name: str | None = None,
        **schedule_inputs: Any,
    ) -> Schedule:
        """Register a recurring durable execution.

        Safe to call on every startup: identical registrations are kept,
        changed ones replace the existing row, and an explicit
        ``on_conflict="error"`` restores the strict behavior. DBOS option
        aliases (``schedule=``, ``schedule_name=``, ``context=``,
        ``cron_timezone=``, ``queue_name=``) are accepted. A non-mapping
        ``context`` schedules the function in DBOS's two-argument form
        ``fn(scheduled_time, context)``.
        """
        cron_expr = pick_option("cron", cron, "schedule", schedule, required=True)
        resolved_name = pick_option(
            "name",
            name,
            "schedule_name",
            schedule_name,
            default=f"{self.name}:schedule",
        )
        resolved_timezone = pick_option(
            "timezone", timezone, "cron_timezone", cron_timezone
        )
        resolved_queue = pick_option(
            "queue", queue, "queue_name", queue_name, default=self.queue
        )
        merged_context = merge_context(
            context, inputs, schedule_inputs, allow_scalar=True
        )
        return register(
            name=resolved_name,
            workflow_fn=self._scheduled_workflow,
            cron=cron_expr,
            context=merged_context,
            timezone=resolved_timezone,
            queue=resolved_queue,
            automatic_backfill=automatic_backfill,
            on_conflict=on_conflict,
            application_name=application_name,
            shard_key=shard_key,
            queue_partition_key=queue_partition_key,
        )

    def __repr__(self) -> str:
        return f"DurableFunction(name={self.name!r})"
