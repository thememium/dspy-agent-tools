"""Workflow-scoped state and DBOS context helpers."""

from __future__ import annotations

import time
from collections.abc import Generator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import Any

from ._dbos import load_dbos
from .events import Event, EventType, event_payload
from .exceptions import NotInWorkflow

EVENTS_STREAM = "events"
PENDING_EVENT = "human.pending"
CONTROL_TOPIC = "durable.control"
_STATE: ContextVar[WorkflowState | None] = ContextVar(
    "durable_workflow_state", default=None
)
_OPERATION_ID: ContextVar[str | None] = ContextVar("durable_operation_id", default=None)
_FACADE_AGENT: ContextVar[str | None] = ContextVar("durable_facade_agent", default=None)


@dataclass
class WorkflowState:
    """Mutable bookkeeping for one workflow execution."""

    agent_name: str
    run_id: str
    tenant: str | None = None
    paused: bool = False
    human_seq: int = 0
    operation_seq: int = 0
    event_seq: int = 0
    pending: dict[str, dict[str, Any]] = field(default_factory=dict)


_EVENT_FUNCTION_BASE = -1_000_000
_IO_EVENT_IDS = {
    "agent.input": -2_000_001,
    "agent.output": -2_000_002,
    "agent.error": -2_000_003,
    "function.input": -2_000_004,
    "function.output": -2_000_005,
    "function.error": -2_000_006,
}


def _write_event(run_id: str, seq: int, payload: dict[str, Any]) -> None:
    """Append an event to the DBOS stream without creating a step record.

    ``DBOS.write_stream`` records an empty ``DBOS.writeStream`` operation for
    every event. The event sequence is also its stream offset, so a replayed
    workflow can detect the existing event by ``(workflow, key, offset)`` and
    skip the duplicate. The synthetic function ID only distinguishes rows.
    """
    from dbos import _sys_db
    from dbos._dbos import _get_dbos_instance
    from dbos._serialization import WorkflowSerializationFormat

    select = _sys_db.sa.select
    dbos = _get_dbos_instance()
    function_id = _EVENT_FUNCTION_BASE - seq
    streams = dbos._sys_db.tables.streams
    with dbos._sys_db.engine.connect() as conn:
        existing = conn.execute(
            select(streams.c.offset)
            .where(
                streams.c.workflow_uuid == run_id,
                streams.c.key == EVENTS_STREAM,
                streams.c.offset == seq,
            )
            .limit(1)
        ).first()
    if existing is not None:
        return
    dbos._sys_db.write_stream_from_step(
        run_id,
        function_id,
        EVENTS_STREAM,
        payload,
        serialization_type=WorkflowSerializationFormat.DEFAULT,
    )


def set_workflow_event(key: str, value: Any) -> None:
    """Publish a top-level workflow event without creating a step row.

    DBOS's public ``set_event`` records a ``DBOS.setEvent`` operation (an empty
    step) and is only valid in a workflow body. The sys-db writer updates the
    same event tables without the operation record, so Argus shows the data in
    its Events panel while the step list stays limited to real work.
    """
    run_id = current_run_id()
    if run_id is None:
        return
    from dbos._dbos import _get_dbos_instance
    from dbos._serialization import WorkflowSerializationFormat

    _get_dbos_instance()._sys_db.set_event_from_step(
        run_id,
        _IO_EVENT_IDS[key],
        key,
        value,
        serialization_type=WorkflowSerializationFormat.PORTABLE,
    )


def _context() -> Any:
    """Return DBOS's current context, or ``None`` outside a DBOS context."""
    try:
        from dbos._context import get_local_dbos_context
    except ImportError:  # pragma: no cover - DBOS is installed whenever this runs
        return None
    return get_local_dbos_context()


def in_workflow() -> bool:
    """True inside a workflow body or one of its steps."""
    ctx = _context()
    return bool(ctx is not None and ctx.is_within_workflow())


def in_workflow_body() -> bool:
    """True only in the workflow body, not inside a step."""
    ctx = _context()
    return bool(ctx is not None and ctx.is_workflow())


def current_run_id() -> str | None:
    """Return the current workflow ID, if any."""
    ctx = _context()
    if ctx is None or not ctx.is_within_workflow():
        return None
    return str(ctx.workflow_id)


def current_operation_id() -> str | None:
    """Return the ID assigned to the currently executing durable operation."""
    return _OPERATION_ID.get()


@contextmanager
def workflow_state(
    agent_name: str, tenant: str | None = None
) -> Generator[WorkflowState]:
    """Install per-run state for the duration of a workflow body."""
    run_id = current_run_id()
    if run_id is None:
        raise NotInWorkflow("workflow state requires a DBOS workflow")
    state = WorkflowState(agent_name=agent_name, run_id=run_id, tenant=tenant)
    token = _STATE.set(state)
    try:
        yield state
    finally:
        _STATE.reset(token)


def state() -> WorkflowState:
    """Return the state of the current workflow body."""
    current = _STATE.get()
    if current is None:
        raise NotInWorkflow("no durable workflow is active")
    return current


def has_workflow_state() -> bool:
    """Whether Durable is instrumenting the current workflow body."""
    return _STATE.get() is not None


def current_tenant() -> str | None:
    """Return the tenant attached to the current workflow, if any."""
    current = _STATE.get()
    return None if current is None else current.tenant


def check_pause() -> None:
    """Pause at a safe boundary until a resume message arrives.

    DBOS has no native pause, so the workflow consumes a control message before
    its next checkpoint. The pause and resume messages are durable, so a crash
    while paused resumes the wait on replay.
    """
    current = _STATE.get()
    if current is None or not in_workflow_body():
        return
    from ._dbos import load_dbos

    dbos = load_dbos().DBOS
    if not current.paused:
        message = dbos.recv(CONTROL_TOPIC, timeout_seconds=0)
        if not (isinstance(message, dict) and message.get("control") == "pause"):
            return
        current.paused = True
        emit(EventType.RUN_PAUSED, agent=current.agent_name)
    while True:
        message = dbos.recv(CONTROL_TOPIC, timeout_seconds=86_400)
        if isinstance(message, dict) and message.get("control") == "resume":
            current.paused = False
            emit(EventType.RUN_RESUMED, agent=current.agent_name)
            return


async def check_pause_async() -> None:
    """Async version of :func:`check_pause` for async workflow bodies."""
    current = _STATE.get()
    if current is None or not in_workflow_body():
        return
    from ._dbos import load_dbos

    dbos = load_dbos().DBOS
    if not current.paused:
        message = await dbos.recv_async(CONTROL_TOPIC, timeout_seconds=0)
        if not (isinstance(message, dict) and message.get("control") == "pause"):
            return
        current.paused = True
        emit(EventType.RUN_PAUSED, agent=current.agent_name)
    while True:
        message = await dbos.recv_async(CONTROL_TOPIC, timeout_seconds=86_400)
        if isinstance(message, dict) and message.get("control") == "resume":
            current.paused = False
            emit(EventType.RUN_RESUMED, agent=current.agent_name)
            return


def next_operation_id() -> str:
    """Allocate a replay-stable operation ID."""
    current = state()
    current.operation_seq += 1
    return f"{current.run_id}:op:{current.operation_seq}"


def next_human_id() -> str:
    """Allocate a replay-stable human-request ID."""
    current = state()
    current.human_seq += 1
    return f"{current.run_id}:human:{current.human_seq}"


@contextmanager
def operation_scope(operation_id: str | None) -> Generator[str | None]:
    """Expose an operation ID to code running inside a checkpointed step."""
    if operation_id is None:
        yield None
        return
    token = _OPERATION_ID.set(operation_id)
    try:
        yield operation_id
    finally:
        _OPERATION_ID.reset(token)


def current_facade_agent() -> str | None:
    """Return the durable agent whose RLM sandbox is executing, if any."""
    return _FACADE_AGENT.get()


@contextmanager
def facade_agent_scope(agent_name: str) -> Generator[str]:
    """Mark sandbox facade calls made during one durable agent execution."""
    token = _FACADE_AGENT.set(agent_name)
    try:
        yield agent_name
    finally:
        _FACADE_AGENT.reset(token)


def emit(event_type: EventType | str, **data: Any) -> Event | None:
    """Append a semantic event to the run stream.

    Events are only written from a workflow body instrumented by Durable.
    Calls made inside a step (where DBOS would nest the write), outside a
    workflow, or from a workflow owned by another DBOS application are
    ignored.
    """
    if not in_workflow_body():
        return None
    current = _STATE.get()
    if current is None:
        return None
    event = Event(str(event_type), current.run_id, data, time.time())
    _write_event(current.run_id, current.event_seq, event_payload(event))
    current.event_seq += 1
    return event


def set_pending(request: dict[str, Any] | None, *, removing: str | None = None) -> None:
    """Publish the workflow's pending human requests as a DBOS event."""
    current = state()
    _update_pending(current, request, removing)
    load_dbos().DBOS.set_event(PENDING_EVENT, list(current.pending.values()))


async def set_pending_async(
    request: dict[str, Any] | None, *, removing: str | None = None
) -> None:
    """Async variant of :func:`set_pending`."""
    current = state()
    _update_pending(current, request, removing)
    await load_dbos().DBOS.set_event_async(
        PENDING_EVENT, list(current.pending.values())
    )


def _update_pending(
    current: WorkflowState,
    request: dict[str, Any] | None,
    removing: str | None,
) -> None:
    if request is not None:
        current.pending[request["id"]] = request
    if removing is not None:
        current.pending.pop(removing, None)
