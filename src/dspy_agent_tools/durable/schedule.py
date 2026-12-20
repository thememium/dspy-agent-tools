"""Handles and registration helpers for persistent DBOS schedules."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any, Literal

from .exceptions import DurableError
from .runtime import runtime

if TYPE_CHECKING:
    from dbos import DBOS, ClientScheduleInput, DBOSClient, ScheduleInput

    from .run import Run

ScheduleConflict = Literal["error", "ignore", "if-changed", "replace"]

_ALLOWED_ENTRY_KEYS = frozenset(
    {
        "schedule_name",
        "name",
        "workflow_fn",
        "target",
        "workflow_name",
        "workflow_class_name",
        "schedule",
        "cron",
        "context",
        "inputs",
        "automatic_backfill",
        "cron_timezone",
        "timezone",
        "queue_name",
        "queue",
        "application_name",
        "shard_key",
        "object_name",
        "object_id",
        "queue_partition_key",
        "on_conflict",
    }
)


def _validate_conflict(on_conflict: str) -> None:
    if on_conflict not in ("error", "ignore", "if-changed", "replace"):
        raise DurableError(
            "on_conflict must be 'error', 'ignore', 'if-changed', or 'replace', "
            f"got {on_conflict!r}"
        )


def pick_option(
    primary_name: str,
    primary: Any,
    alias_name: str,
    alias: Any,
    *,
    default: Any = None,
    required: bool = False,
) -> Any:
    """Resolve a primary option and its DBOS-style alias."""
    if primary is not None and alias is not None and primary != alias:
        raise DurableError(f"pass either {primary_name}= or {alias_name}=, not both")
    value = primary if primary is not None else alias
    if value is None:
        if required:
            raise DurableError(f"{primary_name} is required")
        return default
    return value


def merge_context(
    context: Any,
    inputs: Mapping[str, Any] | None,
    extra: Mapping[str, Any] | None,
    *,
    allow_scalar: bool,
) -> Any:
    """Merge scheduling aliases into the context passed to a workflow."""
    if isinstance(context, Mapping):
        merged: dict[str, Any] = dict(context)
    elif context is not None:
        if not allow_scalar:
            raise DurableError(
                "schedule context for a Durable agent must be a mapping of inputs"
            )
        if inputs or extra:
            raise DurableError(
                "context=... must be a mapping when inputs are also provided"
            )
        return context
    else:
        merged = {}
    if inputs is not None:
        merged.update(inputs)
    if extra:
        merged.update(extra)
    return merged


def _dbos() -> type[DBOS]:
    runtime().ensure_launched()
    from dbos import DBOS

    return DBOS


def _wrap_dbos_error(exc: Exception) -> DurableError:
    return DurableError(str(exc))


def _workflow_fn(target: Any) -> Any:
    """Return the DBOS-registered function for a Durable or DBOS target."""
    if getattr(target, "__durable_worker__", False):
        target = getattr(target, "target", target)
    scheduled = getattr(target, "_scheduled_workflow", None)
    if scheduled is not None:
        return scheduled
    return target


def _target_kind(target: Any) -> str:
    if getattr(target, "__durable_worker__", False):
        target = getattr(target, "target", target)
    if getattr(target, "_scheduled_workflow", None) is not None:
        from .agent import DurableAgent
        from .function import DurableFunction

        if isinstance(target, DurableAgent):
            return "agent"
        if isinstance(target, DurableFunction):
            return "function"
    return "dbos"


def resolve_target(target: Any) -> dict[str, Any]:
    """Resolve a Durable or DBOS target to columns for DBOSClient."""
    if getattr(target, "__durable_worker__", False):
        target = getattr(target, "target", target)
    scheduled_name = getattr(target, "_scheduled_workflow_name", None)
    if isinstance(scheduled_name, str):
        return {"workflow_name": scheduled_name}

    try:
        from dbos._dbos import get_dbos_func_name, get_func_info
    except ImportError as exc:  # pragma: no cover - DBOS is installed here
        raise DurableError("DBOS is required to schedule DBOS workflows") from exc
    try:
        workflow_name = get_dbos_func_name(target)
    except Exception as exc:
        raise DurableError(
            f"{target!r} is not a Durable agent/function or registered DBOS workflow"
        ) from exc
    info = get_func_info(target)
    durable_object = getattr(info, "durable_object", None)
    if durable_object is not None:
        owner = getattr(target, "__self__", None)
        object_id = getattr(owner, "object_id", None)
        if owner is None or object_id is None:
            raise DurableError(
                f"durable object method {workflow_name!r} must be scheduled on an "
                "object, as Cls.ref(object_id).method"
            )
        return {
            "workflow_name": workflow_name,
            "object_name": getattr(durable_object, "object_name", None),
            "object_id": object_id,
        }
    func_type = getattr(getattr(info, "func_type", None), "name", "")
    if func_type == "Instance":
        raise DurableError(
            "configured instance methods cannot be used as scheduled workflows"
        )
    workflow_class_name = None
    if func_type == "Class":
        class_info = getattr(info, "class_info", None)
        workflow_class_name = getattr(class_info, "registered_name", None)
    return {
        "workflow_name": workflow_name,
        "workflow_class_name": workflow_class_name,
    }


def _client_schedule(
    *,
    name: str,
    workflow_fn: Any | None,
    workflow_name: str | None,
    cron: str,
    context: Any,
    timezone: str | None,
    queue: str | None,
    automatic_backfill: bool,
    owner: str,
    shard_key: str | None,
    queue_partition_key: str | None,
    workflow_class_name: str | None = None,
    object_name: str | None = None,
    object_id: str | None = None,
) -> ClientScheduleInput:
    if workflow_fn is not None:
        resolved = resolve_target(workflow_fn)
        workflow_name = resolved.pop("workflow_name")
        workflow_class_name = workflow_class_name or resolved.get("workflow_class_name")
        object_name = object_name or resolved.get("object_name")
        object_id = object_id or resolved.get("object_id")
    assert workflow_name is not None
    return {
        "schedule_name": name,
        "workflow_name": workflow_name,
        "workflow_class_name": workflow_class_name,
        "schedule": cron,
        "context": context,
        "automatic_backfill": automatic_backfill,
        "cron_timezone": timezone,
        "queue_name": queue,
        "application_name": owner,
        "shard_key": shard_key,
        "object_name": object_name,
        "object_id": object_id,
        "queue_partition_key": queue_partition_key,
    }


def _matches_existing(
    existing: Mapping[str, Any],
    *,
    workflow_fn: Any,
    cron: str,
    context: Any,
    timezone: str | None,
    queue: str | None,
    automatic_backfill: bool,
    owner: str,
    shard_key: str | None,
    queue_partition_key: str | None,
) -> bool:
    owner_object = getattr(workflow_fn, "__self__", None)
    expected = {
        "workflow_name": getattr(workflow_fn, "dbos_function_name", None),
        "schedule": cron,
        "context": context,
        "cron_timezone": timezone,
        "queue_name": queue,
        "automatic_backfill": automatic_backfill,
        "application_name": owner,
        "shard_key": shard_key,
        "queue_partition_key": queue_partition_key,
        "object_name": getattr(owner_object, "object_name", None),
        "object_id": getattr(owner_object, "object_id", None),
    }
    return all(existing.get(field) == value for field, value in expected.items())


def _register_normalized(item: Mapping[str, Any]) -> Schedule:
    name = str(item["name"])
    workflow_fn = item.get("workflow_fn")
    workflow_name = item.get("workflow_name")
    cron = str(item["cron"])
    context = item.get("context")
    timezone = item.get("timezone")
    queue = item.get("queue")
    automatic_backfill = bool(item.get("automatic_backfill", False))
    on_conflict = str(item.get("on_conflict", "if-changed"))
    _validate_conflict(on_conflict)
    requested_owner = item.get("application_name")
    shard_key = item.get("shard_key")
    queue_partition_key = item.get("queue_partition_key")
    if queue_partition_key is not None and queue is None:
        raise DurableError("a schedule's queue_partition_key requires a queue_name")

    runtime().ensure_launched()
    if queue is not None:
        runtime().register_queue(queue)
    owner = requested_owner or runtime().name
    use_client = workflow_fn is None or owner != runtime().name

    if use_client:
        client = runtime().client()
        desired = _client_schedule(
            name=name,
            workflow_fn=workflow_fn,
            workflow_name=workflow_name,
            cron=cron,
            context=context,
            timezone=timezone,
            queue=queue,
            automatic_backfill=automatic_backfill,
            owner=owner,
            shard_key=shard_key,
            queue_partition_key=queue_partition_key,
            workflow_class_name=item.get("workflow_class_name"),
            object_name=item.get("object_name"),
            object_id=item.get("object_id"),
        )
        existing = client.get_schedule(name)
        if existing is not None:
            if on_conflict == "error":
                raise DurableError(f"schedule {name!r} already exists")
            if on_conflict == "ignore":
                return Schedule(name)
            existing_owner = existing.get("application_name")
            if existing_owner is not None and existing_owner != owner:
                raise DurableError(
                    f"schedule {name!r} belongs to application {existing_owner!r}, "
                    f"not {owner!r}; schedule names are unique across applications "
                    "sharing a system database. Use a different name, or re-own the "
                    "row with `dbos rename-application`."
                )
            if on_conflict == "if-changed" and all(
                existing.get(field) == desired.get(field)
                for field in (
                    "schedule",
                    "context",
                    "cron_timezone",
                    "queue_name",
                    "automatic_backfill",
                    "application_name",
                    "workflow_name",
                    "workflow_class_name",
                    "shard_key",
                    "object_name",
                    "object_id",
                    "queue_partition_key",
                )
            ):
                return Schedule(name)
        client.apply_schedules([desired])
        return Schedule(name)

    dbos = _dbos()
    existing = dbos.get_schedule(name)
    if existing is not None:
        if on_conflict == "error":
            raise DurableError(f"schedule {name!r} already exists")
        if on_conflict == "ignore":
            return Schedule(name)
        existing_owner = existing.get("application_name")
        if existing_owner is not None and existing_owner != owner:
            raise DurableError(
                f"schedule {name!r} belongs to application {existing_owner!r}, "
                f"not {owner!r}; schedule names are unique across applications "
                "sharing a system database. Use a different name, or re-own the "
                "row with `dbos rename-application`."
            )
        if on_conflict == "if-changed" and _matches_existing(
            existing,
            workflow_fn=workflow_fn,
            cron=cron,
            context=context,
            timezone=timezone,
            queue=queue,
            automatic_backfill=automatic_backfill,
            owner=owner,
            shard_key=shard_key,
            queue_partition_key=queue_partition_key,
        ):
            return Schedule(name)

    entry: ScheduleInput = {
        "schedule_name": name,
        "workflow_fn": workflow_fn,
        "schedule": cron,
        "context": context,
        "automatic_backfill": automatic_backfill,
        "cron_timezone": timezone,
        "queue_name": queue,
        "shard_key": shard_key,
        "queue_partition_key": queue_partition_key,
    }
    from dbos._error import DBOSException

    try:
        if on_conflict == "error":
            dbos.create_schedule(**entry)
        else:
            dbos.apply_schedules([entry])
    except DBOSException as exc:
        raise _wrap_dbos_error(exc) from None
    return Schedule(name)


def register(
    *,
    name: str,
    workflow_name: str | None = None,
    workflow_fn: Any | None = None,
    cron: str,
    context: Any = None,
    timezone: str | None = None,
    queue: str | None = None,
    automatic_backfill: bool = False,
    on_conflict: ScheduleConflict = "if-changed",
    application_name: str | None = None,
    shard_key: str | None = None,
    queue_partition_key: str | None = None,
) -> Schedule:
    """Create or update a schedule by delegating to DBOS.

    ``on_conflict`` controls an existing schedule with the same name:

    - ``"if-changed"`` (default): keep it when the workflow, cron expression,
      context, timezone, queue, backfill setting, and owner all match;
      otherwise update its definition.
    - ``"error"``: raise :class:`DurableError`.
    - ``"ignore"``: return the existing schedule untouched.
    - ``"replace"``: always update the definition.
    """
    _validate_conflict(on_conflict)
    if workflow_fn is None and workflow_name is None:
        raise DurableError("register() requires workflow_fn or workflow_name")
    return _register_normalized(
        {
            "name": name,
            "workflow_fn": workflow_fn,
            "workflow_name": workflow_name,
            "cron": cron,
            "context": context,
            "timezone": timezone,
            "queue": queue,
            "automatic_backfill": automatic_backfill,
            "on_conflict": on_conflict,
            "application_name": application_name,
            "shard_key": shard_key,
            "queue_partition_key": queue_partition_key,
        }
    )


def normalize_entry(
    entry: Mapping[str, Any],
    *,
    default_conflict: ScheduleConflict,
) -> dict[str, Any]:
    """Normalize a DBOS-style schedule entry for DBOS or DBOSClient."""
    unknown = set(entry) - _ALLOWED_ENTRY_KEYS
    if unknown:
        names = ", ".join(sorted(unknown))
        raise DurableError(f"unknown schedule option(s): {names}")

    name = pick_option(
        "schedule_name",
        entry.get("schedule_name"),
        "name",
        entry.get("name"),
        required=True,
    )
    cron = pick_option(
        "schedule",
        entry.get("schedule"),
        "cron",
        entry.get("cron"),
        required=True,
    )
    target = entry.get("workflow_fn")
    if target is None:
        target = entry.get("target")
    workflow_name = entry.get("workflow_name")
    if target is not None and workflow_name is not None:
        raise DurableError("pass either workflow_fn= or workflow_name=, not both")
    if target is None and workflow_name is None:
        raise DurableError("schedule entry is missing workflow_fn (or workflow_name)")

    workflow_fn = None
    kind = "dbos"
    if target is not None:
        workflow_fn = _workflow_fn(target)
        kind = _target_kind(target)

    context_value = entry.get("context")
    inputs = entry.get("inputs")
    if kind == "agent":
        context = merge_context(context_value, inputs, None, allow_scalar=False)
    elif kind == "function":
        context = merge_context(context_value, inputs, None, allow_scalar=True)
    elif context_value is None and inputs is not None:
        context = inputs
    else:
        context = context_value

    timezone = pick_option(
        "cron_timezone", entry.get("cron_timezone"), "timezone", entry.get("timezone")
    )
    queue = pick_option(
        "queue_name", entry.get("queue_name"), "queue", entry.get("queue")
    )
    conflict = entry.get("on_conflict", default_conflict)
    _validate_conflict(conflict)
    return {
        "name": name,
        "workflow_fn": workflow_fn,
        "workflow_name": workflow_name,
        "workflow_class_name": entry.get("workflow_class_name"),
        "cron": cron,
        "context": context,
        "timezone": timezone,
        "queue": queue,
        "automatic_backfill": bool(entry.get("automatic_backfill", False)),
        "on_conflict": conflict,
        "application_name": entry.get("application_name"),
        "shard_key": entry.get("shard_key"),
        "object_name": entry.get("object_name"),
        "object_id": entry.get("object_id"),
        "queue_partition_key": entry.get("queue_partition_key"),
    }


def register_entry(
    entry: Mapping[str, Any],
    *,
    on_conflict: ScheduleConflict | None = None,
) -> Schedule:
    default = on_conflict or "if-changed"
    item = normalize_entry(entry, default_conflict=default)
    if on_conflict is not None:
        item["on_conflict"] = on_conflict
    return _register_normalized(item)


def apply_entries(entries: Sequence[Mapping[str, Any]]) -> list[Schedule]:
    """Create or replace a batch of schedules through DBOS."""
    normalized = [
        normalize_entry(entry, default_conflict="replace") for entry in entries
    ]
    if not normalized:
        return []
    runtime().ensure_launched()
    for item in normalized:
        queue = item.get("queue")
        if queue is not None:
            runtime().register_queue(queue)

    owner = runtime().name
    use_client = any(
        item.get("workflow_fn") is None
        or item.get("application_name") not in (None, owner)
        for item in normalized
    )
    from dbos._error import DBOSException

    try:
        if use_client:
            client = runtime().client()
            desired = [
                _client_schedule(
                    name=str(item["name"]),
                    workflow_fn=item.get("workflow_fn"),
                    workflow_name=item.get("workflow_name"),
                    cron=str(item["cron"]),
                    context=item.get("context"),
                    timezone=item.get("timezone"),
                    queue=item.get("queue"),
                    automatic_backfill=bool(item.get("automatic_backfill", False)),
                    owner=item.get("application_name") or owner,
                    shard_key=item.get("shard_key"),
                    queue_partition_key=item.get("queue_partition_key"),
                    workflow_class_name=item.get("workflow_class_name"),
                    object_name=item.get("object_name"),
                    object_id=item.get("object_id"),
                )
                for item in normalized
            ]
            client.apply_schedules(desired)
        else:
            dbos_entries: list[ScheduleInput] = [
                {
                    "schedule_name": str(item["name"]),
                    "workflow_fn": item["workflow_fn"],
                    "schedule": str(item["cron"]),
                    "context": item.get("context"),
                    "automatic_backfill": bool(item.get("automatic_backfill", False)),
                    "cron_timezone": item.get("timezone"),
                    "queue_name": item.get("queue"),
                    "shard_key": item.get("shard_key"),
                    "queue_partition_key": item.get("queue_partition_key"),
                }
                for item in normalized
            ]
            _dbos().apply_schedules(dbos_entries)
    except DBOSException as exc:
        raise _wrap_dbos_error(exc) from None
    return [Schedule(str(item["name"])) for item in normalized]


async def register_entry_async(
    entry: Mapping[str, Any],
    *,
    on_conflict: ScheduleConflict | None = None,
) -> Schedule:
    """Async variant of :func:`register_entry`."""
    import asyncio

    default = on_conflict or "if-changed"
    item = normalize_entry(entry, default_conflict=default)
    if on_conflict is not None:
        item["on_conflict"] = on_conflict
    conflict = str(item.get("on_conflict", "if-changed"))
    if (
        conflict == "error"
        and item.get("workflow_fn") is not None
        and item.get("application_name") in (None, runtime().name)
    ):
        await asyncio.to_thread(runtime().ensure_launched)
        queue = item.get("queue")
        if queue is not None:
            await asyncio.to_thread(runtime().register_queue, queue)
        from dbos._error import DBOSException

        try:
            await _dbos().create_schedule_async(
                schedule_name=str(item["name"]),
                workflow_fn=item["workflow_fn"],
                schedule=str(item["cron"]),
                context=item.get("context"),
                automatic_backfill=bool(item.get("automatic_backfill", False)),
                cron_timezone=item.get("timezone"),
                queue_name=item.get("queue"),
                shard_key=item.get("shard_key"),
                queue_partition_key=item.get("queue_partition_key"),
            )
        except DBOSException as exc:
            raise _wrap_dbos_error(exc) from None
        return Schedule(str(item["name"]))
    return await asyncio.to_thread(_register_normalized, item)


async def apply_entries_async(entries: Sequence[Mapping[str, Any]]) -> list[Schedule]:
    """Async variant of :func:`apply_entries`."""
    normalized = [
        normalize_entry(entry, default_conflict="replace") for entry in entries
    ]
    if not normalized:
        return []
    import asyncio

    await asyncio.to_thread(runtime().ensure_launched)
    for item in normalized:
        queue = item.get("queue")
        if queue is not None:
            await asyncio.to_thread(runtime().register_queue, queue)

    owner = runtime().name
    use_client = any(
        item.get("workflow_fn") is None
        or item.get("application_name") not in (None, owner)
        for item in normalized
    )
    from dbos._error import DBOSException

    try:
        if use_client:
            client = runtime().client()
            desired = [
                _client_schedule(
                    name=str(item["name"]),
                    workflow_fn=item.get("workflow_fn"),
                    workflow_name=item.get("workflow_name"),
                    cron=str(item["cron"]),
                    context=item.get("context"),
                    timezone=item.get("timezone"),
                    queue=item.get("queue"),
                    automatic_backfill=bool(item.get("automatic_backfill", False)),
                    owner=item.get("application_name") or owner,
                    shard_key=item.get("shard_key"),
                    queue_partition_key=item.get("queue_partition_key"),
                    workflow_class_name=item.get("workflow_class_name"),
                    object_name=item.get("object_name"),
                    object_id=item.get("object_id"),
                )
                for item in normalized
            ]
            await client.apply_schedules_async(desired)
        else:
            dbos_entries: list[ScheduleInput] = [
                {
                    "schedule_name": str(item["name"]),
                    "workflow_fn": item["workflow_fn"],
                    "schedule": str(item["cron"]),
                    "context": item.get("context"),
                    "automatic_backfill": bool(item.get("automatic_backfill", False)),
                    "cron_timezone": item.get("timezone"),
                    "queue_name": item.get("queue"),
                    "shard_key": item.get("shard_key"),
                    "queue_partition_key": item.get("queue_partition_key"),
                }
                for item in normalized
            ]
            await _dbos().apply_schedules_async(dbos_entries)
    except DBOSException as exc:
        raise _wrap_dbos_error(exc) from None
    return [Schedule(str(item["name"])) for item in normalized]


class Schedule:
    """A recurring durable execution registered with DBOS.

    Example:
        >>> import dspy
        >>> from dspy_agent_tools import Durable
        >>> agent = Durable(dspy.ReAct("question -> answer", tools=[]), name="research")
        >>> schedule = agent.schedule(cron="0 8 * * *", question="What is new?")
        >>> schedule.pause()
        >>> schedule.trigger().result()
        >>> schedule.delete()
    """

    def __init__(self, name: str) -> None:
        self.name = name

    @classmethod
    def get(cls, name: str) -> Schedule:
        """Return a handle for an existing schedule."""
        return cls(name)

    def __repr__(self) -> str:
        return f"Schedule(name={self.name!r})"

    def _client(self) -> DBOSClient:
        return runtime().client()

    def info(self) -> dict[str, Any]:
        """Return the schedule row from the DBOS system database."""
        schedule = self._client().get_schedule(self.name)
        if schedule is None:
            raise DurableError(f"no schedule named {self.name!r}")
        return dict(schedule)

    def pause(self) -> Schedule:
        """Stop firing until :meth:`resume`."""
        self._client().pause_schedule(self.name)
        return self

    def resume(self) -> Schedule:
        """Resume a paused schedule."""
        self._client().resume_schedule(self.name)
        return self

    def trigger(self) -> Run:
        """Run the schedule once now and return its :class:`Run`."""
        handle = self._client().trigger_schedule(self.name)
        from .run import Run

        return Run(handle.get_workflow_id())

    def backfill(self, start: Any, end: Any) -> list[Run]:
        """Queue runs for schedule fire times in ``[start, end)``."""
        handles = self._client().backfill_schedule(self.name, start, end)
        from .run import Run

        return [Run(handle.get_workflow_id()) for handle in handles]

    def runs(self, **filters: Any) -> list[Run]:
        """List runs enqueued by this schedule."""
        from .run import Run

        filters["schedule_name"] = self.name
        return Run.list_runs(**filters)

    def delete(self) -> None:
        """Delete the schedule."""
        self._client().delete_schedule(self.name)
