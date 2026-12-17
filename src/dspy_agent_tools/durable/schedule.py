"""Handles for persistent DBOS schedules."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Literal

from .exceptions import DurableError
from .runtime import runtime

if TYPE_CHECKING:
    from dbos import ClientScheduleInput, DBOSClient

    from .run import Run

ScheduleConflict = Literal["error", "ignore", "if-changed", "replace"]

_MATCHED_FIELDS = (
    "schedule",
    "context",
    "cron_timezone",
    "queue_name",
    "automatic_backfill",
    "application_name",
)


def register(
    *,
    name: str,
    workflow_name: str,
    cron: str,
    context: dict[str, Any] | None = None,
    timezone: str | None = None,
    queue: str | None = None,
    automatic_backfill: bool = False,
    on_conflict: ScheduleConflict = "if-changed",
    application_name: str | None = None,
) -> Schedule:
    """Create or update a schedule without failing on a normal restart.

    ``on_conflict`` controls an existing schedule with the same name:

    - ``"if-changed"`` (default): keep it when the cron expression, context,
      timezone, queue, backfill setting, and owner all match; otherwise update
      its definition.
    - ``"error"``: raise :class:`DurableError`.
    - ``"ignore"``: return the existing schedule untouched.
    - ``"replace"``: always update the definition. DBOS preserves the schedule
      ID, status, and last-fired time.
    """
    if on_conflict not in ("error", "ignore", "if-changed", "replace"):
        raise DurableError(
            f"on_conflict must be 'error', 'ignore', 'if-changed', or 'replace', "
            f"got {on_conflict!r}"
        )
    runtime().ensure_launched()
    if queue is not None:
        runtime().register_queue(queue)
    client = runtime().client()
    owner = application_name or runtime().name
    desired: ClientScheduleInput = {
        "schedule_name": name,
        "workflow_name": workflow_name,
        "schedule": cron,
        "context": context,
        "automatic_backfill": automatic_backfill,
        "cron_timezone": timezone,
        "queue_name": queue,
        "application_name": owner,
    }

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
            existing.get(field) == desired.get(field) for field in _MATCHED_FIELDS
        ):
            return Schedule(name)

    client.apply_schedules([desired])
    return Schedule(name)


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

    def delete(self) -> None:
        """Delete the schedule."""
        self._client().delete_schedule(self.name)
