"""Durable execution for DSPy agents and tools.

``Durable`` wraps an existing ``dspy.Module`` (or a plain Python function) in a
DBOS workflow, turns every predictor call and tool call into a checkpointed
step, and exposes the resulting run through :class:`Run`. ``Human`` adds
persisted approvals and questions to either ordinary Python or an agent's tool
list.

DBOS is an optional dependency. Importing :mod:`dspy_agent_tools` does not
import it; the first ``Durable(...)`` (or ``Run.get``) call raises an
``ImportError`` naming the extra to install::

    uv add "dspy-agent-tools[dbos]"
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from ._dbos import has_dbos_extra, has_dbos_with_dspy
from .agent import Durable, DurableAgent
from .events import ApprovalRequest, Event, EventType, QuestionRequest
from .exceptions import (
    DuplicateAgentName,
    DurableError,
    DurableExecutionError,
    HumanInputRequired,
    HumanTimeout,
    NotInWorkflow,
)
from .function import DurableFunction
from .human import Human
from .run import Run
from .schedule import Schedule
from .serializer import CloudpickleSerializer
from .worker import Worker

if TYPE_CHECKING:
    from .class_module import DurableClassModule as DurableClassModule
    from .dspy_module import DurableObjectModule as DurableObjectModule

__all__ = [
    "ApprovalRequest",
    "CloudpickleSerializer",
    "DuplicateAgentName",
    "Durable",
    "DurableAgent",
    "DurableError",
    "DurableExecutionError",
    "DurableFunction",
    "Event",
    "EventType",
    "Human",
    "HumanInputRequired",
    "HumanTimeout",
    "NotInWorkflow",
    "QuestionRequest",
    "Run",
    "Schedule",
    "Worker",
]

if has_dbos_extra():
    __all__.append("DurableObjectModule")
if has_dbos_with_dspy():
    __all__.append("DurableClassModule")


def __getattr__(name: str) -> Any:
    if name == "DurableObjectModule":
        from .dspy_module import DurableObjectModule

        return DurableObjectModule
    if name == "DurableClassModule":
        from .class_module import DurableClassModule

        return DurableClassModule
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
