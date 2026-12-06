"""Runtime policy enforcement for DSPy agent tools.

``Policy`` loads a native policy bundle, wraps sync and async tools or a
``Toolbox`` catalog, and enforces a backend decision at the exact execution
boundary. Dogwood is the built-in backend; the backend protocol is independent
so another engine can be added without changing tool code::

    from dspy_agent_tools import Policy, read_file

    policy = Policy.from_directory("./policies")
    safe_read = policy.wrap(read_file)

    with policy.session("conversation-1", principal="dev-42", resource="repo"):
        safe_read(path="README.md")

``dogwood-py`` is an optional dependency. Importing this package does not load
it; constructing a ``Policy`` with the Dogwood backend raises an actionable
error if the extra is missing.
"""

from __future__ import annotations

from .backends import BackendSession, PolicyBackend, load_backend
from .bundle import PolicyBundle
from .exceptions import (
    PolicyAuditError,
    PolicyBackendError,
    PolicyConfigurationError,
    PolicyDenied,
    PolicyError,
    PolicySchemaError,
    PolicySessionError,
)
from .models import (
    BackendCapabilities,
    BackendDecision,
    PolicyDecision,
    PolicyEvent,
    PolicyRequest,
    PolicyScope,
)
from .policy import Policy
from .session import PolicySession

__all__ = [
    "BackendCapabilities",
    "BackendDecision",
    "BackendSession",
    "Policy",
    "PolicyAuditError",
    "PolicyBackend",
    "PolicyBackendError",
    "PolicyBundle",
    "PolicyConfigurationError",
    "PolicyDecision",
    "PolicyDenied",
    "PolicyError",
    "PolicyEvent",
    "PolicyRequest",
    "PolicySchemaError",
    "PolicyScope",
    "PolicySession",
    "PolicySessionError",
    "load_backend",
]
