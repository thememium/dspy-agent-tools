"""Backend protocol shared by Dogwood and future authorization engines.

A backend owns policy-language parsing, validation, and stateful evaluation.
The wrapper only binds tool arguments, supplies trusted identity, applies
enforcement mode, and records audit. Adding a provider therefore means
implementing :class:`PolicyBackend` and :class:`BackendSession`; tool wrapping
and Toolbox integration stay unchanged.
"""

from __future__ import annotations

from typing import Any, Protocol

from ..bundle import PolicyBundle
from ..models import (
    BackendCapabilities,
    BackendDecision,
    PolicyEvent,
    PolicyRequest,
    PolicyScope,
)


class BackendSession(Protocol):
    """Stateful authorization view for one trusted scope.

    ``authorize`` decides one request. ``observe`` submits outcome evidence for
    backends that support it; backends that cannot must set
    ``capabilities.observes_outcomes = False``. ``authorize_async`` is optional:
    a backend that performs remote I/O should implement it so an event loop is
    never blocked.
    """

    def authorize(self, request: PolicyRequest) -> BackendDecision: ...

    def observe(self, event: PolicyEvent) -> None: ...

    def close(self) -> None: ...


class PolicyBackend(Protocol):
    """A policy language adapter.

    ``validate`` runs once when :class:`~dspy_agent_tools.Policy` is built.
    ``open`` creates a fresh stateful session for one scope; separate sessions
    must not share temporal history.
    """

    name: str
    capabilities: BackendCapabilities

    def validate(self, bundle: PolicyBundle) -> tuple[str, ...]: ...

    def open(self, bundle: PolicyBundle, scope: PolicyScope) -> BackendSession: ...

    # Optional: a backend may supply its language's default action naming.
    # ``Policy`` falls back to the bare tool name when this is absent.


def check_backend(backend: Any) -> PolicyBackend:
    """Validate the duck-typed backend surface and return it."""
    from ..exceptions import PolicyConfigurationError

    missing = [
        name
        for name in ("name", "capabilities", "validate", "open")
        if not hasattr(backend, name)
    ]
    if missing:
        raise PolicyConfigurationError(
            f"policy backend {type(backend).__name__} is missing: " + ", ".join(missing)
        )
    if not isinstance(backend.name, str) or not backend.name:
        raise PolicyConfigurationError("policy backend.name must be a non-empty string")
    return backend
