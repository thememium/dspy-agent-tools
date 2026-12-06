"""Public policy data models and the backend protocol payloads."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class PolicyScope:
    """Trusted identity supplied by application code, never by the model.

    ``principal`` and ``resource`` may be plain identifiers or fully typed
    entity UIDs such as ``Agent::OAuthUser::"alice"``. A backend decides how to
    format untyped values for its own policy language.
    """

    session_id: str
    principal: str
    resource: str
    tenant_id: str | None = None

    def __post_init__(self) -> None:
        for name in ("session_id", "principal", "resource"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"PolicyScope.{name} must be a non-empty string")
        if self.tenant_id is not None and not self.tenant_id.strip():
            raise ValueError("PolicyScope.tenant_id must be non-empty or None")

    def key(self) -> tuple[str, str, str, str]:
        """Return the isolation key for the backend session registry."""
        return (
            self.tenant_id or "",
            self.session_id,
            self.principal,
            self.resource,
        )


@dataclass(frozen=True)
class PolicyRequest:
    """One canonical authorization request at the tool boundary."""

    action: str
    principal: str
    resource: str
    input: Mapping[str, Any]
    scope: PolicyScope
    tool: str
    operation_id: str
    timestamp: float
    tenant_id: str | None = None


@dataclass(frozen=True)
class PolicyEvent:
    """Outcome or lifecycle evidence submitted after a decision.

    Backends may ignore events they do not model. ``outcome`` is ``success``,
    ``failure``, or ``unknown``; it must not be inferred from transport status.
    """

    kind: str
    tool: str
    operation_id: str
    scope: PolicyScope
    timestamp: float
    input: Mapping[str, Any] = field(default_factory=dict)
    output: Any = None
    error: str | None = None
    outcome: str = "unknown"
    tenant_id: str | None = None


@dataclass(frozen=True)
class BackendDecision:
    """A raw backend decision before the wrapper applies ``mode``."""

    allowed: bool
    decision: str | None = None
    reasons: tuple[str, ...] = ()
    diagnostics: tuple[str, ...] = ()
    metadata: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class PolicyDecision:
    """The effective decision after applying enforce or log-only mode."""

    allowed: bool
    policy_hash: str
    mode: str
    decision: str | None = None
    reasons: tuple[str, ...] = ()
    diagnostics: tuple[str, ...] = ()
    would_have_denied: bool = False
    policy_allowed: bool | None = None

    @property
    def denied(self) -> bool:
        """Return whether the wrapper blocked the call."""
        return not self.allowed

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-friendly description for audit and observations."""
        return {
            "allowed": self.allowed,
            "decision": self.decision,
            "mode": self.mode,
            "policy_hash": self.policy_hash,
            "reasons": list(self.reasons),
            "diagnostics": list(self.diagnostics),
            "would_have_denied": self.would_have_denied,
            "policy_allowed": self.policy_allowed,
        }


@dataclass(frozen=True)
class BackendCapabilities:
    """What a backend can actually enforce.

    ``observes_outcomes`` is false when the backend only decides request
    events. Policies that depend on completed outputs then have to encode the
    outcome in the request payload on the next call.
    """

    observes_outcomes: bool = False
    observes_events: bool = False
    temporal: bool = False
    supports_providers: bool = False
    replayable: bool = False
    async_native: bool = False
