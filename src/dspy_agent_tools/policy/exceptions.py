"""Errors raised by the policy enforcement layer."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .models import PolicyDecision


class PolicyError(RuntimeError):
    """Base error for policy loading, sessions, and enforcement."""


class PolicyConfigurationError(PolicyError):
    """A policy bundle, backend, or wrapper option is not usable."""


class PolicySchemaError(PolicyConfigurationError):
    """A policy bundle failed native schema validation."""


class PolicyBackendError(PolicyError):
    """An authorization backend was unavailable or returned an invalid answer.

    This is never a deny. Callers fail closed before the tool executes.
    """


class PolicySessionError(PolicyError):
    """No trusted session exists, sessions were mixed, or a session is unhealthy."""


class PolicyAuditError(PolicyError):
    """A required audit record could not be written before execution."""


class PolicyDenied(PolicyError):
    """The policy engine denied a tool call; the tool did not execute."""

    def __init__(self, tool: str, decision: PolicyDecision) -> None:
        self.tool = tool
        self.decision = decision
        reasons = "; ".join(decision.reasons) or "no permit matched"
        super().__init__(f"policy denied {tool!r}: {reasons}")

    def to_dict(self) -> dict[str, Any]:
        """Return the stable observation shape used by ``on_denied='return'``."""
        decision = self.decision
        return {
            "error": "policy_denied",
            "tool": self.tool,
            "allowed": decision.allowed,
            "decision": decision.decision,
            "mode": decision.mode,
            "policy_hash": decision.policy_hash,
            "reasons": list(decision.reasons),
            "diagnostics": list(decision.diagnostics),
        }

    def __reduce__(self) -> tuple[Any, ...]:
        return (type(self), (self.tool, self.decision))
