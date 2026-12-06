"""Durable binding for an optional :class:`~dspy_agent_tools.Policy`.

The durable layer supplies a stable session id (the workflow id) and trusted
principal/resource, while the policy wrapper still owns argument binding,
authorization, audit, and backend state. Policy-aware tool steps checkpoint
their request and decision so a fresh process can rebuild request-only backend
history during replay.
"""

from __future__ import annotations

from collections.abc import Callable, Generator
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any

from ..policy.exceptions import PolicyConfigurationError
from .tool import is_durable_tool, is_workflow_tool


def _policy_marker(target: Any) -> Any:
    return getattr(getattr(target, "func", target), "__policy_wrapper__", None)


@dataclass(frozen=True)
class PolicyBinding:
    """Trusted scope configuration for one durable workflow."""

    policy: Any
    principal: str | None
    resource: str | None
    tenant: str | None
    scope_factory: Callable[[str, dict[str, Any]], Any] | None = None

    @contextmanager
    def session(self, run_id: str | None, inputs: dict[str, Any]) -> Generator[Any]:
        """Enter the per-run policy session at the workflow body."""
        if not run_id:
            raise PolicyConfigurationError(
                "a durable policy session requires an active workflow id"
            )
        if self.scope_factory is not None:
            scope = self.scope_factory(run_id, inputs)
        else:
            from ..policy.models import PolicyScope

            scope = PolicyScope(
                session_id=run_id,
                principal=self.principal or "",
                resource=self.resource or "",
                tenant_id=self.tenant,
            )
        try:
            session_id = scope.session_id
            principal = scope.principal
            resource = scope.resource
            tenant_id = scope.tenant_id
        except AttributeError as exc:  # pragma: no cover - defensive
            raise PolicyConfigurationError(
                f"policy_scope must return a PolicyScope-like object: {exc}"
            ) from exc
        with self.policy.session(
            session_id,
            principal=principal,
            resource=resource,
            tenant_id=tenant_id,
        ) as session:
            yield session

    def protect(self, tool: Any, name: str) -> Any:
        """Return a policy-protected tool, or fail closed on unsafe ordering."""
        marker = _policy_marker(tool)
        if marker is not None:
            if marker is not self.policy:
                raise PolicyConfigurationError(
                    f"tool {name!r} is protected by a different Policy"
                )
            return tool
        target = getattr(tool, "func", tool)
        if getattr(target, "__human__", None) is not None:
            raise PolicyConfigurationError(
                f"Human tool {name!r} has no policy-protected leaf; build it "
                "with policy.require_human(tool) so approval precedes policy"
            )
        if is_durable_tool(tool) or is_durable_tool(target):
            raise PolicyConfigurationError(
                f"tool {name!r} was checkpointed before policy wrapping; use "
                "Durable(policy=...) on an unwrapped tool or Policy.wrap(tool) "
                "before Durable.tool"
            )
        if is_workflow_tool(tool) or is_workflow_tool(target):
            raise PolicyConfigurationError(
                f"workflow-level tool {name!r} cannot be policy-protected"
            )
        return self.policy.wrap(tool, name=name)


def build_binding(
    policy: Any | None,
    *,
    name: str,
    tenant: str | None,
    policy_scope: Callable[[str, dict[str, Any]], Any] | None = None,
    policy_principal: str | None = None,
    policy_resource: str | None = None,
) -> PolicyBinding | None:
    """Validate and normalize durable policy scope configuration."""
    options = (policy_scope, policy_principal, policy_resource)
    if policy is None:
        if any(option is not None for option in options):
            raise PolicyConfigurationError(
                "policy_scope/policy_principal/policy_resource require policy="
            )
        return None
    if not callable(getattr(policy, "session", None)) or not callable(
        getattr(policy, "wrap", None)
    ):
        raise PolicyConfigurationError(
            "policy= must be a dspy_agent_tools.Policy instance"
        )
    if policy_scope is not None and not callable(policy_scope):
        raise PolicyConfigurationError("policy_scope must be callable")
    if policy_principal is not None and (
        not isinstance(policy_principal, str) or not policy_principal.strip()
    ):
        raise PolicyConfigurationError("policy_principal must be a non-empty string")
    if policy_resource is not None and (
        not isinstance(policy_resource, str) or not policy_resource.strip()
    ):
        raise PolicyConfigurationError("policy_resource must be a non-empty string")
    default = getattr(policy, "default_scope", None)
    principal = policy_principal or (default.principal if default is not None else None)
    resource = policy_resource or (default.resource if default is not None else None)
    if policy_scope is None and (principal is None or resource is None):
        raise PolicyConfigurationError(
            f"durable agent {name!r} needs policy_principal=/policy_resource= "
            "or policy_scope= (or a Policy(default_scope=...)); trusted identity "
            "is never inferred from model output"
        )
    return PolicyBinding(
        policy=policy,
        principal=principal,
        resource=resource,
        tenant=(
            tenant
            if tenant is not None
            else (default.tenant_id if default is not None else None)
        ),
        scope_factory=policy_scope,
    )
