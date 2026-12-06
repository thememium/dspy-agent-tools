"""Dogwood backend using the optional ``dogwood-py`` native binding.

The native authorizer is stateful: every ``authorize_request`` appends a
request event to that session's history, which is what temporal policies
observe. It does not accept response or error events, so
``capabilities.observes_outcomes`` is false. Dogwood policies in this mode must
encode completion in request fields (the upstream shopping example uses
``status``) or wait for a backend that can record outcomes.
"""

from __future__ import annotations

import re
from typing import Any

from ..bundle import PolicyBundle
from ..exceptions import (
    PolicyBackendError,
    PolicyConfigurationError,
    PolicySchemaError,
)
from ..models import (
    BackendCapabilities,
    BackendDecision,
    PolicyEvent,
    PolicyRequest,
    PolicyScope,
)
from .base import BackendSession
from .context import runtime_bundle

_QUOTED_ACTION = re.compile(r'^(.*::)"([^"]*)"$')


class DogwoodBackend:
    """Validate and run Dogwood policy sets through ``dogwood.native``."""

    name = "dogwood"
    capabilities = BackendCapabilities(
        observes_outcomes=False,
        observes_events=False,
        temporal=True,
        supports_providers=False,
        replayable=True,
        async_native=False,
    )

    def __init__(
        self,
        *,
        principal_type: str = "Agent::Principal",
        resource_type: str = "Agent::Resource",
        context_group: str = "auto",
    ) -> None:
        for value in (principal_type, resource_type):
            if not isinstance(value, str) or not value or '"' in value:
                raise PolicyConfigurationError(
                    "principal_type and resource_type must be unquoted Cedar "
                    "entity type names such as 'Agent::OAuthUser'"
                )
        self.principal_type = principal_type
        self.resource_type = resource_type
        self.context_group = context_group

    def default_action(self, tool: str) -> str:
        """Map a tool name to Cypher-free Cedar action syntax used at runtime."""
        return f"Agent::Action::{tool}"

    def validate(self, bundle: PolicyBundle) -> tuple[str, ...]:
        """Lower and validate the whole policy set once."""
        bundle = runtime_bundle(bundle, self.context_group)
        native = _native()
        names = {name for name, _ in bundle.extras}
        if "providers.json" in names:
            raise PolicyConfigurationError(
                "dogwood-py 0.0.12 does not execute provider scripts; remove "
                "providers.json or use a backend that models providers"
            )
        try:
            result = native.validate_policy(
                bundle.policy_source,
                bundle.policy_schema,
                bundle.event_schema,
            )
        except Exception as exc:
            raise PolicySchemaError(f"Dogwood policy validation failed: {exc}") from exc
        if not result.get("passed"):
            errors = result.get("errors") or ["validation failed"]
            raise PolicySchemaError(
                "Dogwood policy validation failed: " + "; ".join(map(str, errors))
            )
        return tuple(str(item) for item in result.get("warnings") or ())

    def open(self, bundle: PolicyBundle, scope: PolicyScope) -> BackendSession:
        """Create an isolated native authorizer for one trusted scope."""
        bundle = runtime_bundle(bundle, self.context_group)
        native = _native()
        try:
            authorizer = native.NativeAuthorizer(
                bundle.policy_source,
                bundle.policy_schema,
                bundle.event_schema,
            )
        except Exception as exc:
            raise PolicyBackendError(
                f"cannot open Dogwood authorizer for session "
                f"{scope.session_id!r}: {exc}"
            ) from exc
        return DogwoodSession(self, authorizer, scope)


class DogwoodSession:
    """One native authorizer with request-only history."""

    def __init__(
        self, backend: DogwoodBackend, authorizer: Any, scope: PolicyScope
    ) -> None:
        self.backend = backend
        self.authorizer = authorizer
        self.scope = scope

    def authorize(self, request: PolicyRequest) -> BackendDecision:
        action = _runtime_action(request.action)
        principal = _entity(request.principal, self.backend.principal_type, "principal")
        resource = _entity(request.resource, self.backend.resource_type, "resource")
        try:
            decision = self.authorizer.authorize_request(
                action,
                principal,
                resource,
                dict(request.input),
            )
        except Exception as exc:
            raise PolicyBackendError(
                f"Dogwood authorization failed for {request.tool!r}: {exc}"
            ) from exc
        if decision not in {"Allow", "Deny"}:
            raise PolicyBackendError(
                f"Dogwood returned an unknown decision for {request.tool!r}: "
                f"{decision!r}"
            )
        return BackendDecision(
            allowed=decision == "Allow",
            decision=decision,
        )

    def observe(self, event: PolicyEvent) -> None:
        """Dogwood 0.0.12 has no public response/error event submission."""
        del event

    def close(self) -> None:
        """Drop the native authorizer reference."""


def _native() -> Any:
    try:
        from dogwood import native
    except ImportError as exc:
        raise PolicyConfigurationError(
            "the Dogwood backend requires dogwood-py. Install it with: "
            "uv add 'dspy-agent-tools[policy]'"
        ) from exc
    if not native.available():
        raise PolicyConfigurationError(
            "dogwood-py is installed but its native Rust extension is not "
            "available on this platform; reinstall a supported wheel"
        )
    return native


def _runtime_action(action: str) -> str:
    """Dogwood's runtime API takes ``Agent::Action::Transfer``, not quoted."""
    match = _QUOTED_ACTION.fullmatch(action)
    return f"{match.group(1)}{match.group(2)}" if match else action


def _entity(value: str, entity_type: str, label: str) -> str:
    if "::" in value:
        return value
    if '"' in value:
        raise PolicyBackendError(
            f"{label} {value!r} is not a valid entity UID; pass a plain "
            f'identifier or a fully typed value like {entity_type}::"value"'
        )
    return f'{entity_type}::"{value}"'
