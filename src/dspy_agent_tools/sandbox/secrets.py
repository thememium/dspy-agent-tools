"""Resolve the wrapper's ``secrets`` option into microsandbox secret entries."""

from __future__ import annotations

import os
from collections.abc import Mapping, Sequence
from typing import Any

from .config import Secret
from .errors import SandboxError

_FIELDS = frozenset(
    {
        "env",
        "value",
        "allow",
        "allow_placeholder_for",
        "placeholder",
        "require_tls_identity",
        "violation_action",
        "substitution",
    }
)
_ALIASES = {
    "env_var": "env",
    "allowed_hosts": "allow",
    "passthrough": "allow_placeholder_for",
}
_SUBSTITUTION_FIELDS = frozenset({"headers", "header_fields", "query", "body"})
_ACTIONS = ("block", "block-and-log", "block-and-terminate")


def _strings(value: Any) -> tuple[str, ...]:
    """Treat a bare string as one item, not an iterable of characters."""
    return (value,) if isinstance(value, str) else tuple(value)


def _secret_spec(value: Any) -> Secret | Any:
    """Normalize one mapping into :class:`Secret`; pass native entries through."""
    if isinstance(value, Secret):
        return value
    if not isinstance(value, Mapping):
        if hasattr(value, "env_var") and hasattr(value, "value"):
            return value
        raise TypeError(
            "Sandbox secrets must be Secret instances, mappings, or "
            f"microsandbox.SecretEntry objects; got {type(value).__name__}"
        )
    data = dict(value)
    for alias, field in _ALIASES.items():
        if alias not in data:
            continue
        if field in data:
            raise ValueError(
                f"Use either {alias!r} or {field!r} in a sandbox secret, not both"
            )
        data[field] = data.pop(alias)
    unknown = set(data) - _FIELDS
    if unknown:
        raise ValueError(
            "Unknown Sandbox secret option(s): " + ", ".join(sorted(unknown))
        )
    return Secret(**data)


def _secret_specs(value: Any) -> tuple[Secret | Any, ...]:
    """Normalize ``secrets=`` into secret specs, validating their shape."""
    if value is None:
        return ()
    if isinstance(value, (str, bytes, bytearray)):
        raise TypeError(
            "Sandbox secrets must be Secret instances or mappings, not "
            f"{type(value).__name__}"
        )
    if isinstance(value, (Secret, Mapping)):
        return (_secret_spec(value),)
    if isinstance(value, Sequence):
        return tuple(_secret_spec(item) for item in value)
    return (_secret_spec(value),)


def _substitution(value: Any, SecretSubstitution: Any) -> Any:
    if value is None or isinstance(value, SecretSubstitution):
        return value
    if not isinstance(value, Mapping):
        raise TypeError(
            "Sandbox secret substitution must be a SecretSubstitution or a "
            f"mapping; got {type(value).__name__}"
        )
    data = dict(value)
    unknown = set(data) - _SUBSTITUTION_FIELDS
    if unknown:
        raise ValueError(
            "Unknown Sandbox secret substitution option(s): "
            + ", ".join(sorted(unknown))
        )
    if "header_fields" in data:
        data["header_fields"] = _strings(data["header_fields"])
    return SecretSubstitution(**data)


def _action(value: Any, ViolationAction: Any, field: str) -> Any:
    if value is None or not isinstance(value, str):
        return value
    try:
        return ViolationAction(value)
    except ValueError as exc:
        raise ValueError(
            f"Sandbox {field} must be one of {', '.join(_ACTIONS)}; got {value!r}"
        ) from exc


def _entry(
    value: Secret | Any,
    SecretFactory: Any,
    SecretEntry: Any,
    SecretSubstitution: Any,
    ViolationAction: Any,
) -> Any:
    if isinstance(value, SecretEntry):
        return value
    if not isinstance(value, Secret):
        raise TypeError(
            "Sandbox secrets must be Secret instances, mappings, or "
            f"microsandbox.SecretEntry objects; got {type(value).__name__}"
        )
    env = value.env
    if not isinstance(env, str) or not env:
        raise ValueError("Sandbox secret env must be a non-empty string")
    raw = value.value
    if raw is None:
        try:
            raw = os.environ[env]
        except KeyError as exc:
            raise SandboxError(
                f"Sandbox secret {env!r} has no value and is not set in the "
                "host environment"
            ) from exc
    return SecretFactory.env(
        env,
        value=raw,
        allow=_strings(value.allow),
        allow_placeholder_for=_strings(value.allow_placeholder_for),
        placeholder=value.placeholder,
        require_tls_identity=bool(value.require_tls_identity),
        violation_action=_action(
            value.violation_action, ViolationAction, "secret violation_action"
        ),
        substitution=_substitution(value.substitution, SecretSubstitution),
    )


def _secrets_option(
    specs: Sequence[Secret | Any], violation_action: Any
) -> tuple[list[Any] | None, Any | None]:
    """Build ``Sandbox.create`` values from normalized secret specs.

    Host environment variables are read here, on the first call, so a missing
    value fails before the microVM starts.
    """
    if not specs and violation_action is None:
        return None, None
    from microsandbox import Secret as SecretFactory
    from microsandbox import SecretEntry, SecretSubstitution, ViolationAction

    entries = [
        _entry(spec, SecretFactory, SecretEntry, SecretSubstitution, ViolationAction)
        for spec in specs
    ]
    action = _action(violation_action, ViolationAction, "secret_violation_action")
    return entries or None, action


__all__ = ["_secret_specs", "_secrets_option"]
