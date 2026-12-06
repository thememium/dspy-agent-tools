"""Backend discovery for the policy wrapper.

Two extension routes:

1. Pass a backend object directly: ``Policy(..., backend=MyBackend())``.
2. Publish an entry point in the ``dspy_agent_tools.policy.backends`` group.
   The entry point must load to a zero-argument factory returning an object
   implementing :class:`~dspy_agent_tools.policy.backends.base.PolicyBackend`.

A ``"module:attribute"`` string also loads a factory directly, which keeps
tests and applications from needing installed package metadata.
"""

from __future__ import annotations

from importlib import import_module
from importlib.metadata import entry_points
from typing import Any

from ..exceptions import PolicyConfigurationError
from .base import BackendSession, PolicyBackend, check_backend

ENTRY_POINT_GROUP = "dspy_agent_tools.policy.backends"
_BUILTIN = {
    "dogwood": "dspy_agent_tools.policy.backends.dogwood:DogwoodBackend",
}


def load_backend(spec: Any, options: dict[str, Any] | None = None) -> PolicyBackend:
    """Resolve a backend name, entry point, factory path, or object."""
    options = dict(options or {})
    if not isinstance(spec, str):
        if options:
            raise PolicyConfigurationError(
                "backend_options apply only to named or factory backends"
            )
        return check_backend(spec)

    factory = _factory(spec)
    try:
        backend = factory(**options) if options else factory()
    except PolicyConfigurationError:
        raise
    except Exception as exc:
        raise PolicyConfigurationError(
            f"cannot construct policy backend {spec!r}: {exc}"
        ) from exc
    return check_backend(backend)


def _factory(spec: str) -> Any:
    if ":" in spec:
        module_name, _, attribute = spec.partition(":")
        try:
            factory = getattr(import_module(module_name), attribute)
        except (ImportError, AttributeError) as exc:
            raise PolicyConfigurationError(
                f"cannot load policy backend factory {spec!r}: {exc}"
            ) from exc
        return _callable(factory, spec)

    if spec in _BUILTIN:
        return _factory(_BUILTIN[spec])

    matches = [
        entry for entry in entry_points(group=ENTRY_POINT_GROUP) if entry.name == spec
    ]
    if not matches:
        known = ", ".join(sorted(_BUILTIN))
        raise PolicyConfigurationError(
            f"unknown policy backend {spec!r}; built in: {known}; installed "
            f"entry points: {ENTRY_POINT_GROUP}"
        )
    if len(matches) > 1:
        raise PolicyConfigurationError(
            f"multiple policy backends named {spec!r} are installed"
        )
    try:
        factory = matches[0].load()
    except Exception as exc:
        raise PolicyConfigurationError(
            f"cannot load policy backend {spec!r}: {exc}"
        ) from exc
    return _callable(factory, spec)


def _callable(factory: Any, spec: str) -> Any:
    if not callable(factory):
        raise PolicyConfigurationError(
            f"policy backend {spec!r} did not resolve to a callable factory"
        )
    return factory


__all__ = [
    "ENTRY_POINT_GROUP",
    "BackendSession",
    "PolicyBackend",
    "load_backend",
]
