"""Grouped configuration objects for :class:`~.sandbox.Sandbox`.

The wrapper keeps the two common sources flat — ``image=`` for an OCI
reference and ``dockerfile=`` for a local build — and groups everything else
that needs several related fields into small frozen dataclasses.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .constants import (
    _DEFAULT_PYTHON,
    _DEFAULT_SETUP_TIMEOUT,
    _HOST_VERSION,
    _SYSTEM_PACKAGES,
)
from .requirements import _pinned_requirements

Cert = bytes | bytearray | str | Path
DEFAULT_DOCKERFILE = Path(__file__).with_name("Dockerfile")


def _default_build_args() -> dict[str, str]:
    """Build args that match the host Python and installed package versions."""
    return {
        "PYTHON_VERSION": f"{_HOST_VERSION[0]}.{_HOST_VERSION[1]}",
        "GUEST_SYSTEM_PACKAGES": " ".join(sorted(_SYSTEM_PACKAGES["bash"]["apt"])),
        "GUEST_REQUIREMENTS": " ".join(_pinned_requirements()),
    }


@dataclass(frozen=True, slots=True)
class Build:
    """A local Docker build imported into microsandbox's image cache.

    ``context`` defaults to the Dockerfile's directory. The image tag is
    derived from the Dockerfile bytes, context path, build args, target, and
    platform unless ``tag`` is supplied. ``no_cache`` skips both the
    microsandbox image cache and Docker's layer cache.
    """

    dockerfile: str | Path
    context: str | Path | None = None
    args: Mapping[str, str] = field(default_factory=dict)
    target: str | None = None
    platform: str | None = None
    tag: str | None = None
    no_cache: bool = False

    @classmethod
    def default(cls) -> Build:
        """Build the packaged default guest image for the current host.

        The recipe installs the bash/search system tools and pins the host's
        Python version and core dependency versions. Use
        :data:`DEFAULT_DOCKERFILE` to inspect or copy the Dockerfile for a
        custom image.
        """
        return cls(dockerfile=DEFAULT_DOCKERFILE, args=_default_build_args())


@dataclass(frozen=True, slots=True)
class Registry:
    """Credentials and transport settings for pulling an OCI image.

    ``auth`` accepts ``microsandbox.RegistryAuth``, ``(username, password)``,
    or ``{"username": ..., "password": ...}``. ``None`` discovers credentials
    from Docker's configuration and credential helpers, falling back to
    anonymous access.
    """

    auth: Any = None
    insecure: bool = False
    ca_certs: Sequence[Cert] | Cert = ()


@dataclass(frozen=True, slots=True)
class Secret:
    """One credential the guest may use without receiving its value.

    ``env`` names the guest environment variable. When ``value`` is ``None``
    the host variable of the same name is read on the first tool call.
    ``allow`` lists the hosts that may receive the real value; microsandbox
    replaces the guest's placeholder only at those destinations. ``substitution``
    accepts a ``microsandbox.SecretSubstitution`` or a mapping with ``headers``,
    ``header_fields``, ``query``, and ``body`` fields.
    """

    env: str
    value: str | None = None
    allow: Sequence[str] = ()
    allow_placeholder_for: Sequence[str] = ()
    placeholder: str | None = None
    require_tls_identity: bool = True
    violation_action: Any = None
    substitution: Any = None


@dataclass(frozen=True, slots=True)
class Provisioning:
    """How the guest Python environment is prepared on the first call."""

    python: str = _DEFAULT_PYTHON
    allow_python_mismatch: bool = False
    packages: Sequence[str] = ()
    system_packages: Sequence[str] = ()
    extras: Sequence[str] = ()
    setup: Sequence[str] = ()
    install_package: bool = True
    install_dependencies: bool = True
    install_system_dependencies: bool = True
    timeout: float = _DEFAULT_SETUP_TIMEOUT


__all__ = [
    "DEFAULT_DOCKERFILE",
    "Build",
    "Provisioning",
    "Registry",
    "Secret",
]
