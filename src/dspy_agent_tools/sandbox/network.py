"""Resolve the wrapper's ``network`` option into a microsandbox policy."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

_PROFILE_NAMES = ("public", "private", "host")
_NONE_NAMES = frozenset({"none", "off", "blocked", "disabled"})
_ALL_NAMES = frozenset({"all", "any", "unrestricted", "allow_all"})


def _profile(value: Any, NetworkProfile: Any) -> Any:
    if isinstance(value, NetworkProfile):
        return value
    if isinstance(value, str):
        name = value.strip().lower()
        if name in _PROFILE_NAMES:
            return NetworkProfile(name)
    raise ValueError(
        "Sandbox network profile must be public, private, or host; "
        f"got {value!r}"
    )


def _network_option(value: Any, Network: Any, NetworkProfile: Any) -> Any:
    """Return the microsandbox ``Network`` config for ``value``.

    ``False`` and ``None`` return ``None``: the wrapper creates the VM with the
    platform default so provisioning can install dependencies, then
    :class:`Sandbox` decides whether to isolate the worker. Every other value
    becomes a native policy on the VM.
    """
    if value is None or value is False:
        return None
    if value is True:
        return Network.from_profiles(NetworkProfile.PUBLIC)
    if isinstance(value, Network):
        return value
    if isinstance(value, str):
        name = value.strip().lower()
        if name in _NONE_NAMES:
            return Network.none()
        if name in _ALL_NAMES:
            return Network.allow_all()
        return Network.from_profiles(_profile(value, NetworkProfile))
    if isinstance(value, Sequence) and not isinstance(
        value, (str, bytes, bytearray)
    ):
        profiles = tuple(_profile(item, NetworkProfile) for item in value)
        if not profiles:
            return Network.none()
        return Network.from_profiles(*profiles)
    raise TypeError(
        "Sandbox network must be a bool, a microsandbox Network, a "
        "NetworkProfile, a profile name, or a sequence of profiles; "
        f"got {type(value).__name__}"
    )


__all__ = ["_network_option"]
