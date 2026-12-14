"""Resolve the host package's requirements for the guest environment."""

from __future__ import annotations

from collections.abc import Collection
from importlib.metadata import PackageNotFoundError
from importlib.metadata import requires as distribution_requires

from .archives import _pin_requirement
from .constants import _EXTRA_MARKER


def _pinned_requirements(extras: Collection[str] = ()) -> list[str]:
    """Return core and selected-extra requirements pinned to host versions."""
    try:
        declared = distribution_requires("dspy-agent-tools") or []
    except PackageNotFoundError:  # pragma: no cover - installed package
        return []
    selected: list[str] = []
    for raw in declared:
        base, _, marker = raw.partition(";")
        extra = _EXTRA_MARKER.search(marker)
        if extra is None or extra.group(1) in extras:
            selected.append(_pin_requirement(base))
    return selected


__all__ = ["_pinned_requirements"]
