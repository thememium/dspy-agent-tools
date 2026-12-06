"""Resolve host mounts into guest destinations."""

from __future__ import annotations

import posixpath
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True, slots=True)
class Mount:
    """One host folder bind-mounted into the sandbox.

    ``guest`` defaults to ``workspace/<host folder name>``. Relative host
    paths resolve against the current directory; ``~`` is expanded.
    """

    host: str
    guest: str | None = None
    readonly: bool = False


def _normalized_guest(path: str) -> str:
    normalized = posixpath.normpath(path)
    if not normalized.startswith("/"):
        raise ValueError(f"Sandbox mount destination must be absolute: {path!r}")
    return normalized


def _parse_mount(value: Any, workspace: str) -> Mount:
    if isinstance(value, Mount):
        mount = value
    elif isinstance(value, (str, Path)):
        mount = Mount(str(value))
    elif isinstance(value, (tuple, list)) and len(value) in (2, 3):
        mount = Mount(value[0], value[1], value[2] if len(value) == 3 else False)
    else:
        raise TypeError(
            "mounts entries must be Mount, a host path, or "
            f"(host, guest[, readonly]); got {type(value).__name__}"
        )
    host = Path(mount.host).expanduser().resolve()
    if not host.is_dir():
        raise ValueError(f"Sandbox mount source is not a directory: {host}")
    guest = mount.guest
    if guest is None:
        guest = posixpath.join(workspace, host.name)
    return Mount(str(host), _normalized_guest(str(guest)), bool(mount.readonly))


def _resolve_mounts(mounts: Sequence[Any], workspace: str) -> tuple[Mount, ...]:
    resolved: list[Mount] = []
    seen = {workspace}
    for value in mounts:
        mount = _parse_mount(value, workspace)
        if mount.guest in seen:
            raise ValueError(f"Duplicate sandbox mount destination: {mount.guest}")
        seen.add(mount.guest)
        resolved.append(mount)
    return tuple(resolved)
