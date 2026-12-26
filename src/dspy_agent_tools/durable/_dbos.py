"""Lazy access to the optional DBOS dependency."""

from __future__ import annotations

from importlib.metadata import PackageNotFoundError, version
from importlib.util import find_spec
from types import ModuleType

_INSTALL_HINT = (
    "Durable execution requires DBOS. Install it with "
    '`uv add "dspy-agent-tools[dbos]"` (or `uv add dbos>=3.6`).'
)


def dbos_version() -> str | None:
    """Return the installed DBOS distribution version, or ``None``."""
    try:
        return version("dbos")
    except PackageNotFoundError:
        return None


def has_dbos_extra() -> bool:
    """Return whether DBOS 3.8+ durable objects and DSPy are installed."""
    if find_spec("dbos") is None or find_spec("dspy") is None:
        return False
    installed = dbos_version()
    if installed is None:
        return False
    try:
        major, minor = installed.split(".")[:2]
        return (int(major), int(minor)) >= (3, 8)
    except ValueError:
        return False


def has_dbos_with_dspy() -> bool:
    """Return whether DBOS and DSPy are installed for DSPy module bases."""
    return find_spec("dbos") is not None and find_spec("dspy") is not None


def load_dbos() -> ModuleType:
    """Import :mod:`dbos`, or raise an error naming the extra to install."""
    try:
        import dbos
    except ImportError as exc:  # pragma: no cover - depends on the environment
        raise ImportError(_INSTALL_HINT) from exc
    return dbos
