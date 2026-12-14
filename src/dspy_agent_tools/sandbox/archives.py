"""Build guest import archives and pin requirements."""

from __future__ import annotations

import io
import zipfile
from functools import lru_cache
from importlib.metadata import PackageNotFoundError
from importlib.metadata import version as distribution_version
from pathlib import Path

from .constants import _REQUIREMENT_NAME


@lru_cache(maxsize=1)
def _cloudpickle_archive() -> bytes:
    """Zip the host's pure-Python cloudpickle for the guest to import."""
    import cloudpickle

    root = Path(cloudpickle.__file__).parent
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(root.rglob("*.py")):
            archive.write(path, f"cloudpickle/{path.relative_to(root).as_posix()}")
    return buffer.getvalue()


def _pin_requirement(requirement: str) -> str:
    """Pin a requirement to the host's installed version when available."""
    match = _REQUIREMENT_NAME.match(requirement)
    if match is None:
        return requirement
    name = match.group(1)
    try:
        installed = distribution_version(name)
    except PackageNotFoundError:
        return requirement
    return f"{name}=={installed}"


def _exact_pin(requirement: str) -> tuple[str, str] | None:
    """Return ``(name, version)`` for a plain ``name==version`` requirement."""
    match = _REQUIREMENT_NAME.match(requirement)
    if match is None:
        return None
    remainder = requirement[match.end() :].strip()
    if not remainder.startswith("=="):
        return None
    version = remainder[2:].split(";", 1)[0].strip()
    if not version or any(marker in version for marker in "<>!~*,"):
        return None
    return match.group(1), version


def _package_archive() -> bytes:
    """Zip the host's ``dspy_agent_tools`` source for the guest to import."""
    import dspy_agent_tools

    root = Path(dspy_agent_tools.__file__).parent
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(root.rglob("*")):
            if not path.is_file():
                continue
            if path.suffix != ".py" and path.name != "py.typed":
                continue
            archive.write(path, f"dspy_agent_tools/{path.relative_to(root).as_posix()}")
    return buffer.getvalue()


# The guest worker stays alive for the sandbox's lifetime so stateful tool
# closures (browser sessions, caches) survive between calls. Requests and
