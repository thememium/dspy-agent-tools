"""Deterministic loading and hashing of policy bundles."""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

from .exceptions import PolicyConfigurationError, PolicySchemaError

_ID = re.compile(r'@id\s*\(\s*"((?:[^"\\]|\\.)*)"\s*\)')
_HEX = re.compile(r"^[0-9a-f]{64}$")
_MANIFEST = "manifest.json"
_PROVIDERS = "providers.json"


@dataclass(frozen=True)
class PolicyBundle:
    """Loaded policy text, schemas, extras, and an integrity hash.

    Policies are kept as ``(name, source)`` pairs in deterministic order. The
    hash covers every loaded file, so two bundles with identical bytes have
    identical hashes regardless of how they were selected.
    """

    policies: tuple[tuple[str, str], ...]
    policy_schema: str
    policy_schema_name: str
    event_schema: str | None = None
    event_schema_name: str | None = None
    extras: tuple[tuple[str, str], ...] = ()
    policy_hash: str = ""
    root: Path | None = None
    manifest: tuple[tuple[str, str], ...] = ()

    @property
    def policy_source(self) -> str:
        """Return all policy files as one native policy set."""
        return "\n\n".join(source for _, source in self.policies)

    @property
    def policy_ids(self) -> tuple[str, ...]:
        """Return the declared ``@id`` values in load order."""
        return tuple(
            match for _, source in self.policies for match in _ID.findall(source)
        )

    @property
    def files(self) -> tuple[str, ...]:
        """Return every file name covered by :attr:`policy_hash`."""
        names = [name for name, _ in self.policies]
        names.append(self.policy_schema_name)
        if self.event_schema_name is not None:
            names.append(self.event_schema_name)
        names.extend(name for name, _ in self.extras)
        return tuple(names)

    @classmethod
    def from_directory(
        cls,
        directory: str | Path,
        *,
        policy_schema: str | Path | None = None,
        event_schema: str | Path | None = None,
        require_manifest: bool = False,
    ) -> PolicyBundle:
        """Load every ``*.dw`` file directly under *directory*.

        Loading is non-recursive and deterministic. Exactly one
        ``*.cedarschema`` must exist (or be passed explicitly), at most one
        ``*.dwschema`` may exist. Draft or archived policies in subdirectories
        are never included implicitly.
        """
        root = Path(directory).expanduser().resolve()
        if not root.is_dir():
            raise PolicyConfigurationError(f"policy directory not found: {root}")

        policy_paths = sorted(root.glob("*.dw"), key=lambda path: path.name)
        if not policy_paths:
            raise PolicyConfigurationError(
                f"no .dw policy files found directly under {root}"
            )

        cedar_paths = sorted(root.glob("*.cedarschema"), key=lambda path: path.name)
        event_paths = sorted(root.glob("*.dwschema"), key=lambda path: path.name)
        cedar = _select_schema(policy_schema, cedar_paths, root, "policy schema")
        if cedar is None:  # pragma: no cover - the non-optional call raises first
            raise PolicyConfigurationError("no policy schema selected")
        event = _select_schema(
            event_schema, event_paths, root, "event schema", optional=True
        )

        providers_path = root / _PROVIDERS
        extras = ()
        if providers_path.exists():
            extras = ((_PROVIDERS, _read(providers_path).decode("utf-8")),)

        loaded = _read_all(policy_paths + [cedar] + ([event] if event else []))
        _reject_duplicate_ids(
            [
                (path.name, text)
                for path, text in zip(policy_paths, loaded, strict=False)
            ]
        )
        _validate_manifest(root, require_manifest)
        return _build(
            root,
            policy_paths,
            loaded[: len(policy_paths)],
            cedar,
            loaded[len(policy_paths)],
            event,
            loaded[len(policy_paths) + 1] if event else None,
            extras,
            _manifest_entries(root),
        )

    @classmethod
    def from_files(
        cls,
        *sources: str | Path,
        policy_schema: str | Path,
        event_schema: str | Path | None = None,
    ) -> PolicyBundle:
        """Load explicitly selected policy files and schemas.

        Files are combined as one native policy set. Duplicate ``@id`` values
        and duplicate base names are rejected.
        """
        if not sources:
            raise PolicyConfigurationError("at least one policy file is required")
        paths = [_file(Path(source).expanduser()) for source in sources]
        paths.sort(key=lambda path: path.name)
        names = [path.name for path in paths]
        if len(set(names)) != len(names):
            raise PolicyConfigurationError(
                "policy file names must be unique; rename one of: " + ", ".join(names)
            )
        cedar = _file(Path(policy_schema).expanduser())
        event = _file(Path(event_schema).expanduser()) if event_schema else None
        to_read = paths + [cedar] + ([event] if event else [])
        loaded = _read_all(to_read)
        _reject_duplicate_ids(
            [(path.name, text) for path, text in zip(paths, loaded, strict=False)]
        )
        root = _common_parent(paths)
        extras = ()
        if (root / _PROVIDERS).is_file():
            extras = ((_PROVIDERS, _read(root / _PROVIDERS).decode("utf-8")),)
        return _build(
            root,
            paths,
            loaded[: len(paths)],
            cedar,
            loaded[len(paths)],
            event,
            loaded[len(paths) + 1] if event else None,
            extras,
            (),
        )

    @classmethod
    def from_source(
        cls,
        source: str,
        *,
        policy_schema: str,
        event_schema: str | None = None,
        name: str = "<memory>",
        extras: dict[str, str] | None = None,
    ) -> PolicyBundle:
        """Build an in-memory bundle for tests and dynamically generated policy."""
        if not isinstance(source, str) or not source.strip():
            raise PolicyConfigurationError("policy source must be non-empty text")
        if not isinstance(policy_schema, str) or not policy_schema.strip():
            raise PolicyConfigurationError("policy_schema must be non-empty text")
        _reject_duplicate_ids([(name, source)])
        return _build(
            None,
            [Path(name)],
            [source],
            Path("<schema>"),
            policy_schema,
            Path("<events>") if event_schema is not None else None,
            event_schema,
            tuple(sorted((extras or {}).items())),
            (),
        )


def _select_schema(
    explicit: str | Path | None,
    discovered: list[Path],
    root: Path,
    label: str,
    *,
    optional: bool = False,
) -> Path | None:
    if explicit is not None:
        path = Path(explicit).expanduser()
        if not path.is_absolute() and (root / path).exists():
            path = root / path
        return _file(path)
    if len(discovered) > 1:
        names = ", ".join(path.name for path in discovered)
        raise PolicyConfigurationError(
            f"ambiguous {label}: found {names}; pass {label.replace(' ', '_')}= "
            "to select one"
        )
    if not discovered:
        if optional:
            return None
        raise PolicyConfigurationError(
            f"no .cedarschema {label} found directly under {root}"
        )
    return _file(discovered[0])


def _file(path: Path) -> Path:
    if path.is_symlink():
        raise PolicyConfigurationError(f"refusing symlinked policy file: {path}")
    path = path.resolve()
    if not path.is_file():
        raise PolicyConfigurationError(f"file not found: {path}")
    return path


def _read(path: Path) -> bytes:
    if path.is_symlink():
        raise PolicyConfigurationError(f"refusing symlinked policy file: {path}")
    try:
        return path.read_bytes()
    except OSError as exc:
        raise PolicyConfigurationError(f"cannot read {path}: {exc}") from exc


def _read_all(paths: list[Path]) -> list[str]:
    texts: list[str] = []
    for path in paths:
        try:
            texts.append(_read(path).decode("utf-8"))
        except UnicodeDecodeError as exc:
            raise PolicyConfigurationError(f"{path} is not UTF-8 text") from exc
    return texts


def _reject_duplicate_ids(sources: list[tuple[str, str]]) -> None:
    seen: dict[str, str] = {}
    for name, source in sources:
        for policy_id in _ID.findall(source):
            previous = seen.get(policy_id)
            if previous is not None:
                raise PolicySchemaError(
                    f"duplicate policy id {policy_id!r} in {previous!r} and "
                    f"{name!r}; policy ids must be unique across a bundle"
                )
            seen[policy_id] = name


def _common_parent(paths: list[Path]) -> Path:
    parent = paths[0].parent
    for path in paths[1:]:
        while True:
            try:
                path.relative_to(parent)
                break
            except ValueError:
                parent = parent.parent
    return parent


def _manifest_entries(root: Path) -> tuple[tuple[str, str], ...]:
    path = root / _MANIFEST
    if not path.is_file():
        return ()
    value = _manifest(path)
    return tuple(sorted(value.items()))


def _manifest(path: Path) -> dict[str, str]:
    try:
        data = json.loads(_read(path).decode("utf-8"))
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise PolicyConfigurationError(f"invalid {path.name}: {exc}") from exc
    if not isinstance(data, dict) or not isinstance(data.get("files"), dict):
        raise PolicyConfigurationError(
            f"{path} must be an object with a 'files' object mapping "
            "relative paths to sha256 digests"
        )
    files: dict[str, str] = {}
    for name, digest in data["files"].items():
        if not isinstance(name, str) or not isinstance(digest, str):
            raise PolicyConfigurationError(
                f"{path}: every 'files' entry must map a string path to a string digest"
            )
        relative = PurePosixPath(name)
        if relative.is_absolute() or ".." in relative.parts:
            raise PolicyConfigurationError(
                f"{path}: manifest path escapes the bundle: {name!r}"
            )
        expected = digest.removeprefix("sha256:")
        if not _HEX.fullmatch(expected):
            raise PolicyConfigurationError(
                f"{path}: invalid sha256 for {name!r}: {digest!r}"
            )
        files[name] = expected
    return files


def _validate_manifest(root: Path, require_manifest: bool) -> None:
    path = root / _MANIFEST
    if not path.is_file():
        if require_manifest:
            raise PolicyConfigurationError(f"manifest required but not found: {path}")
        return
    expected = _manifest(path)
    loaded_paths = (
        sorted(p for p in root.glob("*.dw"))
        + sorted(root.glob("*.cedarschema"))
        + sorted(root.glob("*.dwschema"))
    )
    if (root / _PROVIDERS).is_file():
        loaded_paths.append(root / _PROVIDERS)
    names = {p.relative_to(root).as_posix() for p in loaded_paths}
    if set(expected) != names:
        missing = sorted(names - set(expected))
        unknown = sorted(set(expected) - names)
        detail = []
        if missing:
            detail.append("missing " + ", ".join(missing))
        if unknown:
            detail.append("unknown " + ", ".join(unknown))
        raise PolicyConfigurationError(
            f"{_MANIFEST} does not cover the loaded bundle: " + "; ".join(detail)
        )
    for name, digest in expected.items():
        actual = hashlib.sha256(_read(root / name)).hexdigest()
        if actual != digest:
            raise PolicyConfigurationError(
                f"{name}: sha256 mismatch (manifest {digest}, actual {actual})"
            )


def _build(
    root: Path | None,
    policy_paths: list[Path],
    policy_texts: list[str],
    cedar: Path,
    cedar_text: str,
    event: Path | None,
    event_text: str | None,
    extras: tuple[tuple[str, str], ...],
    manifest: tuple[tuple[str, str], ...],
) -> PolicyBundle:
    policies = tuple(
        (path.name, text) for path, text in zip(policy_paths, policy_texts, strict=True)
    )
    digest = hashlib.sha256()
    for name, text in sorted(policies + ((cedar.name, cedar_text),)):
        digest.update(name.encode("utf-8"))
        digest.update(b"\0")
        digest.update(text.encode("utf-8"))
        digest.update(b"\0")
    if event is not None and event_text is not None:
        digest.update(event.name.encode("utf-8"))
        digest.update(b"\0")
        digest.update(event_text.encode("utf-8"))
        digest.update(b"\0")
    for name, text in sorted(extras):
        digest.update(name.encode("utf-8"))
        digest.update(b"\0")
        digest.update(text.encode("utf-8"))
        digest.update(b"\0")
    return PolicyBundle(
        policies=policies,
        policy_schema=cedar_text,
        policy_schema_name=cedar.name,
        event_schema=event_text,
        event_schema_name=event.name if event is not None else None,
        extras=extras,
        policy_hash=f"sha256:{digest.hexdigest()}",
        root=root,
        manifest=manifest,
    )
