"""Project flat policy context into a native request-context group.

``dogwood-py``'s ``NativeAuthorizer.authorize_request`` puts every input field
into the request-context group ``input``, so its policies address
``context.input.<field>``.  A generic Dogwood policy addresses
``context.<field>``, matching the Cedar request context directly.  Handing the
latter to the native authorizer leaves every context guard unsatisfiable: the
attribute is absent, optional-field tests collapse, and permits that depend on
the guard silently widen.

This module adapts the policy bundle at the backend boundary.  ``auto`` detects
an already-nested schema (an ``input`` attribute of record or alias type) and
otherwise nests the declared fields under ``input``.  Policy files are rewritten
with a comment- and string-aware token scan, so literals and comments are left
alone.  The authored bundle, its hash, and its audit identity are unchanged.
"""

from __future__ import annotations

import re
from dataclasses import replace

from ..bundle import PolicyBundle
from ..exceptions import PolicyConfigurationError

_CONTEXT_GROUP = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_SCALAR_TYPES = {"String", "Long", "Bool"}


def runtime_bundle(bundle: PolicyBundle, requested: str) -> PolicyBundle:
    """Return *bundle* projected for the native request-context group.

    ``requested`` is ``"auto"`` to detect the shape, a Cedar identifier to
    force a group, or an empty string to disable projection.
    """
    group = resolve_group(bundle.policy_schema, requested)
    if group is None:
        return bundle
    policies = tuple(
        (name, project_policy_source(source, group)) for name, source in bundle.policies
    )
    return replace(
        bundle,
        policies=policies,
        policy_schema=nest_context_schema(bundle.policy_schema, group),
    )


def resolve_group(schema_source: str, requested: str) -> str | None:
    """Return the request-context group to project, or ``None``."""
    if not isinstance(requested, str):
        raise PolicyConfigurationError("context_group must be a string")
    if requested == "":
        return None
    if requested != "auto" and not _CONTEXT_GROUP.fullmatch(requested):
        raise PolicyConfigurationError(
            f"context_group {requested!r} is not a Cedar identifier"
        )
    detected = detected_group(schema_source)
    if detected is not None:
        if requested == "auto" or requested == detected:
            return None
        raise PolicyConfigurationError(
            f"schema already nests context under {detected!r}; "
            f"cannot project under {requested!r}"
        )
    return "input" if requested == "auto" else requested


def detected_group(schema_source: str) -> str | None:
    """Return the group a schema already nests context under, if any."""
    for _, _, inner in _context_blocks(schema_source):
        attributes = _top_level_attributes(inner)
        if attributes.get("input") in {"record", "alias"}:
            return "input"
    return None


def nest_context_schema(schema_source: str, group: str) -> str:
    """Nest every non-empty ``context`` block under ``group``."""
    _require_identifier(group)
    edits: list[tuple[int, int, str]] = []
    for start, end, inner in _context_blocks(schema_source):
        if not inner.strip():
            continue
        if _top_level_attributes(inner).get("input") in {"record", "alias"}:
            continue
        line_start = schema_source.rfind("\n", 0, start) + 1
        indent = schema_source[line_start:start]
        indent = indent[: len(indent) - len(indent.lstrip())]
        body = _indent_block(inner, "  ")
        replacement = f"{{\n{indent}  {group}: {{\n{body}\n{indent}  }}\n{indent}}}"
        edits.append((start, end, replacement))
    if not edits:
        return schema_source
    out: list[str] = []
    cursor = 0
    for start, end, replacement in edits:
        out.append(schema_source[cursor:start])
        out.append(replacement)
        cursor = end
    out.append(schema_source[cursor:])
    return "".join(out)


def project_policy_source(source: str, group: str) -> str:
    """Qualify flat ``context`` references with ``.<group>``."""
    _require_identifier(group)
    return "\n".join(_project_line(line, group) for line in source.splitlines())


def _require_identifier(group: str) -> None:
    if not _CONTEXT_GROUP.fullmatch(group):
        raise PolicyConfigurationError(
            f"context_group {group!r} is not a Cedar identifier"
        )


def _project_line(line: str, group: str) -> str:
    out: list[str] = []
    index = 0
    length = len(line)
    in_string = False
    while index < length:
        char = line[index]
        if in_string:
            out.append(char)
            if char == "\\" and index + 1 < length:
                out.append(line[index + 1])
                index += 2
                continue
            if char == '"':
                in_string = False
            index += 1
            continue
        if char == '"':
            in_string = True
            out.append(char)
            index += 1
            continue
        if line.startswith("//", index):
            out.append(line[index:])
            break
        if line.startswith("context", index) and (
            index == 0 or not _identifier_char(line[index - 1])
        ):
            after = index + len("context")
            if after >= length or not _identifier_char(line[after]):
                rest = line[after:]
                prefix = f".{group}"
                qualified = rest.startswith(prefix) and (
                    len(rest) == len(prefix) or not _identifier_char(rest[len(prefix)])
                )
                out.append("context" if qualified else f"context.{group}")
                index = after
                continue
        out.append(char)
        index += 1
    return "".join(out)


def _context_blocks(source: str) -> list[tuple[int, int, str]]:
    """Find ``context: { ... }`` blocks as ``(start, end, inner)`` spans."""
    blocks: list[tuple[int, int, str]] = []
    index = 0
    length = len(source)
    in_string = False
    while index < length:
        char = source[index]
        if in_string:
            if char == "\\":
                index += 2
                continue
            if char == '"':
                in_string = False
            index += 1
            continue
        if char == '"':
            in_string = True
            index += 1
            continue
        if source.startswith("//", index):
            newline = source.find("\n", index)
            index = length if newline == -1 else newline + 1
            continue
        if (
            source.startswith("context", index)
            and (index == 0 or not _identifier_char(source[index - 1]))
            and (index + 7 >= length or not _identifier_char(source[index + 7]))
        ):
            cursor = index + 7
            while cursor < length and source[cursor].isspace():
                cursor += 1
            if cursor < length and source[cursor] == ":":
                cursor += 1
                while cursor < length and source[cursor].isspace():
                    cursor += 1
                if cursor < length and source[cursor] == "{":
                    end = _matching_brace(source, cursor)
                    if end is not None:
                        blocks.append((cursor, end + 1, source[cursor + 1 : end]))
                        index = end + 1
                        continue
        index += 1
    return blocks


def _matching_brace(source: str, start: int) -> int | None:
    depth = 0
    index = start
    length = len(source)
    in_string = False
    while index < length:
        char = source[index]
        if in_string:
            if char == "\\":
                index += 2
                continue
            if char == '"':
                in_string = False
        elif char == '"':
            in_string = True
        elif source.startswith("//", index):
            newline = source.find("\n", index)
            index = length if newline == -1 else newline
            continue
        elif char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            if depth == 0:
                return index
        index += 1
    return None


def _top_level_attributes(inner: str) -> dict[str, str]:
    """Map top-level attribute names to ``record``, ``scalar`` or ``alias``."""
    attributes: dict[str, str] = {}
    depth = 0
    index = 0
    length = len(inner)
    in_string = False
    while index < length:
        char = inner[index]
        if in_string:
            if char == "\\":
                index += 2
                continue
            if char == '"':
                in_string = False
            index += 1
            continue
        if char == '"':
            in_string = True
            index += 1
            continue
        if inner.startswith("//", index):
            newline = inner.find("\n", index)
            index = length if newline == -1 else newline + 1
            continue
        if char == "{":
            depth += 1
            index += 1
            continue
        if char == "}":
            depth -= 1
            index += 1
            continue
        if depth == 0 and _identifier_char(char) and not char.isdigit():
            start = index
            while index < length and _identifier_char(inner[index]):
                index += 1
            name = inner[start:index]
            cursor = index
            while cursor < length and inner[cursor].isspace():
                cursor += 1
            if cursor < length and inner[cursor] == ":":
                cursor += 1
                while cursor < length and inner[cursor].isspace():
                    cursor += 1
                if cursor < length and inner[cursor] == "{":
                    attributes[name] = "record"
                else:
                    type_start = cursor
                    while cursor < length and _identifier_char(inner[cursor]):
                        cursor += 1
                    type_name = inner[type_start:cursor]
                    attributes[name] = (
                        "scalar" if type_name in _SCALAR_TYPES else "alias"
                    )
            continue
        index += 1
    return attributes


def _indent_block(inner: str, prefix: str) -> str:
    lines = inner.splitlines()
    while lines and not lines[0].strip():
        lines.pop(0)
    while lines and not lines[-1].strip():
        lines.pop()
    return "\n".join(prefix + line if line.strip() else line for line in lines)


def _identifier_char(char: str) -> bool:
    return char.isalnum() or char == "_"


__all__ = [
    "detected_group",
    "nest_context_schema",
    "project_policy_source",
    "resolve_group",
    "runtime_bundle",
]
