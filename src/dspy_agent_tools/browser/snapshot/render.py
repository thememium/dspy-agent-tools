"""Render captured snapshot nodes as compact text."""

from __future__ import annotations

import json
from typing import Any

from .. import config, errors


def _render_nodes(nodes: list[dict[str, Any]]) -> str:
    lines: list[str] = []
    for node in nodes:
        depth = min(int(node.get("depth", 0)), 20)
        bits = [str(node.get("ref", "")), str(node.get("role", ""))]
        name = str(node.get("name", ""))
        if name:
            bits.append(json.dumps(name, ensure_ascii=False))
        value = node.get("value")
        if value not in (None, ""):
            bits.append(f"value={json.dumps(str(value), ensure_ascii=False)}")
        href = node.get("href")
        if href:
            bits.append(f"href={json.dumps(str(href), ensure_ascii=False)}")
        if node.get("checked"):
            bits.append("checked")
        if node.get("disabled"):
            bits.append("disabled")
        lines.append("  " * depth + " ".join(bits))
    return "\n".join(lines)


def _coerce_snapshot_format(
    value: config.SnapshotFormat | str,
) -> config.SnapshotFormat:
    if value not in ("nodes", "text", "both"):
        raise errors._ToolError("format must be nodes, text, or both")
    return value
