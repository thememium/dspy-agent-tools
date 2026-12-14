"""Assemble the browser_snapshot payload from captured page data."""

from __future__ import annotations

from typing import Any

from .. import config, errors, session
from .capture import _clamp_nodes
from .frames import _snapshot_with_frames
from .render import _coerce_snapshot_format, _render_nodes


def _snapshot(
    session: session.BrowserSession,
    max_nodes: int | str,
    format: config.SnapshotFormat | str,
) -> dict:
    try:
        nodes_limit = _clamp_nodes(max_nodes)
        view = _coerce_snapshot_format(format)

        def capture(tab: Any) -> dict:
            data = _snapshot_with_frames(tab, nodes_limit)
            tab_id = str(getattr(tab, "target_id", ""))
            session._snapshot_refs[tab_id] = {
                node["ref"] for node in data["nodes"] if "ref" in node
            }
            return data

        data = session._run(capture)
    except Exception as exc:  # noqa: BLE001 - returned as tool status
        return errors._error("snapshot", exc)
    nodes = data["nodes"]
    payload: dict[str, Any] = {
        "status": "ok",
        "action": "snapshot",
        "url": data.get("url", ""),
        "title": data.get("title", ""),
        "node_count": len(nodes),
        "truncated": bool(data.get("truncated")),
    }
    if view in ("nodes", "both"):
        payload["nodes"] = nodes
    if view in ("text", "both"):
        payload["text"] = _render_nodes(nodes)
    for key in ("console", "errors", "dialog", "frames", "frames_unavailable"):
        if key in data:
            payload[key] = data[key]
    return payload
