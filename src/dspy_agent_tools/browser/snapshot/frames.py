"""Merge snapshot nodes captured from nested iframes."""

from __future__ import annotations

from typing import Any

from .capture import _snapshot_tab

_MAX_FRAME_DEPTH = 12


def _snapshot_with_frames(tab: Any, max_nodes: int) -> dict:
    data = _snapshot_tab(tab, max_nodes)
    if not hasattr(tab, "find_shadow_roots"):
        return data
    failures = 0
    seen = 0

    def walk(parent: Any, depth: int) -> None:
        nonlocal failures, seen
        if depth >= _MAX_FRAME_DEPTH:
            data["truncated"] = True
            return
        try:
            frames = parent.query("iframe", find_all=True, raise_exc=False)
        except Exception:  # noqa: BLE001 - report inaccessible frames
            failures += 1
            return
        if not isinstance(frames, list):
            return
        for frame in frames:
            seen += 1
            remaining = max_nodes - len(data["nodes"])
            if remaining <= 0:
                data["truncated"] = True
                return
            try:
                document = frame.query("body", raise_exc=False)
                if document is None:
                    failures += 1
                    continue
                child = _snapshot_tab(document, remaining, frame=True)
                for node in child["nodes"]:
                    node["frame_url"] = child.get("url", "")
                    node["depth"] = int(node.get("depth", 0)) + depth + 1
                data["nodes"].extend(child["nodes"])
                data["truncated"] = data.get("truncated", False) or child.get(
                    "truncated", False
                )
                walk(frame, depth + 1)
            except Exception:  # noqa: BLE001 - one inaccessible frame should not hide the page
                failures += 1

    walk(tab, 0)
    if seen:
        data["frames"] = seen
    if failures:
        data["frames_unavailable"] = failures
    return data
