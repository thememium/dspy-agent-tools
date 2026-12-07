"""Capture accessibility nodes from a tab or iframe document."""

from __future__ import annotations

from typing import Any
from uuid import uuid4

from .. import actions, config, errors


def _clamp_nodes(value: int | str) -> int:
    try:
        nodes = int(value)
    except (TypeError, ValueError) as exc:
        raise errors._ToolError("max_nodes must be an integer") from exc
    return max(1, min(nodes, config._MAX_SNAPSHOT_NODES))


def _snapshot_tab(tab: Any, max_nodes: int, *, frame: bool = False) -> dict:
    script = (
        config._SNAPSHOT_JS.replace("__MAX_NODES__", str(max_nodes))
        .replace("__MAX_NAME__", str(config._MAX_NAME_CHARS))
        .replace("__GENERATION__", uuid4().hex)
    )
    if frame:
        response = tab.execute_script(script, return_by_value=True)
    else:
        response = tab.execute_script(
            script,
            return_by_value=True,
            allow_unsafe_eval_blocked_by_csp=True,
        )
    data = actions._remote_value(response)
    if not isinstance(data, dict) or not isinstance(data.get("nodes"), list):
        raise errors._ToolError("Snapshot script returned an unexpected shape")
    return data
