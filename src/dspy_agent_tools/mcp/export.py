"""Expose an explicitly selected catalog over the MCP SDK's server interface."""

from __future__ import annotations

import json
from dataclasses import asdict
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from ..toolbox import Toolbox


def server(box: Toolbox, name: str) -> Any:
    try:
        from mcp import types
        from mcp.server import Server
    except ImportError as exc:
        raise ImportError("Install dspy-agent-tools[mcp]") from exc

    schemas = {e.name: e.schema for e in box.entries}

    async def listing(ctx: Any, params: Any) -> Any:
        return types.ListToolsResult(
            tools=[
                types.Tool(
                    name=e.name,
                    description=e.description,
                    input_schema=e.schema,
                    annotations=types.ToolAnnotations(read_only_hint=e.spec.read_only),
                )
                for e in box.entries
            ]
        )

    async def call(ctx: Any, params: Any) -> Any:
        result = await box.acall(params.name, **(params.arguments or {}))
        payload = {"ok": result.ok, **asdict(result)}
        text = json.dumps(payload, ensure_ascii=False, default=str)
        return types.CallToolResult(
            content=[types.TextContent(type="text", text=text)],
            structured_content=json.loads(text),
            is_error=not result.ok,
        )

    return Server(
        name,
        on_list_tools=listing,
        on_call_tool=call,
        get_tool_input_schema=schemas.get,
    )
