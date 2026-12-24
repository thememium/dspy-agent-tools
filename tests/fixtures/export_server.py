"""Exercise the package's MCP export through a real local stdio connection."""

import asyncio

from mcp.server.stdio import stdio_server

from dspy_agent_tools import Toolbox, tool


@tool(read_only=True)
def add(a: int, b: int) -> int:
    """Add two integers."""
    return a + b


async def serve():
    with Toolbox([add]) as box:
        server = box.as_mcp_server()
        async with stdio_server() as (reader, writer):
            await server.run(reader, writer, server.create_initialization_options())


if __name__ == "__main__":
    asyncio.run(serve())
