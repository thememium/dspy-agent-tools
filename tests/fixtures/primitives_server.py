"""Stdio MCP server advertising tools, resources, and prompts for tests."""

import json

from mcp.server import MCPServer

server = MCPServer("dspy-agent-tools primitives server")
stock = {"plumbus": 5, "portal-gun": 2}


@server.tool()
def get_stock(item: str) -> int:
    """Get the number of units of an item in stock."""
    return stock.get(item, 0)


@server.resource(
    "stock://inventory",
    name="get_inventory",
    description="Get stock levels for all items.",
    mime_type="application/json",
)
def get_inventory() -> str:
    return json.dumps(stock)


@server.resource(
    "stock://{item}",
    name="get_item",
    description="Get the number of units of an item in stock.",
)
def get_item(item: str) -> str:
    return str(stock.get(item, 0))


@server.prompt()
def analyze_stock(item: str) -> str:
    """Ask the assistant to analyze stock levels for an item."""
    return (
        f"Check the current stock level for {item!r} using get_stock, "
        "then explain whether it needs restocking."
    )


@server.prompt()
def summarize_stock(item: str, style: str = "brief") -> str:
    """Ask the assistant to summarize stock levels for an item."""
    return f"Summarize stock for {item!r} in {style} style."


if __name__ == "__main__":
    server.run()
