"""Shared helpers for the MCP tests."""

import importlib
import sys
from pathlib import Path

from dspy_agent_tools import MCP

SERVER = Path(__file__).parents[1] / "fixtures" / "mcp_server.py"
RETRY_SERVER = Path(__file__).parents[1] / "fixtures" / "retry_server.py"
PRIMITIVES_SERVER = Path(__file__).parents[1] / "fixtures" / "primitives_server.py"

adapter_module = importlib.import_module("dspy_agent_tools.mcp.adapter")
tools_module = importlib.import_module("dspy_agent_tools.mcp.tools")
primitives_module = importlib.import_module("dspy_agent_tools.mcp.primitives")


def start(**kwargs):
    return MCP(command=sys.executable, args=[str(SERVER)], **kwargs)


def start_retry(**kwargs):
    return MCP(command=sys.executable, args=[str(RETRY_SERVER)], **kwargs)


def start_primitives(**kwargs):
    return MCP(command=sys.executable, args=[str(PRIMITIVES_SERVER)], **kwargs)
