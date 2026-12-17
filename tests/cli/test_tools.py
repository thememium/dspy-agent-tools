"""Tests for the discovery tool facade and code-mode tools."""

import asyncio

import cloudpickle

from dspy_agent_tools import Toolbox
from dspy_agent_tools.utils.dspy import _sandbox_extras

from .helpers import by_name, make


class TestToolboxIntegration:
    def test_toolbox_accepts_the_facade(self, tmp_path):
        box = Toolbox(make(tmp_path, include_search=True))
        assert {tool.name for tool in box} == {
            "fake_search_commands",
            "fake_get_command_help",
            "fake_run_command",
        }

    def test_discovery_tools_run_from_event_loop(self, tmp_path):
        tools = by_name(make(tmp_path))

        result = asyncio.run(tools["fake_run_command"].acall(command="status"))

        assert result.startswith("status ok")


class TestCodeMode:
    def test_search_returns_records(self, tmp_path):
        tools = by_name(make(tmp_path, mode="code", include_search=True))
        result = tools["fake_search_commands"](query="pull requests")
        assert isinstance(result, list)
        assert result[0] == {
            "command": "pr list",
            "description": "List pull requests",
        }

    def test_details_returns_flags_and_children(self, tmp_path):
        tools = by_name(make(tmp_path, mode="code"))
        result = tools["fake_get_command_help"](command="pr list")
        assert isinstance(result, dict)
        assert result["flags"]["--limit"]["type"] == "integer"
        assert result["flags"]["--state"]["choices"] == ["open", "closed"]
        assert result["subcommands"] == {}

        parent = tools["fake_get_command_help"](command="pr")
        assert parent["subcommands"] == {
            "list": "List pull requests",
            "view": "View a pull request",
        }


def test_facade_tools_cross_into_a_sandbox(tmp_path):
    for tool in make(tmp_path, include_search=True):
        assert _sandbox_extras(tool) == ()
        assert cloudpickle.loads(cloudpickle.dumps(tool.func))
