"""Policy integration for eager and discovered MCP tools."""

from __future__ import annotations

import asyncio
from typing import Any

import pytest

from dspy_agent_tools import MCPTools, PolicyDenied, Toolbox
from dspy_agent_tools.policy import BackendDecision

from ..policy.conftest import FakeBackend, make_policy
from .helpers import start


def deny(request) -> BackendDecision:
    return BackendDecision(False, "Deny", reasons=("blocked",))


def allow(request) -> BackendDecision:
    return BackendDecision(True, "Allow")


def by_name(tools) -> dict[str, Any]:
    return {tool.name: tool for tool in tools}


def test_factory_protects_every_advertised_tool() -> None:
    backend = FakeBackend(allow)
    policy = make_policy(backend)
    with start(policy=policy) as tools:
        assert isinstance(tools, MCPTools)
        assert {tool.name for tool in tools} == {"add", "echo"}
        with policy.session("s", principal="a", resource="r"):
            assert by_name(tools)["add"](a=2, b=3) == "5"
        request = backend.sessions[0].requests[0]
        assert request.tool == "add"
        assert request.action == "add"


def test_factory_denial_prevents_the_server_call() -> None:
    backend = FakeBackend(deny)
    policy = make_policy(backend)
    with (
        start(policy=policy) as tools,
        policy.session("s", principal="a", resource="r"),
        pytest.raises(PolicyDenied),
    ):
        by_name(tools)["add"](a=2, b=3)
    assert len(backend.sessions[0].requests) == 1


def test_factory_preserves_schemas_and_async_calls() -> None:
    backend = FakeBackend(allow)
    policy = make_policy(backend)
    with start(policy=policy) as tools:
        assert by_name(tools)["add"].args["a"]["type"] == "integer"
        with policy.session("s", principal="a", resource="r"):
            result = asyncio.run(by_name(tools)["add"].acall(a=40, b=2))
        assert result == "42"
        assert backend.sessions[0].requests[0].input == {"a": 40, "b": 2}


def test_policy_wrap_keeps_mcp_session_alive() -> None:
    backend = FakeBackend(allow)
    policy = make_policy(backend)
    original = start()
    try:
        wrapped = policy.wrap(original)
        assert isinstance(wrapped, MCPTools)
        assert wrapped is not original
        assert wrapped.entries
        with policy.session("s", principal="a", resource="r"):
            assert by_name(wrapped)["echo"](text="hello") == "hello"
        wrapped.close()
        assert original._connections[0].closed
    finally:
        original.close()


def test_policy_wrap_preserves_concatenated_mcp_lists() -> None:
    def shout(text: str) -> str:
        """Uppercase the text."""
        return text.upper()

    backend = FakeBackend(allow)
    policy = make_policy(backend)
    with start() as tools:
        combined = tools + [shout]
        wrapped = policy.wrap(combined)
        assert isinstance(wrapped, MCPTools)
        assert wrapped.entries == ()
        with policy.session("s", principal="a", resource="r"):
            assert wrapped[1](text="hello") == "hello"
            assert wrapped[2]("hello") == "HELLO"
        assert wrapped._connections[0] is tools._connections[0]


def test_wrapped_mcp_tools_drive_toolbox_discovery() -> None:
    backend = FakeBackend(allow)
    policy = make_policy(backend)
    with start() as tools:
        box = Toolbox(policy.wrap(tools), mode="search")
        facades = by_name(box)
        with policy.session("s", principal="a", resource="r"):
            assert facades["call_tool"](name="add", arguments={"a": 1, "b": 1}) == "2"
        assert backend.sessions[0].requests[0].tool == "add"


def test_toolbox_policy_on_mcp_factory_authorizes_once() -> None:
    backend = FakeBackend(allow)
    policy = make_policy(backend)
    with start(policy=policy) as tools:
        box = Toolbox(tools, policy=policy)
        with policy.session("s", principal="a", resource="r"):
            assert by_name(box)["add"](a=1, b=2) == "3"
        assert len(backend.sessions[0].requests) == 1


def test_name_cannot_rename_a_concatenated_mcp_list() -> None:
    def shout(text: str) -> str:
        """Uppercase the text."""
        return text.upper()

    policy = make_policy()
    with start() as tools, pytest.raises(Exception, match="single tool"):
        policy.wrap(tools + [shout], name="only")


def test_name_cannot_rename_a_multi_tool_mcp_list() -> None:
    policy = make_policy()
    with start() as tools, pytest.raises(Exception, match="single tool"):
        policy.wrap(tools, name="only")
