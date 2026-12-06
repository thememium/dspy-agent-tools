"""Toolbox discovery must authorize the resolved leaf, not the facade."""

from __future__ import annotations

import asyncio
from typing import Any

import pytest

from dspy_agent_tools import Policy, PolicyDenied, Toolbox
from dspy_agent_tools.policy import BackendDecision, PolicyScope

from .conftest import FakeBackend, make_policy


def add(a: int, b: int) -> int:
    """Add integers."""
    return a + b


async def greet(name: str = "world") -> str:
    """Greet someone."""
    return f"hello {name}"


def by_name(tools) -> dict[str, Any]:
    return {tool.name: tool for tool in tools}


def deny(request) -> BackendDecision:
    return BackendDecision(False, "Deny", reasons=("denied",))


def allow(request) -> BackendDecision:
    return BackendDecision(True, "Allow")


def test_eager_toolbox_denies_resolved_leaf():
    calls: list[int] = []

    def tool() -> int:
        calls.append(1)
        return 1

    backend = FakeBackend(deny)
    policy = make_policy(backend)
    box = Toolbox([tool], policy=policy)

    with policy.session("s", principal="a", resource="r"):
        with pytest.raises(PolicyDenied):
            box[0]()
    assert calls == []
    assert box.entries[0].name == "tool"


def test_search_facade_calls_protected_leaf():
    backend = FakeBackend(deny)
    policy = make_policy(backend)
    box = Toolbox([add], mode="search", policy=policy)
    tools = by_name(box)

    assert "add(a, b)" in tools["search_tools"](query="add")
    with policy.session("s", principal="a", resource="r"):
        with pytest.raises(PolicyDenied):
            tools["call_tool"](name="add", arguments={"a": 1, "b": 2})
    assert backend.sessions[0].requests[0].tool == "add"
    assert backend.sessions[0].requests[0].action == "add"
    assert len(backend.sessions[0].requests) == 1


def test_code_facade_calls_protected_leaf():
    policy = make_policy(FakeBackend(allow))
    box = Toolbox([add], mode="code", policy=policy)
    with policy.session("s", principal="a", resource="r"):
        assert by_name(box)["call_tool"](name="add", arguments={"a": 2, "b": 3}) == 5


def test_async_leaf_is_protected_through_facade():
    policy = make_policy(FakeBackend(allow))
    box = Toolbox([greet], mode="search", policy=policy)
    with policy.session("s", principal="a", resource="r"):
        assert (
            asyncio.run(by_name(box)["call_tool"].acall(name="greet", arguments={}))
            == "hello world"
        )


def test_name_prefix_changes_enforced_tool_and_action():
    backend = FakeBackend(allow)
    policy = make_policy(backend)
    box = Toolbox([add], policy=policy, name_prefix="local_")
    with policy.session("s", principal="a", resource="r"):
        assert by_name(box)["local_add"](a=1, b=2) == 3
    request = backend.sessions[0].requests[0]
    assert request.tool == "local_add"
    assert request.action == "local_add"


def test_original_tools_are_not_mutated():
    tool = add
    policy = make_policy()
    box = Toolbox([tool], policy=policy)
    assert box[0].func is not tool
    assert tool(1, 2) == 3


def test_policy_wrap_toolbox_preserves_mode():
    backend = FakeBackend(allow)
    policy = make_policy(backend)
    original = Toolbox([add], mode="code")
    wrapped = policy.wrap(original)
    assert wrapped.mode == "code"
    assert wrapped.name_prefix == ""
    with policy.session("s", principal="a", resource="r"):
        assert (
            by_name(wrapped)["call_tool"](name="add", arguments={"a": 1, "b": 1}) == 2
        )


def test_factory_policy_calls_without_a_session_block():
    backend = FakeBackend(allow)
    policy = Policy.from_source(
        "permit (principal, action, resource);",
        policy_schema="namespace Agent {}",
        backend=backend,
    )
    box = Toolbox([add], mode="code", policy=policy)

    assert by_name(box)["call_tool"](name="add", arguments={"a": 1, "b": 2}) == 3
    assert backend.sessions[0].requests[0].scope == PolicyScope(
        "default", "local", "local"
    )


def test_nested_toolbox_with_same_policy_authorizes_once():
    backend = FakeBackend(allow)
    policy = make_policy(backend)
    inner = Toolbox([add], policy=policy)
    outer = Toolbox(inner, policy=policy)

    with policy.session("s", principal="a", resource="r"):
        assert by_name(outer)["add"](a=1, b=2) == 3
    assert len(backend.sessions[0].requests) == 1


def test_toolbox_close_still_closes_sources():
    class Source(list):
        def __init__(self, items):
            super().__init__(items)
            self.closed = False

        def close(self):
            self.closed = True

    source = Source([])
    policy = make_policy()
    box = Toolbox(source, policy=policy)
    box.close()
    assert source.closed


def test_toolbox_without_policy_is_unchanged():
    box = Toolbox([add])
    assert box[0](a=2, b=3) == 5
    assert box.policy is None


def test_react_agent_calls_protected_toolbox_leaf():
    import dspy
    from dspy.utils.dummies import DummyLM

    backend = FakeBackend(allow)
    policy = make_policy(backend)
    box = Toolbox([add], mode="search", policy=policy)
    agent = dspy.ReAct("question -> answer", tools=box, max_iters=3)  # ty: ignore[invalid-argument-type]
    lm = DummyLM(
        [
            {
                "next_thought": "find add",
                "next_tool_name": "search_tools",
                "next_tool_args": {"query": "add integers"},
            },
            {
                "next_thought": "call add",
                "next_tool_name": "call_tool",
                "next_tool_args": {"name": "add", "arguments": {"a": 2, "b": 3}},
            },
            {"next_thought": "done", "next_tool_name": "finish", "next_tool_args": {}},
            {"reasoning": "the sum is 5", "answer": "5"},
        ]
    )
    with policy.session("s", principal="a", resource="r"):
        with dspy.context(lm=lm):
            prediction = agent(question="what is 2+3?")
    assert prediction.answer == "5"
    assert backend.sessions[0].requests[0].tool == "add"


def test_rlm_agent_calls_protected_toolbox_leaf():
    import dspy
    from dspy.utils.dummies import DummyLM

    backend = FakeBackend(allow)
    policy = make_policy(backend)
    box = Toolbox([add], mode="code", policy=policy)
    program = dspy.RLM("question -> answer", tools=box, max_iters=2)
    lm = DummyLM(
        [
            {
                "reasoning": "call add",
                "code": "print(call_tool('add', {'a': 2, 'b': 3}))",
            },
            {"reasoning": "done", "code": "print('answer is 5')"},
            {"answer": "5"},
        ]
    )
    try:
        with policy.session("s", principal="a", resource="r"):
            with dspy.context(lm=lm):
                result = program(question="what is 2+3?")
    except dspy.primitives.code_interpreter.CodeInterpreterError as exc:
        pytest.skip(f"Deno interpreter unavailable: {exc}")
    assert result.answer == "5"
    assert backend.sessions[0].requests[0].tool == "add"
