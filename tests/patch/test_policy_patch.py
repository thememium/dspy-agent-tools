"""Patch integration for policy-protected tools."""

from __future__ import annotations

from typing import Any, cast

import dspy
import pytest

from dspy_agent_tools import (
    Human,
    Patch,
    Policy,
    PolicyBundle,
    PolicySessionError,
    Toolbox,
)
from dspy_agent_tools.policy import (
    BackendCapabilities,
    BackendDecision,
    PolicyEvent,
    PolicyRequest,
    PolicyScope,
)

from .helpers import QA, react_instructions


class FakeSession:
    def __init__(self, scope: PolicyScope) -> None:
        self.scope = scope
        self.requests: list[PolicyRequest] = []
        self.events: list[PolicyEvent] = []
        self.closed = False

    def authorize(self, request: PolicyRequest) -> BackendDecision:
        self.requests.append(request)
        return BackendDecision(True, "Allow")

    def observe(self, event: PolicyEvent) -> None:
        self.events.append(event)

    def close(self) -> None:
        self.closed = True


class FakeBackend:
    name = "fake"
    capabilities = BackendCapabilities(observes_outcomes=True, replayable=True)

    def __init__(self) -> None:
        self.sessions: list[FakeSession] = []

    def validate(self, bundle: PolicyBundle) -> tuple[str, ...]:
        return ()

    def open(self, bundle: PolicyBundle, scope: PolicyScope) -> FakeSession:
        session = FakeSession(scope)
        self.sessions.append(session)
        return session


def make_policy(
    backend: FakeBackend | None = None,
    *,
    require_session: bool = False,
) -> Policy:
    return Policy(
        PolicyBundle.from_source(
            "permit (principal, action, resource);",
            policy_schema="namespace Agent { entity Principal; entity Resource; }",
        ),
        backend=backend or FakeBackend(),
        default_scope=None
        if require_session
        else PolicyScope("default", "local", "local"),
    )


def add(a: int, b: int) -> int:
    """Add two integers."""
    return a + b


def echo(value: str) -> str:
    """Echo a value."""
    return value


def ping() -> str:
    """Return pong."""
    return "pong"


def tools(agent: Any) -> dict[str, Any]:
    return cast(dict[str, Any], agent.tools)


def test_patch_wraps_new_tools_and_requires_session():
    policy = make_policy(require_session=True)
    agent = dspy.ReAct(QA, tools=[])

    Patch(agent, tools=echo, policy=policy)

    tool = tools(agent)["echo"]
    with pytest.raises(PolicySessionError, match="trusted identity"):
        tool(value="x")
    with policy.session("s", principal="dev", resource="repo"):
        assert tool(value="x") == "x"


def test_policy_is_remembered_for_later_patches():
    backend = FakeBackend()
    policy = make_policy(backend)
    agent = dspy.ReAct(QA, tools=[])

    Patch(agent, tools=echo, policy=policy)
    Patch(agent, tools=add)

    assert tools(agent)["add"].func.__policy_wrapper__ is policy
    with policy.session("s", principal="dev", resource="repo"):
        assert tools(agent)["add"](a=1, b=2) == 3
    assert backend.sessions[0].requests[-1].tool == "add"


def test_policy_false_stops_future_wrapping():
    policy = make_policy()
    agent = dspy.ReAct(QA, tools=[])

    Patch(agent, tools=echo, policy=policy)
    Patch(agent, tools=add, policy=False)

    assert vars(agent).get("_dspy_agent_tools_policy") is None
    assert not hasattr(tools(agent)["add"].func, "__policy_wrapper__")
    assert tools(agent)["echo"].func.__policy_wrapper__ is policy


def test_different_policy_fails_closed():
    first = make_policy()
    second = make_policy()
    agent = dspy.ReAct(QA, tools=[])

    Patch(agent, tools=echo, policy=first)
    with pytest.raises(ValueError, match="different Policy"):
        Patch(agent, policy=second)


def test_existing_tool_with_same_function_is_wrapped_not_rejected():
    policy = make_policy()
    agent = dspy.ReAct(QA, tools=[echo])

    Patch(agent, tools=echo, policy=policy)

    assert tools(agent)["echo"].func.__policy_wrapper__ is policy
    assert sum(name == "echo" for name in agent.tools) == 1


def test_repeated_policy_patch_is_a_no_op():
    policy = make_policy()
    agent = dspy.ReAct(QA, tools=[])
    Patch(agent, tools=echo, policy=policy)
    tool = tools(agent)["echo"]
    text = react_instructions(agent)

    Patch(agent, tools=echo, policy=policy)

    assert tools(agent)["echo"] is tool
    assert react_instructions(agent) == text


def test_policy_rejects_human_tool_without_protected_leaf():
    policy = make_policy()
    agent = dspy.ReAct(QA, tools=[])
    with pytest.raises(ValueError, match="no policy-protected leaf"):
        Patch(agent, tools=Human(ping), policy=policy)

    # Human() would be the wrong order; require_human is accepted.
    approved = policy.require_human(ping, when=lambda: False)
    Patch(agent, tools=approved, policy=policy)
    with policy.session("s", principal="dev", resource="repo"):
        assert tools(agent)["ping"]() == "pong"


def test_policy_rejects_checkpointed_tool():
    def checkpointed() -> str:
        return "x"

    cast(Any, checkpointed).__durable_tool__ = True
    policy = make_policy()
    agent = dspy.ReAct(QA, tools=[])

    with pytest.raises(ValueError, match="checkpointed before policy"):
        Patch(agent, tools=checkpointed, policy=policy)


def test_policy_applies_to_toolbox_leaves_not_facade():
    backend = FakeBackend()
    policy = make_policy(backend)
    agent = dspy.ReAct(QA, tools=[])

    Patch(agent, tools=Toolbox([add], mode="search"), policy=policy)

    facade = tools(agent)["call_tool"]
    assert not hasattr(facade.func, "__policy_wrapper__")
    with policy.session("s", principal="dev", resource="repo"):
        assert facade(name="add", arguments={"a": 2, "b": 3}) == 5
    assert backend.sessions[0].requests[0].tool == "add"


def test_existing_unprotected_toolbox_fails_closed():
    policy = make_policy()
    box = Toolbox([add], mode="search")
    agent = dspy.ReAct(QA, tools=list(box))
    with pytest.raises(ValueError, match="unprotected leaves"):
        Patch(agent, policy=policy)


def test_policy_argument_must_be_policy_or_false():
    agent = dspy.ReAct(QA, tools=[])
    with pytest.raises(TypeError, match="Policy or False"):
        Patch(agent, policy=object())
