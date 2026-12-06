"""Durable integration for Policy sessions, checkpoints, and Human approval."""

from __future__ import annotations

from typing import Any, cast

import dspy
import pytest

from dspy_agent_tools import (
    Durable,
    Human,
    Policy,
    PolicyBundle,
    PolicyConfigurationError,
)
from dspy_agent_tools.policy import (
    BackendCapabilities,
    BackendDecision,
    PolicyEvent,
    PolicyRequest,
)

from .conftest import unique_name
from .helpers import KeyedLM, wait_for_pending


class FakeSession:
    def __init__(self) -> None:
        self.scope: Any = None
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
    capabilities = BackendCapabilities(
        observes_outcomes=True, observes_events=True, replayable=True
    )

    def __init__(self) -> None:
        self.sessions: list[FakeSession] = []

    def validate(self, bundle: PolicyBundle) -> tuple[str, ...]:
        return ()

    def open(self, bundle: PolicyBundle, scope: Any) -> FakeSession:
        session = FakeSession()
        session.scope = scope
        self.sessions.append(session)
        return session


def make_policy(backend: FakeBackend, **options: Any) -> Policy:
    return Policy(
        PolicyBundle.from_source(
            "permit (principal, action, resource);",
            policy_schema="namespace Agent { entity Principal; entity Resource; }",
        ),
        backend=backend,
        **options,
    )


def _react(signature: str, tools: list[object]) -> Any:
    return dspy.ReAct(signature, tools=tools)  # ty: ignore[invalid-argument-type]


ANSWERS = {
    "[[ ## answer ## ]]": {"reasoning": "looked it up", "answer": "sunny"},
    "observation_0": {
        "next_thought": "done",
        "next_tool_name": "finish",
        "next_tool_args": {},
    },
    "next_tool_name": {
        "next_thought": "weather",
        "next_tool_name": "get_weather",
        "next_tool_args": {"city": "Paris"},
    },
}


def get_weather(city: str) -> str:
    """Get the weather."""
    return "sunny"


def test_durable_binds_scope_and_checkpoints_policy():
    backend = FakeBackend()
    policy = make_policy(backend)
    dspy.configure(lm=KeyedLM(ANSWERS))
    agent = Durable(
        _react("question -> answer", [get_weather]),
        name=unique_name("policy-agent"),
        policy=policy,
        policy_principal="dev-42",
        policy_resource="repo",
        tenant="tenant-a",
    )
    run = agent.start(question="weather?")
    result = run.result()

    assert result.answer == "sunny"
    assert len(backend.sessions) == 1
    assert backend.sessions[0].scope.session_id == run.id
    assert backend.sessions[0].scope.tenant_id == "tenant-a"
    request = backend.sessions[0].requests[0]
    assert request.tool == "get_weather"
    assert request.principal == "dev-42"
    assert request.resource == "repo"

    tool_step = next(
        step for step in run.steps() if step["function_name"] == "get_weather"
    )
    metadata = tool_step["output"]["policy"]
    assert metadata["request"]["tool"] == "get_weather"
    assert metadata["scope"]["session_id"] == run.id
    assert metadata["decision"]["allowed"] is True


def test_durable_waits_for_human_before_policy_authorizes():
    backend = FakeBackend()
    policy = make_policy(backend)
    dspy.configure(lm=KeyedLM(ANSWERS))
    approved = policy.require_human(get_weather)
    agent = Durable(
        _react("question -> answer", [approved]),
        name=unique_name("policy-human"),
        policy=policy,
        policy_principal="dev-42",
        policy_resource="repo",
    )
    run = agent.start(question="weather?")
    request = wait_for_pending(run)[0]
    assert request.tool == "get_weather"
    run.approve(request.id)

    assert run.result().answer == "sunny"
    assert backend.sessions[0].requests[0].tool == "get_weather"


def test_durable_rejects_human_without_policy_leaf():
    policy = make_policy(FakeBackend())
    with pytest.raises(PolicyConfigurationError, match="no policy-protected leaf"):
        Durable(
            _react("question -> answer", [Human(get_weather)]),
            name=unique_name("bad-human"),
            policy=policy,
            policy_principal="dev",
            policy_resource="repo",
        )


def test_durable_rejects_policy_applied_after_checkpointing():
    policy = make_policy(FakeBackend())
    checkpointed = Durable.tool(get_weather)
    with pytest.raises(PolicyConfigurationError, match="before policy wrapping"):
        Durable(
            _react("question -> answer", [checkpointed]),
            name=unique_name("bad-order"),
            policy=policy,
            policy_principal="dev",
            policy_resource="repo",
        )


def test_durable_requires_trusted_policy_identity():
    policy = make_policy(FakeBackend(), default_scope=None)
    with pytest.raises(PolicyConfigurationError, match="policy_principal"):
        Durable(
            _react("question -> answer", [get_weather]),
            name=unique_name("no-scope"),
            policy=policy,
        )


def test_durable_function_binds_policy_session():
    backend = FakeBackend()
    policy = make_policy(backend)
    protected = policy.wrap(get_weather)

    @Durable.workflow(
        name=unique_name("policy-fn"),
        policy=policy,
        policy_principal="dev",
        policy_resource="repo",
    )
    def call_tool() -> str:
        return protected(city="Paris")

    assert call_tool() == "sunny"
    assert backend.sessions[0].requests[0].tool == "get_weather"


def test_policy_binding_validation_and_scope_factory():
    from dspy_agent_tools.durable._policy import build_binding
    from dspy_agent_tools.policy import PolicyScope

    assert build_binding(None, name="x", tenant=None) is None
    with pytest.raises(PolicyConfigurationError, match="require policy"):
        build_binding(None, name="x", tenant=None, policy_principal="p")
    with pytest.raises(PolicyConfigurationError, match="dspy_agent_tools.Policy"):
        build_binding(object(), name="x", tenant=None)
    with pytest.raises(PolicyConfigurationError, match="policy_scope"):
        build_binding(
            make_policy(FakeBackend()),
            name="x",
            tenant=None,
            policy_scope=cast(Any, object()),
        )
    with pytest.raises(PolicyConfigurationError, match="policy_principal"):
        build_binding(
            make_policy(FakeBackend()),
            name="x",
            tenant=None,
            policy_principal=" ",
        )
    with pytest.raises(PolicyConfigurationError, match="policy_resource"):
        build_binding(
            make_policy(FakeBackend()),
            name="x",
            tenant=None,
            policy_resource=" ",
        )

    default_policy = make_policy(
        FakeBackend(),
        default_scope=PolicyScope(
            "s", "default-principal", "default-resource", "default-tenant"
        ),
    )
    default_binding = build_binding(default_policy, name="default", tenant=None)
    assert default_binding is not None
    assert default_binding.principal == "default-principal"
    assert default_binding.resource == "default-resource"
    assert default_binding.tenant == "default-tenant"

    backend = FakeBackend()
    policy = make_policy(backend)
    binding = build_binding(
        policy,
        name="x",
        tenant="t",
        policy_scope=lambda run_id, inputs: PolicyScope(
            run_id, "custom", inputs["resource"]
        ),
    )
    assert binding is not None
    with (
        pytest.raises(PolicyConfigurationError, match="workflow id"),
        binding.session(None, {}),
    ):
        pass
    with binding.session("run-1", {"resource": "custom-resource"}):
        policy.wrap(lambda: None)()
    assert backend.sessions[0].scope.principal == "custom"
    assert backend.sessions[0].scope.resource == "custom-resource"


def test_policy_binding_rejects_different_policy_and_workflow_tools():
    from dspy_agent_tools.durable._policy import build_binding
    from dspy_agent_tools.durable.tool import mark_workflow_tool

    binding = build_binding(
        make_policy(FakeBackend()),
        name="x",
        tenant=None,
        policy_principal="p",
        policy_resource="r",
    )
    assert binding is not None
    other = make_policy(FakeBackend()).wrap(get_weather)
    with pytest.raises(PolicyConfigurationError, match="different Policy"):
        binding.protect(other, "get_weather")

    def workflow_tool() -> None:
        return None

    mark_workflow_tool(workflow_tool)
    with pytest.raises(PolicyConfigurationError, match="workflow-level"):
        binding.protect(workflow_tool, "workflow_tool")


def test_policy_checkpoint_without_wrapper_fails_closed():
    from dspy_agent_tools.durable.exceptions import DurableError
    from dspy_agent_tools.durable.tool import _restore_policy

    with pytest.raises(DurableError, match="cannot be restored"):
        _restore_policy(lambda: None, {"schema_version": 1})


def test_durable_async_tool_checkpoints_policy():
    backend = FakeBackend()
    policy = make_policy(backend)

    async def get_weather_async(city: str) -> str:
        return f"sunny:{city}"

    checkpointed = Durable.tool(
        policy.wrap(get_weather_async), name=unique_name("async-weather")
    )

    @Durable.workflow(
        name=unique_name("async-policy"),
        policy=policy,
        policy_principal="dev",
        policy_resource="repo",
    )
    async def main(*, city: str) -> str:
        return await checkpointed(city=city)

    run = main.start(city="Paris")
    assert run.result() == "sunny:Paris"
    step = next(
        step
        for step in run.steps()
        if step["function_name"].startswith("async-weather")
    )
    assert step["output"]["policy"]["request"]["tool"] == "get_weather_async"


def test_restore_policy_ignores_missing_metadata():
    from dspy_agent_tools.durable.tool import _restore_policy

    assert _restore_policy(lambda: None, None) is None


def test_durable_toolbox_facade_protects_resolved_leaf():
    from dspy_agent_tools import Toolbox

    backend = FakeBackend()
    policy = make_policy(backend)
    box = Toolbox([get_weather], mode="search", policy=policy)
    call_tool = next(tool for tool in box if tool.name == "call_tool")
    agent = Durable(
        _react("question -> answer", []),
        name=unique_name("policy-toolbox"),
        policy=policy,
        policy_principal="dev",
        policy_resource="repo",
    )
    catalog = vars(call_tool.func)["__durable_toolbox_catalog__"]
    wrapped = agent._wrap_toolbox_tool(call_tool, catalog, [])
    with policy.session("facade", principal="dev", resource="repo"):
        assert wrapped.func(name="get_weather", arguments={"city": "Paris"}) == "sunny"
    assert backend.sessions[0].requests[0].tool == "get_weather"


def test_call_tool_restores_policy_checkpoint_from_replay(monkeypatch):
    import dspy_agent_tools.durable.tool as tool_module

    first_backend = FakeBackend()
    first_policy = make_policy(first_backend)

    def tool() -> str:
        return "original"

    with first_policy.session("s", principal="dev", resource="repo"):
        assert first_policy.wrap(tool)() == "original"
    checkpoint = first_policy._checkpoint()
    assert checkpoint is not None

    replay_backend = FakeBackend()
    replay_policy = make_policy(replay_backend)

    def replay_tool() -> str:
        raise AssertionError("the tool body must not run on replay")

    wrapped = replay_policy.wrap(replay_tool)
    monkeypatch.setattr(tool_module, "in_workflow_body", lambda: True)
    monkeypatch.setattr(tool_module, "has_workflow_state", lambda: False)
    monkeypatch.setattr(tool_module, "check_pause", lambda: None)
    monkeypatch.setattr(
        tool_module,
        "_run_sync_step",
        lambda *args, **kwargs: {
            tool_module._TOOL_CHECKPOINT: True,
            "output": "restored",
            "policy": checkpoint,
        },
    )
    with replay_policy.session("s", principal="dev", resource="repo"):
        assert tool_module.call_tool(wrapped, (), {}, name="replay_tool") == "restored"
    assert replay_backend.sessions[0].requests[0].tool == "tool"


def test_call_tool_async_restores_policy_checkpoint_from_replay(monkeypatch):
    import asyncio

    import dspy_agent_tools.durable.tool as tool_module

    first_backend = FakeBackend()
    first_policy = make_policy(first_backend)

    async def tool() -> str:
        return "original"

    async def invoke_once() -> tuple[str, dict[str, Any] | None]:
        output = await first_policy.wrap(tool)()
        # The checkpoint is a ContextVar set by the async policy path, so it
        # must be read in the same context that ran the tool.
        return output, first_policy._checkpoint()

    with first_policy.session("s", principal="dev", resource="repo"):
        output, checkpoint = asyncio.run(invoke_once())
    assert output == "original"
    assert checkpoint is not None

    replay_backend = FakeBackend()
    replay_policy = make_policy(replay_backend)

    async def replay_tool() -> str:
        raise AssertionError("the tool body must not run on replay")

    wrapped = replay_policy.wrap(replay_tool)

    async def no_pause() -> None:
        return None

    async def fake_step(*args, **kwargs):
        return {
            tool_module._TOOL_CHECKPOINT: True,
            "output": "restored",
            "policy": checkpoint,
        }

    monkeypatch.setattr(tool_module, "in_workflow_body", lambda: True)
    monkeypatch.setattr(tool_module, "has_workflow_state", lambda: False)
    monkeypatch.setattr(tool_module, "check_pause_async", no_pause)
    monkeypatch.setattr(tool_module, "_run_step_async", fake_step)
    with replay_policy.session("s", principal="dev", resource="repo"):
        result = asyncio.run(
            tool_module.call_tool_async(wrapped, (), {}, name="replay_tool")
        )
    assert result == "restored"
    assert replay_backend.sessions[0].requests[0].tool == "tool"


def test_patch_on_durable_wrapper_applies_policy_and_reinstruments():
    from dspy_agent_tools import Patch

    backend = FakeBackend()
    policy = make_policy(backend)
    dspy.configure(lm=KeyedLM(ANSWERS))
    agent = Durable(
        _react("question -> answer", []),
        name=unique_name("policy-patch"),
        policy=policy,
        policy_principal="dev",
        policy_resource="repo",
    )
    Patch(agent, tools=get_weather, policy=policy)
    run = agent.start(question="weather?")
    assert run.result().answer == "sunny"
    assert backend.sessions[0].requests[0].tool == "get_weather"
