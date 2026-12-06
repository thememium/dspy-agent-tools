"""Tests for wrapping, sessions, modes, and audit."""

from __future__ import annotations

import asyncio
import copy
import datetime as dt
import inspect
import json
import threading
import uuid
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any, cast

import dspy
import pytest

from dspy_agent_tools import (
    Policy,
    PolicyAuditError,
    PolicyBackendError,
    PolicyConfigurationError,
    PolicyDenied,
    PolicySessionError,
)
from dspy_agent_tools.policy import BackendDecision, PolicyScope

from .conftest import FakeBackend, FakeSession, make_bundle, make_policy

DENY = lambda request: BackendDecision(False, "Deny", reasons=("blocked",))
ALLOW = lambda request: BackendDecision(True, "Allow")


def test_wrap_preserves_metadata_and_binds_defaults():
    def add(a: int, b: int = 2) -> int:
        """Add two values."""
        return a + b

    backend = FakeBackend()
    policy = make_policy(backend)
    wrapped = policy.wrap(add)

    assert inspect.signature(wrapped) == inspect.signature(add)
    assert wrapped.__name__ == "add"
    assert wrapped.__doc__ == "Add two values."

    with policy.session("s", principal="alice", resource="repo"):
        assert wrapped(1) == 3

    assert backend.sessions[0].requests[0].input == {"a": 1, "b": 2}
    assert backend.sessions[0].requests[0].action == "add"


def test_denied_call_never_executes():
    calls: list[int] = []
    backend = FakeBackend(DENY)
    policy = make_policy(backend)

    def delete(path: str) -> str:
        calls.append(1)
        return path

    wrapped = policy.wrap(delete)
    with policy.session("s", principal="alice", resource="repo"):
        with pytest.raises(PolicyDenied) as info:
            wrapped("secret")
    assert calls == []
    assert info.value.tool == "delete"
    assert info.value.decision.reasons == ("blocked",)
    assert info.value.to_dict()["decision"] == "Deny"


def test_on_denied_return_uses_stable_shape():
    backend = FakeBackend(DENY)
    policy = make_policy(backend, on_denied="return")

    def delete(path: str) -> None:
        raise AssertionError("must not run")

    with policy.session("s", principal="alice", resource="repo"):
        result = policy.wrap(delete)("x")
    assert result["error"] == "policy_denied"
    assert result["tool"] == "delete"
    assert result["reasons"] == ["blocked"]
    assert result["mode"] == "enforce"


def test_log_only_executes_and_reports_would_have_denied():
    calls: list[int] = []
    policy = make_policy(FakeBackend(DENY), mode="log_only")

    def delete() -> str:
        calls.append(1)
        return "deleted"

    with policy.session("s", principal="alice", resource="repo"):
        assert policy.wrap(delete)() == "deleted"
    assert calls == [1]


def test_missing_session_fails_closed():
    policy = make_policy(default_scope=None)

    def read() -> str:
        return "x"

    with pytest.raises(PolicySessionError, match="trusted identity"):
        policy.wrap(read)()


def test_constructor_defaults_to_local_scope():
    backend = FakeBackend()
    policy = make_policy(backend)

    assert policy.wrap(lambda: 1)() == 1
    assert backend.sessions[0].requests[0].scope == PolicyScope(
        "default", "local", "local"
    )


def test_default_scope_enables_standalone_calls():
    scope = PolicyScope("s", "alice", "repo")
    backend = FakeBackend()
    policy = make_policy(backend, default_scope=scope)

    def read() -> str:
        return "x"

    assert policy.wrap(read)() == "x"
    assert backend.sessions[0].requests[0].scope == scope
    assert policy.status()["sessions"][0]["references"] == 1
    policy.close()
    with pytest.raises(PolicySessionError, match="closed"):
        policy.wrap(read)()


def test_default_scope_supplies_session_resource():
    scope = PolicyScope("s", "alice", "repo")
    backend = FakeBackend()
    policy = make_policy(backend, default_scope=scope)
    with policy.session("other", principal="bob"):
        policy.wrap(lambda: None)()
    assert backend.sessions[0].requests[0].scope.resource == "repo"


def test_resource_is_required_without_default_scope():
    policy = make_policy(default_scope=None)
    with pytest.raises(PolicyConfigurationError, match="requires resource"):
        with policy.session("s", principal="alice"):
            pass


def test_invalid_scope_values_are_configuration_errors():
    policy = make_policy()
    with pytest.raises(PolicyConfigurationError):
        with policy.session(" ", principal="alice", resource="repo"):
            pass


def test_sessions_reuse_history_and_isolate_tenants():
    backend = FakeBackend()
    policy = make_policy(backend)

    with policy.session("s", principal="alice", resource="repo"):
        with policy.session("s", principal="alice", resource="repo"):
            policy.wrap(lambda: None)()
        assert len(backend.sessions) == 1

    with policy.session("s", principal="alice", resource="repo", tenant_id="a"):
        policy.wrap(lambda: None)()
    with policy.session("s", principal="alice", resource="repo", tenant_id="b"):
        policy.wrap(lambda: None)()
    assert len(backend.sessions) == 3
    assert backend.sessions[1].closed
    assert backend.sessions[2].closed


def test_nested_scopes_restore_nearest_policy_session():
    backend = FakeBackend()
    policy = make_policy(backend)
    with policy.session("outer", principal="a", resource="r"):
        outer = backend.sessions[0]
        with policy.session("inner", principal="b", resource="r"):
            inner = backend.sessions[1]
            policy.wrap(lambda: None)()
            assert inner.requests
        policy.wrap(lambda: None)()
        assert len(outer.requests) == 1
        assert len(inner.requests) == 1


def test_reentrant_nested_tool_calls_are_allowed():
    backend = FakeBackend()
    policy = make_policy(backend)
    inner = policy.wrap(lambda: "inner")
    outer = policy.wrap(lambda: inner())
    with policy.session("s", principal="a", resource="r"):
        assert outer() == "inner"
    assert len(backend.sessions[0].requests) == 2


def test_wrap_collections_and_names():
    backend = FakeBackend()
    policy = make_policy(backend)

    def one() -> int:
        return 1

    def two() -> int:
        return 2

    with policy.session("s", principal="a", resource="r"):
        wrapped = policy.wrap([one, two])
        assert [tool() for tool in wrapped] == [1, 2]
        named = policy.wrap(one, name="rename")
        assert named() == 1
    assert [request.tool for request in backend.sessions[0].requests] == [
        "one",
        "two",
        "rename",
    ]
    with pytest.raises(PolicyConfigurationError, match="single tool"):
        policy.wrap([one, two], name="x")


def test_wrap_rejects_non_tools():
    policy = make_policy()
    with pytest.raises(TypeError, match="does not accept strings"):
        policy.wrap("x")
    with pytest.raises(TypeError, match="takes functions"):
        policy.wrap(42)


def test_action_resolution_forms():
    backend = FakeBackend()
    policy = make_policy(
        backend,
        action="Agent::Action::{tool}_v2",
        actions={"fixed": "Agent::Action::Fixed"},
    )

    def templated() -> None:
        return None

    def fixed() -> None:
        return None

    with policy.session("s", principal="a", resource="r"):
        policy.wrap(templated)()
        policy.wrap(fixed)()
    assert backend.sessions[0].requests[0].action == "Agent::Action::templated_v2"
    assert backend.sessions[0].requests[1].action == "Agent::Action::Fixed"

    backend2 = FakeBackend()
    policy2 = make_policy(backend2, action=lambda name: f"Custom::{name}")
    with policy2.session("s", principal="a", resource="r"):
        policy2.wrap(templated)()
    assert backend2.sessions[0].requests[0].action == "Custom::templated"


def test_wrap_action_and_resource_overrides():
    backend = FakeBackend()
    policy = make_policy(backend)
    with policy.session("s", principal="a", resource="scope-resource"):
        policy.wrap(
            lambda: None,
            action="Fixed::Action",
            resource="override-resource",
        )()
    request = backend.sessions[0].requests[0]
    assert request.action == "Fixed::Action"
    assert request.resource == "override-resource"


def test_resource_and_principal_resolvers():
    backend = FakeBackend()
    policy = make_policy(
        backend,
        principal=lambda scope: f"typed::{scope.principal}",
        resource=lambda scope: scope.resource.upper(),
    )
    with policy.session("s", principal="alice", resource="repo"):
        policy.wrap(lambda: None)()
    request = backend.sessions[0].requests[0]
    assert request.principal == "typed::alice"
    assert request.resource == "REPO"


def test_invalid_resolvers_are_rejected():
    policy = make_policy(action=42)  # type: ignore[arg-type]
    with policy.session("s", principal="a", resource="r"):
        with pytest.raises(PolicyConfigurationError, match="action must be"):
            policy.wrap(lambda: None)

    policy = make_policy(action="{tool}:{missing}")
    with policy.session("s", principal="a", resource="r"):
        with pytest.raises(PolicyConfigurationError, match="action template"):
            policy.wrap(lambda: None)
    policy = make_policy(resource="")
    with pytest.raises(PolicyConfigurationError, match="resource must be"):
        policy.wrap(lambda: None, resource="")


def test_input_mapper_must_return_mapping():
    policy = make_policy(input=lambda name, payload, scope: ["bad"])  # type: ignore[arg-type]
    with policy.session("s", principal="a", resource="r"):
        with pytest.raises(PolicyConfigurationError, match="must return a mapping"):
            policy.wrap(lambda x=1: x)()


def test_policy_input_values_are_canonicalized():
    backend = FakeBackend()

    @dataclass
    class Item:
        name: str

    class Color(Enum):
        RED = "red"

    policy = make_policy(backend)
    value = {
        "path": Path("/tmp/x"),
        "when": dt.datetime(2026, 1, 1, tzinfo=dt.UTC),
        "id": uuid.UUID(int=1),
        "item": Item("x"),
        "color": Color.RED,
        "nested": [1, (2,)],
    }
    with policy.session("s", principal="a", resource="r"):
        policy.wrap(lambda **kwargs: None)(**value)
    sent = backend.sessions[0].requests[0].input["kwargs"]
    assert sent["path"] == "/tmp/x"
    assert sent["when"].startswith("2026-01-01")
    assert sent["id"] == str(uuid.UUID(int=1))
    assert sent["item"] == {"name": "x"}
    assert sent["color"] == "red"
    assert sent["nested"] == [1, [2]]


def test_unsupported_inputs_fail_before_execution():
    calls: list[int] = []
    policy = make_policy()

    def tool(value: Any) -> None:
        calls.append(1)

    with policy.session("s", principal="a", resource="r"):
        with pytest.raises(PolicyConfigurationError, match="unsupported object"):
            policy.wrap(tool)(object())
        with pytest.raises(PolicyConfigurationError, match="finite"):
            policy.wrap(tool)(float("nan"))
    assert calls == []


def test_sync_tool_returning_coroutine_is_rejected():
    policy = make_policy()

    async def result() -> int:
        return 1

    def tool() -> Any:
        return result()

    with policy.session("s", principal="a", resource="r"):
        with pytest.raises(PolicyConfigurationError, match="asynchronous"):
            policy.wrap(tool)()


def test_async_tool_allows_and_denies():
    calls: list[int] = []

    async def tool(value: int) -> int:
        calls.append(value)
        return value

    policy = make_policy(FakeBackend(DENY))
    with policy.session("s", principal="a", resource="r"):
        with pytest.raises(PolicyDenied):
            asyncio.run(policy.wrap(tool)(1))
    assert calls == []

    policy = make_policy(FakeBackend())
    with policy.session("s", principal="a", resource="r"):
        assert asyncio.run(policy.wrap(tool)(2)) == 2
    assert calls == [2]


def test_async_backend_authorize_async():
    class AsyncSession(FakeSession):
        async def authorize_async(self, request):
            self.requests.append(request)
            return BackendDecision(True, "Allow")

    class AsyncBackend(FakeBackend):
        def open(self, bundle, scope):
            session = AsyncSession(self.decide, capabilities=self.capabilities)
            self.sessions.append(session)
            return session

    backend = AsyncBackend()
    policy = make_policy(backend)

    async def tool() -> str:
        return "ok"

    with policy.session("s", principal="a", resource="r"):
        assert asyncio.run(policy.wrap(tool)()) == "ok"
    assert backend.sessions[0].requests


def test_async_observe_failure_marks_unhealthy():
    backend = FakeBackend()
    policy = make_policy(backend)

    async def tool() -> str:
        return "ok"

    with policy.session("s", principal="a", resource="r") as session:
        cast(Any, session.backend).observe_error = RuntimeError("history down")
        assert asyncio.run(policy.wrap(tool)()) == "ok"
        assert session.unhealthy
        with pytest.raises(PolicySessionError, match="unhealthy"):
            asyncio.run(policy.wrap(tool)())


def test_outcome_mapper_and_observe_event():
    backend = FakeBackend()
    policy = make_policy(backend, outcomes={"tool": lambda value: "failure"})

    def tool() -> dict[str, str]:
        return {"status": "failed"}

    with policy.session("s", principal="a", resource="r"):
        policy.wrap(tool)()
    event = backend.sessions[0].events[0]
    assert event.kind == "response"
    assert event.outcome == "failure"
    assert event.output == {"status": "failed"}


def test_outcome_mapper_errors_and_unknown_values():
    backend = FakeBackend()
    policy = make_policy(backend, outcomes={"tool": lambda value: 1 / 0})

    def tool() -> int:
        return 1

    with policy.session("s", principal="a", resource="r"):
        assert policy.wrap(tool)() == 1
    assert backend.sessions[0].events[0].outcome == "unknown"

    backend = FakeBackend()
    policy = make_policy(backend, outcomes={"tool": lambda value: "weird"})
    with policy.session("s", principal="a", resource="r"):
        policy.wrap(tool)()
    assert backend.sessions[0].events[0].outcome == "unknown"


def test_backend_validation_and_open_failures():
    backend = FakeBackend()
    backend.validate_error = ValueError("bad")
    with pytest.raises(PolicyConfigurationError, match="rejected the bundle"):
        Policy(make_bundle(), backend=backend)

    backend = FakeBackend()
    backend.open_error = RuntimeError("no engine")
    policy = make_policy(backend)
    with pytest.raises(PolicyBackendError, match="no engine"):
        with policy.session("s", principal="a", resource="r"):
            pass


def test_authorize_failure_does_not_execute():
    calls: list[int] = []

    def boom(request):
        raise RuntimeError("engine offline")

    policy = make_policy(FakeBackend(boom))
    with policy.session("s", principal="a", resource="r"):
        with pytest.raises(PolicyBackendError, match="engine offline"):
            policy.wrap(lambda: calls.append(1))()
    assert calls == []


def test_backend_must_return_backend_decision():
    policy = make_policy(FakeBackend(cast(Any, lambda request: "Allow")))
    with policy.session("s", principal="a", resource="r"):
        with pytest.raises(PolicyBackendError, match="BackendDecision"):
            policy.wrap(lambda: None)()


def test_jsonl_audit_records_without_raw_arguments(tmp_path: Path):
    path = tmp_path / "audit.jsonl"
    policy = make_policy(audit=path)

    def tool(secret: str) -> str:
        return secret

    with policy.session("s", principal="alice", resource="repo"):
        policy.wrap(tool)("hunter2")
    records = [json.loads(line) for line in path.read_text().splitlines()]
    assert [record["event"] for record in records] == [
        "session.open",
        "tool.request",
        "policy.decision",
        "tool.response",
        "session.close",
    ]
    assert "hunter2" not in path.read_text()
    assert records[1]["input_keys"] == ["secret"]
    assert records[2]["effective_action"] == "allowed"


def test_denial_audit_and_log_only_audit(tmp_path: Path):
    path = tmp_path / "audit.jsonl"
    policy = make_policy(FakeBackend(DENY), audit=path, mode="log_only")
    with policy.session("s", principal="a", resource="r"):
        policy.wrap(lambda: None)()
    decision = next(
        json.loads(line)
        for line in path.read_text().splitlines()
        if '"policy.decision"' in line
    )
    assert decision["effective_action"] == "would_have_denied"


def test_invalid_audit_sink_is_rejected():
    with pytest.raises(PolicyConfigurationError, match="audit must be"):
        make_policy(audit=object())  # type: ignore[arg-type]


def test_audit_failure_before_execution_stops_the_call():
    calls: list[int] = []

    class Failing:
        def emit(self, event):
            raise OSError("disk full")

    policy = make_policy(audit=Failing())
    with pytest.raises(PolicyAuditError, match="disk full"):
        with policy.session("s", principal="a", resource="r"):
            policy.wrap(lambda: calls.append(1))()
    assert calls == []


def test_audit_failure_after_execution_marks_unhealthy():
    calls: list[int] = []

    class FailingResponse:
        def emit(self, event):
            if event["event"] == "tool.response":
                raise OSError("disk full")

    policy = make_policy(audit=FailingResponse())
    with policy.session("s", principal="a", resource="r") as session:
        assert policy.wrap(lambda: calls.append(1))() is None
        assert session.unhealthy
        assert "disk full" in (session.last_audit_error or "")
        with pytest.raises(PolicySessionError, match="unhealthy"):
            policy.wrap(lambda: calls.append(1))()
    assert calls == [1]


def test_session_open_audit_failure_closes_backend():
    class FailingOpen:
        def emit(self, event):
            if event["event"] == "session.open":
                raise OSError("no audit")

    backend = FakeBackend()
    policy = make_policy(backend, audit=FailingOpen())
    with pytest.raises(PolicyAuditError, match="no audit"):
        with policy.session("s", principal="a", resource="r"):
            pass
    assert backend.sessions[0].closed
    assert policy.status()["sessions"] == []


def test_dspy_tool_metadata_is_preserved_and_original_is_untouched():
    def add(a: int, b: int = 1) -> int:
        """Add values."""
        return a + b

    original = dspy.Tool(add, name="sum", desc="Sum.", arg_desc={"a": "left"})
    backend = FakeBackend()
    policy = make_policy(backend)
    wrapped = policy.wrap(original)

    assert wrapped is not original
    assert wrapped.name == "sum"
    assert wrapped.desc == "Sum."
    assert wrapped.args == original.args
    assert wrapped.arg_desc == {"a": "left"}
    assert original.func is add

    with policy.session("s", principal="a", resource="r"):
        assert wrapped(a=2) == 3
    assert backend.sessions[0].requests[0].tool == "sum"


def test_async_dspy_tool_acall():
    async def greet(name: str = "world") -> str:
        return f"hello {name}"

    policy = make_policy()
    tool = policy.wrap(dspy.Tool(greet))
    with policy.session("s", principal="a", resource="r"):
        assert asyncio.run(tool.acall(name="bob")) == "hello bob"


def test_repeated_wrapping_is_idempotent_and_rejects_other_policies():
    def tool() -> None:
        return None

    policy = make_policy()
    wrapped = policy.wrap(tool)
    assert policy.wrap(wrapped) is wrapped
    other = make_policy()
    with pytest.raises(PolicyConfigurationError, match="different Policy"):
        other.wrap(wrapped)


def test_wrapping_a_toolbox_applies_to_leaves():
    from dspy_agent_tools import Toolbox

    def add(a: int, b: int) -> int:
        return a + b

    toolbox = Toolbox([add], mode="search")
    wrapped = make_policy().wrap(toolbox)
    assert isinstance(wrapped, Toolbox)
    assert wrapped.mode == "search"
    assert wrapped.entries[0].name == "add"
    assert wrapped.entries[0].tool.name == "add"


def test_mixed_sync_async_execution_is_rejected():
    policy = make_policy()
    with policy.session("s", principal="a", resource="r") as session:
        started = threading.Event()
        release = threading.Event()

        async def hold():
            async with session.serialized_async():
                started.set()
                await asyncio.to_thread(release.wait)

        thread = threading.Thread(target=lambda: asyncio.run(hold()))
        thread.start()
        assert started.wait(2)
        with pytest.raises(PolicySessionError, match="sync policy call"):
            with session.serialized():
                pass
        release.set()
        thread.join()

        errors: list[BaseException] = []

        async def enter_from_thread() -> None:
            async with session.serialized_async():
                pass

        def run() -> None:
            try:
                asyncio.run(enter_from_thread())
            except BaseException as exc:  # noqa: BLE001 - observed by the test
                errors.append(exc)

        with session.serialized():
            thread = threading.Thread(target=run)
            thread.start()
            thread.join()
        assert isinstance(errors[0], PolicySessionError)


def test_async_side_rejects_a_sync_holder():
    policy = make_policy()
    with policy.session("s", principal="a", resource="r") as session:
        started = threading.Event()
        release = threading.Event()

        def hold():
            with session.serialized():
                started.set()
                release.wait()

        thread = threading.Thread(target=hold)
        thread.start()
        assert started.wait(2)

        async def enter():
            async with session.serialized_async():
                pass

        with pytest.raises(PolicySessionError, match="async policy call"):
            asyncio.run(enter())
        release.set()
        thread.join()


def test_close_and_status():
    backend = FakeBackend()
    policy = make_policy(backend)
    tool = policy.wrap(lambda: None)
    with policy.session("s", principal="a", resource="r"):
        assert policy.status()["sessions"][0]["references"] == 1
        policy.close()
        assert policy.status() == {"closed": True, "sessions": []}
        assert backend.sessions[0].closed
        with pytest.raises(PolicySessionError, match="closed"):
            tool()
    policy.close()
    with pytest.raises(PolicySessionError, match="closed"):
        with policy.session("s", principal="a", resource="r"):
            pass


def test_describe_reports_loaded_state():
    backend = FakeBackend()
    backend.warnings = ("careful",)
    policy = make_policy(backend)
    described = policy.describe()
    assert described["backend"] == "fake"
    assert described["warnings"] == ["careful"]
    assert described["policy_hash"].startswith("sha256:")
    assert described["manifest"] is False


def test_invalid_constructor_options():
    with pytest.raises(PolicyConfigurationError, match="unknown mode"):
        make_policy(mode="audit")  # type: ignore[arg-type]
    with pytest.raises(PolicyConfigurationError, match="unknown on_denied"):
        make_policy(on_denied="ignore")  # type: ignore[arg-type]
    with pytest.raises(PolicyConfigurationError, match="PolicyBundle"):
        Policy(cast(Any, "not a bundle"), backend=FakeBackend())
    with pytest.raises(PolicyConfigurationError, match="default_scope"):
        make_policy(default_scope="scope")  # type: ignore[arg-type]


def test_from_source_and_from_directory_constructors(tmp_path: Path):
    backend = FakeBackend()
    policy = Policy.from_source(
        "permit (principal, action, resource);",
        policy_schema="namespace Agent {}",
        backend=backend,
    )
    assert policy._backend is backend

    (tmp_path / "a.dw").write_text("permit (principal, action, resource);")
    (tmp_path / "schema.cedarschema").write_text("namespace Agent {}")
    policy = Policy.from_directory(tmp_path, backend=FakeBackend())
    assert policy.describe()["policies"] == ["a.dw"]


def test_factory_constructors_supply_a_local_scope():
    backend = FakeBackend()
    policy = Policy.from_source(
        "permit (principal, action, resource);",
        policy_schema="namespace Agent {}",
        backend=backend,
    )

    assert policy.wrap(lambda: 1)() == 1
    request = backend.sessions[0].requests[0]
    assert request.scope == PolicyScope("default", "local", "local")


def test_from_directory_defaults_to_local_scope(tmp_path: Path):
    backend = FakeBackend()
    (tmp_path / "a.dw").write_text("permit (principal, action, resource);")
    (tmp_path / "schema.cedarschema").write_text("namespace Agent {}")
    policy = Policy.from_directory(tmp_path, backend=backend)

    assert policy.wrap(lambda: 1)() == 1
    assert backend.sessions[0].requests[0].scope == PolicyScope(
        "default", "local", "local"
    )


def test_constructor_accepts_tools_and_source_directly():
    backend = FakeBackend()
    policy = Policy(
        source="permit (principal, action, resource);",
        policy_schema="namespace Agent {}",
        tools=[lambda: 1],
        backend=backend,
    )

    assert len(policy) == 1
    assert next(iter(policy))() == 1
    assert backend.sessions[0].requests[0].scope == PolicyScope(
        "default", "local", "local"
    )


def test_constructor_accepts_tools_and_directory_directly(tmp_path: Path):
    (tmp_path / "a.dw").write_text("permit (principal, action, resource);")
    (tmp_path / "schema.cedarschema").write_text("namespace Agent {}")
    policy = Policy(
        directory=tmp_path,
        tools=[lambda: 2],
        backend=FakeBackend(),
    )

    assert policy.tools[0]() == 2


def test_constructor_accepts_files_directly(tmp_path: Path):
    (tmp_path / "a.dw").write_text("permit (principal, action, resource);")
    (tmp_path / "schema.cedarschema").write_text("namespace Agent {}")
    policy = Policy(
        files=[tmp_path / "a.dw"],
        policy_schema=tmp_path / "schema.cedarschema",
        tools=[lambda: 3],
        backend=FakeBackend(),
    )

    assert policy[0]() == 3


def test_constructor_accepts_session_identity():
    backend = FakeBackend()
    policy = Policy(
        make_bundle(),
        backend=backend,
        session="conversation-1",
        principal="developer-42",
        resource="workspace-7",
        tools=[lambda: 1],
    )

    assert policy.tools[0]() == 1
    assert backend.sessions[0].requests[0].scope == PolicyScope(
        "conversation-1", "developer-42", "workspace-7"
    )


def test_open_session_reuses_one_backend_across_policies():
    source_backend = FakeBackend()
    source = make_policy(source_backend, default_scope=None)
    session = source.open_session(
        "conversation-1", principal="developer-42", resource="workspace-7"
    )
    try:
        first = Policy(
            make_bundle(),
            backend=FakeBackend(),
            session=session,
            tools=[lambda: 1],
        )
        second = Policy(
            make_bundle(),
            backend=FakeBackend(),
            session=session,
            tools=[lambda: 2],
        )

        assert first.tools[0]() == 1
        assert second.tools[0]() == 2
        assert len(source_backend.sessions) == 1
        assert len(source_backend.sessions[0].requests) == 2
        first.close()
        assert second.tools[0]() == 2
    finally:
        source.close_session(session)

    assert session._closed
    with pytest.raises(PolicySessionError, match="closed"):
        second.tools[0]()


def test_open_session_release_and_validation():
    source_backend = FakeBackend()
    source = make_policy(source_backend, default_scope=None)
    session = source.open_session("run-1", principal="dev", resource="repo")
    session.release()
    assert session._closed
    assert source.status()["sessions"] == []

    with pytest.raises(PolicyConfigurationError, match="requires resource"):
        source.open_session("run-2", principal="dev")
    with pytest.raises(PolicyConfigurationError):
        source.open_session(" ", principal="dev", resource="repo")
    with pytest.raises(PolicyConfigurationError, match="requires a PolicySession"):
        source.close_session(object())  # ty: ignore[invalid-argument-type]

    local = make_policy(FakeBackend())
    local_session = local.open_session("run-3", principal="dev")
    assert local_session.scope.resource == "local"
    local.close_session(local_session)

    other = make_policy(FakeBackend(), default_scope=None)
    other_session = other.open_session("other", principal="dev", resource="repo")
    with pytest.raises(PolicyConfigurationError, match="different Policy"):
        source.close_session(other_session)
    other.close_session(other_session)


def test_constructor_accepts_policy_session_and_reuses_backend():
    source_backend = FakeBackend()
    source = make_policy(source_backend, default_scope=None)
    with source.session(
        "conversation-1", principal="developer-42", resource="workspace-7"
    ) as session:
        backend = FakeBackend()
        policy = Policy(
            make_bundle(),
            backend=backend,
            session=session,
            tools=[lambda: 1],
        )

        assert policy.tools[0]() == 1
        assert policy.tools[0]() == 1
        assert backend.sessions == []
        assert source_backend.sessions[0].requests[0].scope == session.scope
        assert len(source_backend.sessions[0].requests) == 2
        policy.close()
        assert not session._closed
        with pytest.raises(PolicySessionError, match="closed"):
            policy.tools[0]()

    with pytest.raises(PolicyConfigurationError, match="PolicySession"):
        Policy(
            make_bundle(),
            backend=FakeBackend(),
            session=session,
            session_id="other",
        )
    with pytest.raises(PolicyConfigurationError, match="session= or scope="):
        Policy(
            make_bundle(),
            backend=FakeBackend(),
            session=session,
            scope=session.scope,
        )


def test_constructor_accepts_session_identity_keywords_and_scope():
    backend = FakeBackend()
    scope = PolicyScope("run-2", "dev-42", "workspace-7", "tenant-a")
    policy = Policy(make_bundle(), backend=backend, session=scope)
    policy.wrap(lambda: 2)()
    assert backend.sessions[0].requests[0].scope == scope

    backend = FakeBackend()
    policy = Policy(
        make_bundle(),
        backend=backend,
        session_id="run-3",
        session_principal="dev-43",
        session_resource="workspace-8",
        tenant_id="tenant-b",
    )
    policy.wrap(lambda: 3)()
    assert backend.sessions[0].requests[0].scope == PolicyScope(
        "run-3", "dev-43", "workspace-8", "tenant-b"
    )


def test_constructor_session_identity_conflicts_are_rejected():
    scope = PolicyScope("s", "a", "r")
    with pytest.raises(PolicyConfigurationError, match="session=PolicyScope"):
        Policy(
            make_bundle(),
            backend=FakeBackend(),
            session=scope,
            session_id="other",
        )
    with pytest.raises(PolicyConfigurationError, match="session= or scope="):
        Policy(make_bundle(), backend=FakeBackend(), session=scope, scope=scope)
    with pytest.raises(PolicyConfigurationError, match="session= or scope="):
        Policy(make_bundle(), backend=FakeBackend(), session="s", scope=scope)
    with pytest.raises(PolicyConfigurationError, match="session must be"):
        Policy(make_bundle(), backend=FakeBackend(), session=object())  # ty: ignore[invalid-argument-type]
    with pytest.raises(PolicyConfigurationError, match="disagree"):
        Policy(
            make_bundle(),
            backend=FakeBackend(),
            session="a",
            session_id="b",
        )
    with pytest.raises(PolicyConfigurationError, match="principal=.*disagree"):
        Policy(
            make_bundle(),
            backend=FakeBackend(),
            session="a",
            principal="one",
            session_principal="two",
        )
    with pytest.raises(PolicyConfigurationError, match="resource=.*disagree"):
        Policy(
            make_bundle(),
            backend=FakeBackend(),
            session="a",
            resource="one",
            session_resource="two",
        )


def test_constructor_scope_alias_and_conflict():
    backend = FakeBackend()
    scope = PolicyScope("conversation-1", "developer-42", "workspace-7")
    policy = Policy(make_bundle(), backend=backend, scope=scope)
    policy.wrap(lambda: 1)()
    assert backend.sessions[0].requests[0].scope == scope

    with pytest.raises(PolicyConfigurationError, match="scope= or default_scope"):
        Policy(
            make_bundle(),
            backend=backend,
            scope=scope,
            default_scope=PolicyScope("other", "a", "r"),
        )


def test_constructor_source_and_files_validation(tmp_path: Path):
    with pytest.raises(PolicyConfigurationError, match="source= requires"):
        Policy(source="permit (principal, action, resource);")
    with pytest.raises(PolicyConfigurationError, match="files= must contain"):
        Policy(files=[], policy_schema="namespace Agent {}")
    with pytest.raises(PolicyConfigurationError, match="files= requires"):
        Policy(files=[tmp_path / "a.dw"])


def test_constructor_requires_exactly_one_policy_source(tmp_path: Path):
    with pytest.raises(PolicyConfigurationError, match="exactly one"):
        Policy(tools=[])
    with pytest.raises(PolicyConfigurationError, match="exactly one"):
        Policy(make_bundle(), directory=tmp_path)


def test_factory_scope_override_uses_trusted_identity():
    backend = FakeBackend()
    scope = PolicyScope("conversation-1", "developer-42", "workspace-7")
    policy = Policy.from_source(
        "permit (principal, action, resource);",
        policy_schema="namespace Agent {}",
        backend=backend,
        scope=scope,
    )

    assert policy.wrap(lambda: 1)() == 1
    assert backend.sessions[0].requests[0].scope == scope


def test_factory_rejects_scope_and_default_scope_together():
    with pytest.raises(PolicyConfigurationError, match="scope= or default_scope"):
        Policy.from_source(
            "permit (principal, action, resource);",
            policy_schema="namespace Agent {}",
            backend=FakeBackend(),
            scope=PolicyScope("s", "a", "r"),
            default_scope=PolicyScope("d", "b", "q"),
        )


def test_default_scope_reuses_one_session():
    backend = FakeBackend()
    policy = make_policy(backend, default_scope=PolicyScope("s", "a", "r"))
    tool = policy.wrap(lambda: 1)
    assert tool() == 1
    assert tool() == 1
    assert len(backend.sessions) == 1


def test_tool_exception_is_audited_and_observed():
    backend = FakeBackend()

    def tool() -> None:
        raise ValueError("nope")

    policy = make_policy(backend)
    with policy.session("s", principal="a", resource="r"):
        with pytest.raises(ValueError, match="nope"):
            policy.wrap(tool)()
    event = backend.sessions[0].events[0]
    assert event.kind == "error"
    assert event.outcome == "failure"
    assert "ValueError" in (event.error or "")


def test_async_tool_exception_is_audited_and_observed():
    backend = FakeBackend()

    async def tool() -> None:
        raise ValueError("nope")

    policy = make_policy(backend)
    with policy.session("s", principal="a", resource="r"):
        with pytest.raises(ValueError, match="nope"):
            asyncio.run(policy.wrap(tool)())
    event = backend.sessions[0].events[0]
    assert event.kind == "error"
    assert event.outcome == "failure"


def test_empty_action_resource_and_principal_resolvers():
    policy = make_policy(action="")
    with policy.session("s", principal="a", resource="r"):
        with pytest.raises(PolicyConfigurationError, match="empty action"):
            policy.wrap(lambda: None)

    policy = make_policy(resource=lambda scope: "")
    with policy.session("s", principal="a", resource="r"):
        with pytest.raises(PolicyConfigurationError, match="resource resolver"):
            policy.wrap(lambda: None)()

    policy = make_policy(principal=lambda scope: "")
    with policy.session("s", principal="a", resource="r"):
        with pytest.raises(PolicyConfigurationError, match="principal resolver"):
            policy.wrap(lambda: None)()


def test_async_backend_authorize_error_is_fail_closed():
    class BrokenSession(FakeSession):
        async def authorize_async(self, request):
            raise RuntimeError("async engine offline")

    class AlsoBrokenSession(FakeSession):
        async def authorize_async(self, request):
            raise PolicyBackendError("policy backend unavailable")

    class BrokenBackend(FakeBackend):
        def open(self, bundle, scope):
            session = BrokenSession(self.decide, capabilities=self.capabilities)
            self.sessions.append(session)
            return session

    policy = make_policy(BrokenBackend())

    async def tool() -> str:
        return "never"

    with policy.session("s", principal="a", resource="r"):
        with pytest.raises(PolicyBackendError, match="async engine offline"):
            asyncio.run(policy.wrap(tool)())

    class AlsoBrokenBackend(FakeBackend):
        def open(self, bundle, scope):
            session = AlsoBrokenSession(self.decide, capabilities=self.capabilities)
            self.sessions.append(session)
            return session

    policy = make_policy(AlsoBrokenBackend())
    with policy.session("s", principal="a", resource="r"):
        with pytest.raises(PolicyBackendError, match="policy backend unavailable"):
            asyncio.run(policy.wrap(tool)())


def test_session_close_audit_failure_marks_unhealthy():
    class FailingClose:
        def emit(self, event):
            if event["event"] == "session.close":
                raise OSError("close audit failed")

    policy = make_policy(audit=FailingClose())
    with policy.session("s", principal="a", resource="r") as session:
        policy.wrap(lambda: None)()
    assert session.unhealthy
    assert "close audit failed" in (session.last_audit_error or "")


def test_policy_close_reports_backend_close_error():
    backend = FakeBackend()
    policy = make_policy(backend)
    with policy.session("s", principal="a", resource="r") as session:
        cast(Any, session.backend).close_error = RuntimeError("cannot close")
        with pytest.raises(PolicyBackendError, match="cannot close"):
            policy.close()


def test_policy_context_manager():
    backend = FakeBackend()
    with make_policy(backend) as policy:
        with policy.session("s", principal="a", resource="r"):
            policy.wrap(lambda: None)()
    assert backend.sessions[0].closed


def test_canonical_mapping_edge_cases():
    from dspy_agent_tools.policy.policy import _canonical_mapping

    with pytest.raises(PolicyConfigurationError, match="must be a mapping"):
        _canonical_mapping(cast(Any, "x"), "where")

    backend = FakeBackend()
    policy = make_policy(backend, input=lambda name, payload, scope: {1: "x"})
    with policy.session("s", principal="a", resource="r"):
        with pytest.raises(PolicyConfigurationError, match="keys must be strings"):
            policy.wrap(lambda: None)()

    backend = FakeBackend()
    policy = make_policy(backend)

    def number(value: float) -> None:
        del value

    with policy.session("s", principal="a", resource="r"):
        policy.wrap(number)(1.5)
    assert backend.sessions[0].requests[0].input == {"value": 1.5}


def test_unrepresentable_tool_output_is_omitted():
    backend = FakeBackend()
    policy = make_policy(backend)

    def tool() -> object:
        return object()

    with policy.session("s", principal="a", resource="r"):
        assert isinstance(policy.wrap(tool)(), object)
    assert backend.sessions[0].events[0].output is None


def test_tool_name_fallback_and_signatureless_callables():
    class Callable:
        def __call__(self) -> str:
            return "called"

    backend = FakeBackend()
    policy = make_policy(backend)
    with policy.session("s", principal="a", resource="r"):
        assert policy.wrap(Callable())() == "called"
        assert isinstance(policy.wrap(range)(0, 2), range)
    assert backend.sessions[0].requests[0].tool == "Callable"
    assert backend.sessions[0].requests[1].input == {"args": [0, 2], "kwargs": {}}


def test_dspy_tool_already_wrapped_by_another_policy():
    tool = dspy.Tool(lambda: None)
    first = make_policy()
    wrapped = first.wrap(tool)
    with pytest.raises(PolicyConfigurationError, match="different Policy"):
        make_policy().wrap(wrapped)


def test_wrap_target_rejects_non_callable():
    from dspy_agent_tools.policy.tool import ToolPolicy, wrap_target

    spec = ToolPolicy(
        name="x",
        action="Agent::Action::x",
        input=lambda name, payload, scope: payload,
        resource=lambda scope: scope.resource,
    )
    with pytest.raises(TypeError, match="takes functions"):
        wrap_target(42, make_policy(), spec)


def test_policy_denied_is_picklable():
    import pickle

    denied = PolicyDenied(
        "tool",
        dspy_agent_tools_policy_decision(),
    )
    restored = pickle.loads(pickle.dumps(denied))
    assert restored.tool == "tool"
    assert restored.decision.allowed is False


def dspy_agent_tools_policy_decision():
    from dspy_agent_tools.policy import PolicyDecision

    return PolicyDecision(
        allowed=False,
        policy_hash="sha256:x",
        mode="enforce",
        decision="Deny",
        reasons=("no",),
    )


def test_scope_and_decision_models():
    with pytest.raises(ValueError, match="tenant_id"):
        PolicyScope("s", "a", "r", tenant_id=" ")
    decision = dspy_agent_tools_policy_decision()
    assert decision.denied is True
    assert decision.to_dict()["reasons"] == ["no"]


def test_jsonl_sink_close_is_terminal(tmp_path: Path):
    from dspy_agent_tools.policy.audit import JsonlAuditSink

    sink = JsonlAuditSink(tmp_path / "nested" / "audit.jsonl")
    sink.close()
    sink.close()
    with pytest.raises(OSError, match="closed"):
        sink.emit({"event": "x"})


def test_backend_open_policy_error_is_preserved():
    class Opening(FakeBackend):
        def open(self, bundle, scope):
            raise PolicyBackendError("cannot open")

    policy = make_policy(Opening())
    with pytest.raises(PolicyBackendError, match="cannot open"):
        with policy.session("s", principal="a", resource="r"):
            pass


def test_policy_session_context_and_idempotent_close():
    policy = make_policy()
    with policy.session("s", principal="a", resource="r") as session:
        with session:
            pass
        session.close()
        session.close()
    assert session._closed


def test_policy_session_close_error():
    policy = make_policy()
    with policy.session("s", principal="a", resource="r") as open_session:
        cast(Any, open_session.backend).close_error = RuntimeError("close failed")
        with pytest.raises(PolicyBackendError, match="close failed"):
            open_session.close()


def test_async_reentrant_nested_calls():
    backend = FakeBackend()
    policy = make_policy(backend)

    async def inner() -> str:
        return "inner"

    async def outer() -> str:
        return await wrapped_inner()

    wrapped_inner = policy.wrap(inner)
    wrapped_outer = policy.wrap(outer)

    with policy.session("s", principal="a", resource="r"):
        assert asyncio.run(wrapped_outer()) == "inner"
    assert len(backend.sessions[0].requests) == 2


def test_manually_closed_session_fails_closed():
    policy = make_policy()
    tool = policy.wrap(lambda: None)
    with policy.session("s", principal="a", resource="r") as session:
        session.close()
        with pytest.raises(PolicySessionError, match="closed"):
            tool()


def test_observe_event_requires_a_capable_backend():
    policy = make_policy()
    with policy.session("s", principal="a", resource="r"):
        with pytest.raises(PolicyConfigurationError, match="cannot observe"):
            policy.observe_event("approval.resolved", approved=True)


def test_observe_event_records_trusted_evidence(tmp_path: Path):
    backend = FakeBackend()
    backend.capabilities = type(backend.capabilities)(
        observes_outcomes=True, observes_events=True
    )
    audit = tmp_path / "audit.jsonl"
    policy = make_policy(backend, audit=audit)
    with policy.session("s", principal="a", resource="r") as session:
        policy.observe_event(
            "approval.resolved",
            tool="deploy",
            approved=True,
            outcome="success",
        )
    event = cast(Any, session.backend).events[0]
    assert event.kind == "approval.resolved"
    assert event.input == {"approved": True}
    assert event.outcome == "success"
    records = [json.loads(line) for line in audit.read_text().splitlines()]
    observed = next(record for record in records if record["event"] == "policy.event")
    assert observed["kind"] == "approval.resolved"


def test_observe_event_backend_failure_is_wrapped():
    backend = FakeBackend()
    backend.capabilities = type(backend.capabilities)(
        observes_outcomes=True, observes_events=True
    )
    policy = make_policy(backend)
    with policy.session("s", principal="a", resource="r") as session:
        cast(Any, session.backend).observe_error = RuntimeError("event store down")
        with pytest.raises(PolicyBackendError, match="event store down"):
            policy.observe_event("approval.resolved", approved=True)


def test_checkpoint_and_restore_replays_request():
    backend = FakeBackend()
    policy = make_policy(backend)
    scope = {"principal": "a", "resource": "r"}
    with policy.session("s", **scope):
        policy.wrap(lambda amount: amount)(amount=20)
    checkpoint = policy._checkpoint()
    assert checkpoint is not None

    restored_backend = FakeBackend()
    restored = make_policy(restored_backend)
    with restored.session("s", **scope):
        restored._restore_checkpoint(checkpoint)
    request = restored_backend.sessions[0].requests[0]
    assert request.tool == "<lambda>"
    assert request.input == {"amount": 20}
    assert request.operation_id == checkpoint["request"]["operation_id"]


def test_checkpoint_restore_replays_observed_events():
    backend = FakeBackend()
    policy = make_policy(backend)
    scope = {"principal": "a", "resource": "r"}
    with policy.session("s", **scope):
        policy.wrap(lambda: "ok")()
    checkpoint = policy._checkpoint()
    assert checkpoint is not None

    restored_backend = FakeBackend()
    restored = make_policy(restored_backend)
    with restored.session("s", **scope):
        restored._restore_checkpoint(checkpoint)
    assert restored_backend.sessions[0].events[0].kind == "response"
    assert restored_backend.sessions[0].events[0].outcome == "success"


def test_checkpoint_restore_fails_closed_on_mismatch():
    backend = FakeBackend()
    policy = make_policy(backend)
    scope = {"principal": "a", "resource": "r"}
    with policy.session("s", **scope):
        policy.wrap(lambda: "ok")()
    checkpoint = policy._checkpoint()
    assert checkpoint is not None

    for key, value in (
        ("policy_hash", "sha256:different"),
        ("backend", "other"),
        ("schema_version", 2),
    ):
        restored = make_policy(FakeBackend())
        with restored.session("s", **scope):
            bad = {**checkpoint, key: value}
            with pytest.raises(PolicyBackendError):
                restored._restore_checkpoint(bad)

    restored = make_policy(FakeBackend())
    with restored.session("other", **scope):
        with pytest.raises(PolicyBackendError, match="scope"):
            restored._restore_checkpoint(checkpoint)

    restored = make_policy(FakeBackend(), mode="log_only")
    with restored.session("s", **scope):
        with pytest.raises(PolicyBackendError, match="mode"):
            restored._restore_checkpoint(checkpoint)


def test_require_human_bypasses_approval_and_enforces_policy():
    calls: list[int] = []
    backend = FakeBackend()
    policy = make_policy(backend)

    def tool() -> int:
        calls.append(1)
        return 1

    approved = policy.require_human(tool, when=lambda: False)
    assert getattr(approved, "__human__", None) is not None
    assert getattr(approved, "__policy_wrapper__", None) is policy
    with policy.session("s", principal="a", resource="r"):
        assert approved() == 1
    assert calls == [1]
    assert backend.sessions[0].requests[0].tool == "tool"


def test_require_human_approves_before_policy(monkeypatch):
    from dspy_agent_tools.durable import human as human_module

    order: list[str] = []
    backend = FakeBackend(
        lambda request: order.append("authorize") or BackendDecision(True, "Allow")
    )
    policy = make_policy(backend)

    def tool() -> str:
        order.append("execute")
        return "ok"

    monkeypatch.setattr(human_module, "_can_prompt", lambda: True)
    monkeypatch.setattr(
        human_module,
        "_confirm",
        lambda message, request: (order.append("approve"), True)[1],
    )
    approved = policy.require_human(tool)
    with policy.session("s", principal="a", resource="r"):
        assert approved() == "ok"
    assert order == ["approve", "authorize", "execute"]


def test_async_on_denied_return_captures_checkpoint():
    policy = make_policy(FakeBackend(DENY), on_denied="return")

    async def tool() -> None:
        raise AssertionError("must not run")

    async def invoke():
        result = await policy.wrap(tool)()
        return result, policy._checkpoint()

    with policy.session("s", principal="a", resource="r"):
        result, checkpoint = asyncio.run(invoke())
    assert result["error"] == "policy_denied"
    assert checkpoint is not None
    assert checkpoint["decision"]["allowed"] is False


def test_checkpoint_restore_rejects_malformed_metadata():
    policy = make_policy()
    with policy.session("s", principal="a", resource="r"):
        with pytest.raises(PolicyBackendError, match="not a mapping"):
            policy._restore_checkpoint(cast(Any, "bad"))
        good = {
            "schema_version": 1,
            "backend": "fake",
            "policy_hash": policy.bundle.policy_hash,
            "mode": "enforce",
            "scope": {
                "session_id": "s",
                "principal": "a",
                "resource": "r",
                "tenant_id": None,
            },
        }
        with pytest.raises(PolicyBackendError, match="missing its request"):
            policy._restore_checkpoint(good)
        with pytest.raises(PolicyBackendError, match="request or decision"):
            policy._restore_checkpoint(
                {
                    **good,
                    "request": {},
                    "decision": None,
                }
            )


def test_checkpoint_restore_validates_backend_results():
    backend = FakeBackend()
    policy = make_policy(backend)
    scope = {"principal": "a", "resource": "r"}
    with policy.session("s", **scope):
        policy.wrap(lambda: "ok")()
    checkpoint = policy._checkpoint()
    assert checkpoint is not None

    broken = make_policy(FakeBackend(lambda request: cast(Any, "Allow")))
    with broken.session("s", **scope):
        with pytest.raises(PolicyBackendError, match="during replay"):
            broken._restore_checkpoint(checkpoint)

    for failure, match in (
        (RuntimeError("replay engine down"), "replay engine down"),
        (PolicyBackendError("policy replay deny"), "policy replay deny"),
    ):

        def fail(request: Any, failure: BaseException = failure) -> None:
            raise failure

        failing = make_policy(FakeBackend(cast(Any, fail)))
        with failing.session("s", **scope):
            with pytest.raises(PolicyBackendError, match=match):
                failing._restore_checkpoint(checkpoint)


def test_checkpoint_restore_detects_divergence():
    backend = FakeBackend()
    policy = make_policy(backend)
    scope = {"principal": "a", "resource": "r"}
    with policy.session("s", **scope):
        policy.wrap(lambda: "ok")()
    checkpoint = policy._checkpoint()
    assert checkpoint is not None

    deny_policy = make_policy(FakeBackend(DENY))
    with deny_policy.session("s", **scope):
        with pytest.raises(PolicyBackendError, match="diverged"):
            deny_policy._restore_checkpoint(checkpoint)

    changed = copy.deepcopy(checkpoint)
    changed["decision"]["policy_allowed"] = True
    changed["decision"]["decision"] = "Other"
    other = make_policy(FakeBackend(lambda request: BackendDecision(True, "Allow")))
    with other.session("s", **scope):
        with pytest.raises(PolicyBackendError, match="decision changed"):
            other._restore_checkpoint(changed)


def test_checkpoint_restore_legacy_decision_and_event_validation():
    backend = FakeBackend()
    policy = make_policy(backend)
    scope = {"principal": "a", "resource": "r"}
    with policy.session("s", **scope):
        policy.wrap(lambda: "ok")()
    checkpoint = policy._checkpoint()
    assert checkpoint is not None
    legacy = copy.deepcopy(checkpoint)
    legacy["decision"].pop("policy_allowed")
    legacy["decision"]["allowed"] = True
    restored = make_policy(FakeBackend())
    with restored.session("s", **scope):
        restored._restore_checkpoint(legacy)

    not_replayable = make_policy(FakeBackend())
    not_replayable._backend.capabilities = type(not_replayable._backend.capabilities)()
    with not_replayable.session("s", **scope):
        with pytest.raises(PolicyBackendError, match="durable request replay"):
            not_replayable._restore_checkpoint(checkpoint)

    no_events = make_policy(FakeBackend())
    no_events._backend.capabilities = type(no_events._backend.capabilities)(
        replayable=True
    )
    with no_events.session("s", **scope):
        with pytest.raises(PolicyBackendError, match="cannot replay"):
            no_events._restore_checkpoint(checkpoint)

    malformed = copy.deepcopy(checkpoint)
    malformed["events"] = ["bad"]
    eventful = make_policy(FakeBackend())
    with eventful.session("s", **scope):
        with pytest.raises(PolicyBackendError, match="event is not a mapping"):
            eventful._restore_checkpoint(malformed)


def test_observe_event_policy_error_is_preserved():
    backend = FakeBackend()
    backend.capabilities = type(backend.capabilities)(
        observes_outcomes=True, observes_events=True
    )
    policy = make_policy(backend)
    with policy.session("s", principal="a", resource="r") as session:
        cast(Any, session.backend).observe_error = PolicyBackendError("event denied")
        with pytest.raises(PolicyBackendError, match="event denied"):
            policy.observe_event("approval.resolved", approved=True)


def test_public_scope_and_capability_properties():
    scope = PolicyScope("s", "a", "r")
    policy = make_policy(default_scope=scope)
    assert policy.default_scope is scope
    assert policy.capabilities.observes_outcomes is True
