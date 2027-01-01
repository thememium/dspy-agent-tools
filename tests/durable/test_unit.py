"""Unit-level coverage for durable helpers and error paths."""

from __future__ import annotations

import inspect
import logging
import pickle
import sys
import threading
from datetime import UTC, datetime
from types import SimpleNamespace
from typing import Any, cast

import dspy
import pytest
from dspy.utils.dummies import DummyLM

import dspy_agent_tools.durable.agent as agent_module
import dspy_agent_tools.durable.human as human_module
import dspy_agent_tools.durable.runtime as runtime_module
import dspy_agent_tools.durable.schedule as schedule_module
from dspy_agent_tools import (
    ApprovalRequest,
    BrowserSession,
    Durable,
    Event,
    EventType,
    Human,
    MCPTools,
    Patch,
    QuestionRequest,
    Run,
    Schedule,
    Worker,
    tool,
)
from dspy_agent_tools.durable import context
from dspy_agent_tools.durable import tool as tool_module
from dspy_agent_tools.durable._dbos import load_dbos
from dspy_agent_tools.durable.events import event_from_payload, event_payload
from dspy_agent_tools.durable.exceptions import (
    AgentExecutionError,
    DuplicateAgentName,
    DurableError,
    DurableExecutionError,
    HumanInputRequired,
    HumanTimeout,
    NotInWorkflow,
)
from dspy_agent_tools.durable.function import DurableFunction, _function_name
from dspy_agent_tools.durable.worker import worker_tools

from .conftest import unique_name


def _dbos_api(name: str) -> Any:
    return getattr(Durable, name)


from ..helpers import react_call, react_submit
from .helpers import KeyedLM, wait_for_pending

DIRECT_ANSWERS = {
    "<turn_budget>": react_submit(answer="ok"),
    "<answer>": {"answer": "ok"},
}


def _module() -> dspy.Predict:
    return dspy.Predict("question -> answer")


def _react(signature: str, tools: list[Any]) -> Any:
    return dspy.ReAct(signature, tools=tools)  # ty: ignore[invalid-argument-type]


def test_dbos_loader():
    assert load_dbos().__name__ == "dbos"


def test_submodules_fall_back_for_plain_objects():
    class Bare:
        pass

    bare = Bare()
    assert agent_module._submodules(bare) == [bare]


def test_durable_object_decorator_requires_dbos_3_8(monkeypatch):
    class OldDBOS:
        pass

    class FakeDBOSModule:
        DBOS = OldDBOS

    monkeypatch.setattr(agent_module, "load_dbos", lambda: FakeDBOSModule)
    with pytest.raises(ImportError, match="3.8"):
        Durable.durable_object("OldObject")


def _fake_state_module():
    import dbos as dbos_module

    if not hasattr(dbos_module.DBOS, "durable_object"):
        pytest.skip("DBOS durable objects require DBOS 3.8+")
    from dspy_agent_tools.durable.dspy_module import _AsyncSafeState

    return _AsyncSafeState


class _FakeDurableState:
    def __init__(self) -> None:
        self.values: dict[str, Any] = {}
        self.calls: list[str] = []

    def get(self, key: str, default: Any = None) -> Any:
        self.calls.append("get")
        return self.values.get(key, default)

    def set(self, key: str, value: Any, **kwargs: Any) -> None:
        self.calls.append("set")
        self.values[key] = value

    def get_many(self, keys: Any) -> dict[str, Any]:
        self.calls.append("get_many")
        return {key: self.values[key] for key in keys if key in self.values}

    def set_many(self, values: Any, **kwargs: Any) -> None:
        self.calls.append("set_many")
        self.values.update(values)

    def clear(self, key: str) -> None:
        self.calls.append("clear")
        self.values.pop(key, None)

    def clear_all(self) -> None:
        self.calls.append("clear_all")
        self.values.clear()

    def keys(self) -> list[str]:
        self.calls.append("keys")
        return sorted(self.values)

    async def get_async(self, key: str, default: Any = None) -> Any:
        self.calls.append("get_async")
        return self.values.get(key, default)

    async def set_async(self, key: str, value: Any, **kwargs: Any) -> None:
        self.calls.append("set_async")
        self.values[key] = value

    async def get_many_async(self, keys: Any) -> dict[str, Any]:
        self.calls.append("get_many_async")
        return {key: self.values[key] for key in keys if key in self.values}

    async def set_many_async(self, values: Any, **kwargs: Any) -> None:
        self.calls.append("set_many_async")
        self.values.update(values)

    async def clear_async(self, key: str) -> None:
        self.calls.append("clear_async")
        self.values.pop(key, None)

    async def clear_all_async(self) -> None:
        self.calls.append("clear_all_async")
        self.values.clear()

    async def keys_async(self) -> list[str]:
        self.calls.append("keys_async")
        return sorted(self.values)

    def extra(self) -> str:
        return "extra"


def test_async_safe_state_sync_paths():
    AsyncSafeState = _fake_state_module()
    inner = _FakeDurableState()
    state = AsyncSafeState(inner)
    state.set("a", 1)
    assert state.get("a") == 1
    state.set_many({"b": 2})
    assert state.get_many(["a", "b"]) == {"a": 1, "b": 2}
    assert state.keys() == ["a", "b"]
    state.clear("a")
    assert state.keys() == ["b"]
    state.clear_all()
    assert state.keys() == []
    assert state.extra() == "extra"
    assert inner.calls == [
        "set",
        "get",
        "set_many",
        "get_many",
        "keys",
        "clear",
        "keys",
        "clear_all",
        "keys",
    ]


async def test_async_safe_state_async_paths():
    AsyncSafeState = _fake_state_module()
    inner = _FakeDurableState()
    state = AsyncSafeState(inner)
    state.set("a", 1)
    assert state.get("a") == 1
    state.set_many({"b": 2})
    assert state.get_many(["a", "b"]) == {"a": 1, "b": 2}
    assert state.keys() == ["a", "b"]
    state.clear("a")
    assert state.keys() == ["b"]
    state.clear_all()
    assert state.keys() == []
    assert inner.calls == [
        "set_async",
        "get_async",
        "set_many_async",
        "get_many_async",
        "keys_async",
        "clear_async",
        "keys_async",
        "clear_all_async",
        "keys_async",
    ]


async def test_async_safe_state_proxy_async_methods():
    AsyncSafeState = _fake_state_module()
    inner = _FakeDurableState()
    state = AsyncSafeState(inner)
    await state.set_async("a", 1)
    assert await state.get_async("a") == 1
    await state.set_many_async({"b": 2})
    assert await state.get_many_async(["a", "b"]) == {"a": 1, "b": 2}
    assert await state.keys_async() == ["a", "b"]
    await state.clear_async("a")
    assert await state.keys_async() == ["b"]
    await state.clear_all_async()
    assert await state.keys_async() == []
    assert inner.calls == [
        "set_async",
        "get_async",
        "set_many_async",
        "get_many_async",
        "keys_async",
        "clear_async",
        "keys_async",
        "clear_all_async",
        "keys_async",
    ]


def test_dbos_version(monkeypatch):
    import dspy_agent_tools.durable._dbos as dbos_module

    installed = dbos_module.dbos_version()
    assert installed is not None
    assert Durable.dbos_version() == installed

    def missing_metadata(name: str) -> str:
        raise dbos_module.PackageNotFoundError(name)

    monkeypatch.setattr(dbos_module, "version", missing_metadata)
    assert dbos_module.dbos_version() is None
    assert Durable.dbos_version() is None


def test_has_dbos_extra_requires_durable_objects_and_dspy(monkeypatch):
    import dspy_agent_tools.durable._dbos as dbos_module

    monkeypatch.setattr(dbos_module, "find_spec", lambda name: object())
    monkeypatch.setattr(dbos_module, "version", lambda name: "3.8.0")
    assert dbos_module.has_dbos_extra()

    monkeypatch.setattr(dbos_module, "version", lambda name: "3.6.0")
    assert not dbos_module.has_dbos_extra()

    monkeypatch.setattr(dbos_module, "version", lambda name: "not-a-version")
    assert not dbos_module.has_dbos_extra()

    def missing(name: str) -> None:
        return None

    monkeypatch.setattr(dbos_module, "find_spec", missing)
    assert not dbos_module.has_dbos_extra()

    monkeypatch.setattr(dbos_module, "find_spec", lambda name: object())

    def missing_metadata(name: str) -> str:
        raise dbos_module.PackageNotFoundError(name)

    monkeypatch.setattr(dbos_module, "version", missing_metadata)
    assert not dbos_module.has_dbos_extra()


def test_has_dbos_with_dspy_requires_both_packages(monkeypatch):
    import dspy_agent_tools.durable._dbos as dbos_module

    installed = {"dbos", "dspy"}
    monkeypatch.setattr(
        dbos_module,
        "find_spec",
        lambda name: object() if name in installed else None,
    )
    assert dbos_module.has_dbos_with_dspy()

    installed.remove("dspy")
    assert not dbos_module.has_dbos_with_dspy()

    installed.clear()
    assert not dbos_module.has_dbos_with_dspy()


class _FakeRun:
    def __init__(self) -> None:
        self.calls: list[tuple[Any, ...]] = []

    def approve(self, request_id: str) -> None:
        self.calls.append(("approve", request_id))

    def reject(self, request_id: str, reason: str | None = None) -> None:
        self.calls.append(("reject", request_id, reason))

    def respond(self, request_id: str, answer: Any) -> None:
        self.calls.append(("respond", request_id, answer))


def test_human_request_actions(monkeypatch):
    fake = _FakeRun()
    monkeypatch.setattr(Run, "get", classmethod(lambda _cls, _id: fake))
    approval = ApprovalRequest(
        {
            "id": "a",
            "run_id": "run",
            "kind": "approval",
            "event": "approval.requested",
            "message": "ok?",
        },
        "run",
        0.0,
    )
    approval.approve()
    approval.reject("no")
    question = QuestionRequest(
        {
            "id": "q",
            "run_id": "run",
            "kind": "question",
            "event": "question.requested",
            "message": "which?",
        },
        "run",
        0.0,
    )
    question.respond("yes")
    assert fake.calls == [
        ("approve", "a"),
        ("reject", "a", "no"),
        ("respond", "q", "yes"),
    ]


def test_event_helpers():
    event = Event(EventType.RUN_STARTED, "run-1", {"value": 1}, 1.5)
    assert event.to_dict() == {
        "type": "run.started",
        "run_id": "run-1",
        "at": 1.5,
        "data": {"value": 1},
    }
    assert event == Event(EventType.RUN_STARTED, "run-1", {"value": 1}, 1.5)
    assert event != Event(EventType.RUN_STARTED, "run-1", {}, 1.5)
    assert event.__eq__(object()) is NotImplemented
    assert "run-1" in repr(event)
    assert event_payload(event)["type"] == "run.started"

    plain = event_from_payload(event.to_dict())
    assert isinstance(plain, Event)
    assert not isinstance(plain, (ApprovalRequest, QuestionRequest))

    approval = ApprovalRequest(
        {
            "id": "r1",
            "run_id": "run-1",
            "kind": "approval",
            "event": "approval.requested",
            "message": "ok?",
            "tool": "bash",
            "arguments": {"command": "ls"},
        },
        "run-1",
        1.0,
    )
    assert approval.id == "r1"
    assert approval.tool == "bash"
    assert approval.arguments == {"command": "ls"}
    assert approval.choices is None
    assert approval.defer() is approval
    assert isinstance(event_from_payload(approval.to_dict()), ApprovalRequest)

    question = QuestionRequest(
        {
            "id": "q1",
            "run_id": "run-1",
            "kind": "question",
            "event": "question.requested",
            "message": "Which?",
            "choices": ["a", "b"],
        },
        "run-1",
        1.0,
    )
    assert question.question == "Which?"
    assert question.choices == ["a", "b"]
    assert isinstance(event_from_payload(question.to_dict()), QuestionRequest)


def test_exceptions_are_portable():
    errors = [
        DurableExecutionError("run-1", "boom"),
        AgentExecutionError("agent", "ValueError", "bad"),
        NotInWorkflow("nope"),
        HumanInputRequired({"kind": "approval", "message": "ok?"}),
        HumanTimeout({"kind": "question", "id": "q"}, 1.0),
        DuplicateAgentName("dupe"),
    ]
    for error in errors:
        restored = pickle.loads(pickle.dumps(error))
        assert str(restored) == str(error)
    restored = pickle.loads(pickle.dumps(errors[1]))
    assert restored.agent == "agent"
    assert restored.error_type == "ValueError"
    assert restored.message == "bad"


def test_context_outside_workflow():
    assert context.in_workflow() is False
    assert context.in_workflow_body() is False
    assert context.current_run_id() is None
    assert context.emit(EventType.RUN_STARTED) is None
    with pytest.raises(NotInWorkflow), context.workflow_state("agent"):
        pass
    with pytest.raises(NotInWorkflow):
        context.state()
    with pytest.raises(NotInWorkflow):
        Durable.operation_id()


def test_runtime_helpers(monkeypatch):
    monkeypatch.setattr(runtime_module, "_live_instance", lambda: None)
    monkeypatch.setattr(
        runtime_module, "_otel_tracer_provider_configured", lambda: False
    )
    rt = runtime_module._Runtime()
    assert rt.name == runtime_module.DEFAULT_APP_NAME
    assert rt.resolve_database_url().endswith(".sqlite")
    rt.configure(manage_runtime=False)
    with pytest.raises(DurableError, match="existing DBOS"):
        rt.ensure_launched()
    assert rt.launched is False

    conflict = runtime_module._Runtime()
    conflict.register_queue("q", concurrency=1)
    with pytest.raises(DurableError, match="different options"):
        conflict.register_queue("q", concurrency=2)

    live = runtime_module.runtime()
    Durable.launch()
    Durable.launch()
    with pytest.raises(DurableError, match="cannot change"):
        live.configure(name=unique_name("other"))
    live.configure(verbose=True)
    assert live.config.verbose is True
    live.configure(verbose=False)

    created: dict[str, Any] = {}

    class FakeDBOS:
        def __init__(self, *, config: dict[str, Any]) -> None:
            created["config"] = config

        @staticmethod
        def launch() -> None:
            created["launched"] = True

        @classmethod
        def register_queue(cls, name: str, **options: Any) -> None:
            created.setdefault("queues", {})[name] = options

    import dbos

    monkeypatch.setattr(dbos, "DBOS", FakeDBOS)
    fake = runtime_module._Runtime(
        config=runtime_module.RuntimeConfig(
            name="fake-app",
            database_url="sqlite:///fake.sqlite",
            application_version="v1",
            executor_id="exec",
        ),
        queues={"research": {"concurrency": 3}},
    )
    fake.launch()
    assert created["launched"] is True
    assert created["config"]["application_version"] == "v1"
    assert created["config"]["executor_id"] == "exec"
    assert created["config"]["log_level"] == "WARNING"
    assert created["config"]["console_log_level"] == "WARNING"
    assert created["queues"] == {"research": {"concurrency": 3}}
    assert fake.launched is True

    verbose_created: dict[str, Any] = {}

    class FakeVerbose:
        def __init__(self, *, config: dict[str, Any]) -> None:
            verbose_created["config"] = config

        @staticmethod
        def launch() -> None:
            return None

    monkeypatch.setattr(dbos, "DBOS", FakeVerbose)
    quiet = runtime_module._Runtime(
        config=runtime_module.RuntimeConfig(name="fake-loud", verbose=True)
    )
    quiet.launch()
    assert "log_level" not in verbose_created["config"]


def test_runtime_otel_config(monkeypatch):
    monkeypatch.setattr(runtime_module, "_live_instance", lambda: None)
    configured = runtime_module._Runtime()
    configured.configure(
        enable_otlp=True,
        otlp_traces_endpoints=["http://localhost:4318/v1/traces"],
    )
    assert configured.config.enable_otlp is True
    assert configured.config.otlp_traces_endpoints == (
        "http://localhost:4318/v1/traces",
    )
    configured.configure(name="renamed")
    assert configured.config.enable_otlp is True
    assert configured.config.otlp_traces_endpoints == (
        "http://localhost:4318/v1/traces",
    )

    created: dict[str, Any] = {}
    tracer_configs: list[dict[str, Any]] = []

    class FakeTracer:
        @staticmethod
        def config(config: dict[str, Any]) -> None:
            tracer_configs.append(config)

    class FakeDBOS:
        tracer = FakeTracer()

        def __init__(self, *, config: dict[str, Any]) -> None:
            created["config"] = config

        @staticmethod
        def launch() -> None:
            return None

    import dbos

    monkeypatch.setattr(dbos, "DBOS", FakeDBOS)
    rt = runtime_module._Runtime(
        config=runtime_module.RuntimeConfig(
            name="explicit-otel",
            enable_otlp=True,
            otlp_traces_endpoints=("http://localhost:4318/v1/traces",),
        )
    )
    rt.launch()
    assert "enable_otlp" not in created["config"]
    assert tracer_configs == [
        {
            "name": "explicit-otel",
            "telemetry": {
                "disable_otlp": False,
                "OTLPExporter": {"tracesEndpoint": ["http://localhost:4318/v1/traces"]},
            },
        }
    ]

    tracer_configs.clear()
    monkeypatch.setattr(
        runtime_module, "_otel_tracer_provider_configured", lambda: True
    )
    auto = runtime_module._Runtime(
        config=runtime_module.RuntimeConfig(name="auto-otel")
    )
    auto.launch()
    assert tracer_configs == [
        {
            "name": "auto-otel",
            "telemetry": {
                "disable_otlp": False,
                "OTLPExporter": {"tracesEndpoint": []},
            },
        }
    ]

    tracer_configs.clear()
    disabled = runtime_module._Runtime(
        config=runtime_module.RuntimeConfig(name="disabled-otel", enable_otlp=False)
    )
    disabled.launch()
    assert tracer_configs == []

    tracer_configs.clear()
    monkeypatch.setattr(
        runtime_module, "_otel_tracer_provider_configured", lambda: False
    )
    endpoints_only = runtime_module._Runtime(
        config=runtime_module.RuntimeConfig(
            name="endpoints-otel",
            otlp_traces_endpoints=("http://localhost:4318/v1/traces",),
        )
    )
    endpoints_only.launch()
    assert tracer_configs == [
        {
            "name": "endpoints-otel",
            "telemetry": {
                "disable_otlp": False,
                "OTLPExporter": {"tracesEndpoint": ["http://localhost:4318/v1/traces"]},
            },
        }
    ]


def test_otel_tracer_provider_detection(monkeypatch):
    import opentelemetry.trace as otel_trace

    monkeypatch.setattr(runtime_module, "find_spec", lambda name: None)
    assert runtime_module._otel_tracer_provider_configured() is False

    monkeypatch.setattr(runtime_module, "find_spec", lambda name: object())
    monkeypatch.setattr(
        otel_trace, "get_tracer_provider", lambda: otel_trace.ProxyTracerProvider()
    )
    assert runtime_module._otel_tracer_provider_configured() is False

    monkeypatch.setattr(otel_trace, "get_tracer_provider", lambda: object())
    assert runtime_module._otel_tracer_provider_configured() is True


def test_durable_configure_forwards_otel(monkeypatch):
    calls: list[dict[str, Any]] = []
    monkeypatch.setattr(
        runtime_module.runtime(), "configure", lambda **kwargs: calls.append(kwargs)
    )
    Durable.configure(
        name="my-agents",
        enable_otlp=True,
        otlp_traces_endpoints=["http://localhost:4318/v1/traces"],
    )
    assert calls == [
        {
            "name": "my-agents",
            "database_url": None,
            "manage_runtime": None,
            "application_version": None,
            "executor_id": None,
            "log_level": None,
            "enable_otlp": True,
            "otlp_traces_endpoints": ["http://localhost:4318/v1/traces"],
            "verbose": None,
            "authorizer": None,
        }
    ]


def test_runtime_adopts_existing_dbos():
    Durable.launch()
    live = runtime_module._live_instance()
    assert live is not None
    live_config = live._config

    rt = runtime_module._Runtime(
        config=runtime_module.RuntimeConfig(name="different-app")
    )
    rt.ensure_launched()
    assert rt.launched is True
    assert rt.adopted is True
    assert rt.name == live_config["name"]
    assert rt.resolve_database_url() == live_config["system_database_url"]

    queue = unique_name("adopted-queue")
    rt.register_queue(queue, concurrency=1)
    persisted = load_dbos().DBOS.list_queues(application_name=rt.name)
    assert queue in {item.name for item in persisted}

    rt.shutdown()
    assert runtime_module._live_instance() is live

    mismatch = runtime_module._Runtime(
        config=runtime_module.RuntimeConfig(
            name="different-app",
            database_url="sqlite:///elsewhere.sqlite",
        )
    )
    with pytest.raises(DurableError, match="already configured"):
        mismatch.ensure_launched()


def test_runtime_database_conflict_and_explicit_url(monkeypatch):
    Durable.launch()
    with pytest.raises(DurableError, match="conflicts"):
        Durable.configure(database_url="sqlite:///wrong.sqlite")

    monkeypatch.setattr(runtime_module, "_live_instance", lambda: None)
    rt = runtime_module._Runtime(
        config=runtime_module.RuntimeConfig(database_url="sqlite:///explicit.sqlite")
    )
    assert rt.resolve_database_url() == "sqlite:///explicit.sqlite"


def test_runtime_manage_runtime_false_requires_launched(monkeypatch):
    fake_live = SimpleNamespace(
        _config={"name": "host", "system_database_url": "sqlite:///host.sqlite"},
        _launched=False,
    )
    monkeypatch.setattr(runtime_module, "_live_instance", lambda: fake_live)
    rt = runtime_module._Runtime(
        config=runtime_module.RuntimeConfig(manage_runtime=False)
    )
    with pytest.raises(DurableError, match="launched before durable"):
        rt.ensure_launched()
    with pytest.raises(DurableError, match="existing launched"):
        rt.launch()

    monkeypatch.setattr(runtime_module, "_live_instance", lambda: None)
    with pytest.raises(DurableError, match="existing DBOS instance"):
        rt.ensure_launched()
    with pytest.raises(DurableError, match="existing launched"):
        rt.launch()

    fake_live._launched = True
    monkeypatch.setattr(runtime_module, "_live_instance", lambda: fake_live)
    rt.launch()
    assert rt.adopted is True

    needed = runtime_module._Runtime(
        config=runtime_module.RuntimeConfig(manage_runtime=False)
    )
    needed.ensure_launched()
    assert needed.adopted is True


def test_runtime_adopt_rejects_database_url_mismatch(monkeypatch):
    fake_live = SimpleNamespace(
        _config={"name": "host", "system_database_url": "sqlite:///host.sqlite"},
        _launched=True,
    )
    monkeypatch.setattr(runtime_module, "_live_instance", lambda: fake_live)
    rt = runtime_module._Runtime(
        config=runtime_module.RuntimeConfig(
            manage_runtime=False,
            database_url="sqlite:///other.sqlite",
        )
    )
    with pytest.raises(DurableError, match="already configured"):
        rt.ensure_launched()


def test_runtime_adopts_unlaunched_instance(monkeypatch):
    events: list[Any] = []

    class FakeDBOS:
        @staticmethod
        def launch() -> None:
            events.append("launched")

        @staticmethod
        def register_queue(name: str, **options: Any) -> None:
            events.append((name, options))

    fake_module = SimpleNamespace(DBOS=FakeDBOS)
    fake_live = SimpleNamespace(
        _config={"name": "host", "system_database_url": "sqlite:///host.sqlite"},
        _launched=False,
        _serializer=None,
    )
    monkeypatch.setattr(runtime_module, "load_dbos", lambda: fake_module)
    monkeypatch.setattr(runtime_module, "_live_instance", lambda: fake_live)

    rt = runtime_module._Runtime(queues={"queued": {"concurrency": 1}})
    rt.ensure_launched()
    assert rt.adopted is True
    assert events == ["launched", ("queued", {"concurrency": 1})]


def test_runtime_adopt_discards_stale_client():
    Durable.launch()
    live = runtime_module._live_instance()
    assert live is not None
    destroyed: list[bool] = []

    class FakeClient:
        @staticmethod
        def destroy() -> None:
            destroyed.append(True)

    rt = runtime_module._Runtime(
        config=runtime_module.RuntimeConfig(manage_runtime=False),
        client_instance=cast(Any, FakeClient()),
    )
    rt.ensure_launched()
    assert destroyed == [True]
    assert rt.client_instance is None

    rt.shutdown()
    assert runtime_module._live_instance() is live


def test_runtime_queue_sync_paths():
    Durable.launch()
    calls: list[tuple[str, dict[str, Any]]] = []

    class FakeDBOS:
        @staticmethod
        def register_queue(name: str, **options: Any) -> None:
            calls.append((name, options))

    rt = runtime_module._Runtime(queues={"q": {"concurrency": 1}})
    rt.registered_queues.add("q")
    rt._register_pending_queues(cast(Any, FakeDBOS))
    assert calls == []

    rt.queues = {}
    rt._sync_queues()
    assert calls == []

    queue = unique_name("sync-queue")
    rt.queues = {queue: {"concurrency": 1}}
    rt._sync_queues()
    assert queue in rt.registered_queues
    persisted = load_dbos().DBOS.list_queues(
        application_name=runtime_module.runtime().name
    )
    assert queue in {item.name for item in persisted}


def test_runtime_client_uses_live_schema(monkeypatch):
    Durable.launch()
    live = runtime_module._live_instance()
    assert live is not None
    fake_live = SimpleNamespace(
        _config={
            "name": live._config["name"],
            "system_database_url": live._config["system_database_url"],
            "dbos_system_schema": "dbos",
        },
        _serializer=live._serializer,
        _launched=True,
    )
    monkeypatch.setattr(runtime_module, "_live_instance", lambda: fake_live)
    rt = runtime_module._Runtime()
    client = rt.client()
    try:
        assert client.get_schedule("missing-schedule") is None
    finally:
        client.destroy()


def test_function_explicit_verbose():
    def plain() -> str:
        return "ok"

    durable = DurableFunction(plain, name=unique_name("verbose-fn"), verbose=True)
    assert durable.name.startswith("verbose-fn")
    runtime_module.runtime().set_verbose(False)


def test_emit_is_ignored_inside_foreign_workflow():
    Durable.launch()
    dbos = load_dbos().DBOS

    @dbos.workflow(name=unique_name("foreign-emit"))
    def host() -> bool:
        return context.emit(EventType.RUN_STARTED) is None

    assert dbos.start_workflow(host).get_result() is True


def test_scheduled_workflow_name_fallback():
    from dspy_agent_tools.durable.worker import _scheduled_workflow_name

    plain = SimpleNamespace(name="plain", version=None)
    assert _scheduled_workflow_name(plain) == "dspy-agent:fn:plain:scheduled"

    versioned = SimpleNamespace(name="plain", version="v2")
    assert _scheduled_workflow_name(versioned) == "dspy-agent:fn:plain@v2:scheduled"

    agent = Durable(_module(), name=unique_name("fallback"))
    del agent._scheduled_workflow_name
    assert _scheduled_workflow_name(agent) == f"dspy-agent:{agent.name}:scheduled"


def test_auto_names_and_duplicate_guards():
    first = Durable(_module())
    second = Durable(_module())
    assert first.name != second.name
    assert second.name.endswith("#2")

    with pytest.raises(DurableError, match="already wrapped"):
        Durable(first.module)
    with pytest.raises(DuplicateAgentName):
        Durable(_module(), name=first.name)
    with pytest.raises(TypeError):
        Durable(42)  # ty: ignore[no-matching-overload]
    with pytest.raises(TypeError):
        Durable()


def test_agent_outside_workflow_and_repr():
    dspy.configure(lm=KeyedLM(DIRECT_ANSWERS))
    agent = Durable(_module(), name=unique_name("outside"))
    assert "outside" in repr(agent)
    assert agent._execute(question="?").answer == "ok"

    with pytest.raises(TypeError):
        agent.__class__(42)  # ty: ignore[invalid-argument-type]
    alias = unique_name("alias")
    assert Durable.agent(_module(), name=alias).name == alias
    with_lm = Durable(
        _module(), name=unique_name("explicit-lm"), lm=KeyedLM(DIRECT_ANSWERS)
    )
    assert with_lm(question="?").answer == "ok"


def test_agent_queue_approvals_and_rlm_patch():
    queue = unique_name("queue")

    def guarded() -> str:
        """Guarded tool."""
        return "ok"

    module = _react("question -> answer", tools=[guarded])
    agent = Durable(
        module, name=unique_name("queued"), queue=queue, approvals=[guarded]
    )
    assert queue in runtime_module.runtime().queues
    tool = module.tools["guarded"]
    assert getattr(tool.func, "__human__", None) is not None

    # Re-patching an instrumented module is a no-op.
    agent._patch_predictors()
    agent._patch_tools()

    helper_calls: list[int] = []

    class FakeRLM(dspy.Module):
        def __init__(self) -> None:
            super().__init__()
            self.generate_action = dspy.Predict("question -> answer")

        def forward(self, **kwargs: Any) -> Any:
            return self.generate_action(**kwargs)

        def _prepare_execution_tools(self, budget: Any = None) -> dict[str, Any]:
            helper_calls.append(1)
            return {
                "llm_query": lambda prompt: f"echo:{prompt}",
                "llm_query_batched": lambda prompts: prompts,
            }

    fake = FakeRLM()
    Durable(fake, name=unique_name("rlm"))
    tools = fake._prepare_execution_tools()
    assert tools["llm_query"]("hi") == "echo:hi"
    assert helper_calls == [1]
    assert tool_module.is_durable_tool(tools["llm_query"])
    assert getattr(fake, "__durable_rlm__", False) is True


def test_llm_failure_is_recorded():
    dspy.configure(lm=DummyLM([{"wrong": "x"}]))
    agent = Durable(_module(), name=unique_name("llm-failure"))
    run = agent.start(question="?")
    with pytest.raises(AgentExecutionError):
        run.result()
    assert EventType.LLM_FAILED in [event.type for event in run.events()]


def test_agent_failure_is_recorded():
    class Boom(dspy.Module):
        def __init__(self) -> None:
            super().__init__()
            self.predictor = dspy.Predict("question -> answer")

        def forward(self, **kwargs: Any) -> Any:
            raise ValueError("boom")

    agent = Durable(Boom(), name=unique_name("failing"))
    run = agent.start(question="?")
    with pytest.raises(AgentExecutionError, match="ValueError"):
        run.result()
    types = [event.type for event in run.events()]
    assert EventType.RUN_FAILED in types


def test_agent_enqueue_schedule_and_enqueue_requires_queue():
    dspy.configure(lm=KeyedLM(DIRECT_ANSWERS))
    queue = unique_name("agent-queue")
    agent = Durable(_module(), name=unique_name("enqueued"), queue=queue)
    assert agent.enqueue(question="?").result().answer == "ok"

    no_queue = Durable(_module(), name=unique_name("no-queue"))
    with pytest.raises(DurableError):
        no_queue.enqueue(question="?")

    schedule = agent.schedule(
        cron="0 0 0 1 1 *",
        name=unique_name("agent-schedule"),
        question="?",
    )
    assert schedule.trigger().result().answer == "ok"
    schedule.delete()
    assert (
        Durable.schedule(
            agent,
            cron="0 0 0 1 1 *",
            name=unique_name("agent-schedule-2"),
            question="?",
        )
        .trigger()
        .result()
        .answer
        == "ok"
    )


def test_durable_helpers():
    @Durable.tool(retries=1)
    def decorated(value: int) -> int:
        """Decorated tool."""
        return value

    assert decorated(value=2) == 2
    queued = unique_name("explicit-queue")
    Durable.queue(queued, concurrency=1)
    assert queued in runtime_module.runtime().queues
    direct = Durable.worker(lambda value=1: value, name=unique_name("direct-worker"))
    assert direct(value=2) == 2
    assert isinstance(Durable(lambda value=1: value), DurableFunction)
    assert Durable.tools([decorated])[0](value=3) == 3
    Durable.sleep(0)
    sleeper = DurableFunction(lambda: Durable.sleep(0.001), name=unique_name("sleep"))
    sleeper()
    assert Durable.get_schedule("missing").name == "missing"
    assert Durable.get_run("missing").id == "missing"
    assert Durable.get_schedule("missing").name == "missing"
    with pytest.raises(TypeError):
        Durable(1.5)  # ty: ignore[no-matching-overload]


def test_function_helpers():
    def plain(value: int) -> int:
        return value

    assert _function_name(plain, None).endswith("plain")
    with pytest.raises(TypeError):
        DurableFunction(42)  # ty: ignore[invalid-argument-type]
    first = DurableFunction(plain, name=unique_name("fn"))
    with pytest.raises(DurableError, match="already exists"):
        DurableFunction(plain, name=first.name)
    assert first._execute(value=3) == 3
    assert "fn" in repr(first)

    async def double(value: int) -> int:
        return value * 2

    async_fn = DurableFunction(double, name=unique_name("async-fn"))
    assert async_fn._execute(value=2) == 4

    def fail() -> None:
        raise ValueError("boom")

    failing = DurableFunction(fail, name=unique_name("fail-fn"))
    with pytest.raises(AgentExecutionError, match="ValueError"):
        failing()

    no_queue = DurableFunction(plain, name=unique_name("no-queue-fn"))
    with pytest.raises(DurableError):
        no_queue.enqueue(value=1)

    queued = DurableFunction(
        plain, name=unique_name("queued-fn"), queue=unique_name("fn-queue")
    )
    assert queued.enqueue(value=4).result() == 4


async def test_function_helpers_acall():
    async def double(value: int) -> int:
        return value * 2

    async_fn = DurableFunction(double, name=unique_name("async-fn-acall"))
    assert await async_fn.acall(value=3) == 6


def test_workflow_tools_detect_durable_object_methods_and_markers():
    import dbos as dbos_module

    if not hasattr(dbos_module.DBOS, "durable_object"):
        pytest.skip("DBOS durable objects require DBOS 3.8+")
    from dbos import DurableObject

    DBOS = dbos_module.DBOS

    @DBOS.durable_object(unique_name("unit-counter"))
    class Counter(DurableObject):
        @DBOS.workflow()
        def bump(self) -> int:
            return 1

        @DBOS.step()
        def double(self, value: int) -> int:
            return value * 2

        def plain(self) -> int:
            return 3

    class Plain:
        @DBOS.workflow()
        def workflow(self) -> int:
            return 1

    counter = Counter.ref("c1")
    method = counter.bump
    method_tool = dspy.Tool(method)
    assert tool_module.is_workflow_tool(method)
    assert tool_module.is_workflow_tool(method_tool)
    assert not tool_module.is_workflow_tool(counter.double)
    assert not tool_module.is_workflow_tool(counter.plain)
    assert not tool_module.is_workflow_tool(Plain().workflow)
    assert not tool_module.is_workflow_tool(lambda: None)
    assert tool_module.wrap_tool(method) is method
    assert tool_module.wrap_tool(method_tool) is method_tool

    @Durable.workflow_tool
    def wrapped() -> int:
        return counter.bump()

    @Durable.workflow_tool()
    def wrapped_parens() -> int:
        return counter.bump()

    assert tool_module.is_workflow_tool(wrapped)
    assert tool_module.is_workflow_tool(wrapped_parens)

    plain_method = counter.plain
    assert Durable.workflow_tool(plain_method) is plain_method
    assert tool_module.is_workflow_tool(plain_method)


def test_module_call_target_falls_back_without_methods():
    class Bare:
        pass

    assert agent_module._module_call_target(Bare()) is None

    class Callable:
        def __call__(self) -> int:
            return 1

    function = Callable()

    class ForwardModule:
        forward = DurableFunction(function, name=unique_name("callable-forward"))

    assert agent_module._module_call_target(ForwardModule()) is function

    class PropertyForward:
        forward = property(lambda self: None)

    assert agent_module._module_call_target(PropertyForward()) is None


def test_unwrap_workflow_method_handles_malformed_wrappers(monkeypatch):
    def looped() -> int:
        return 1

    looped.__wrapped__ = looped  # ty: ignore[missing-attribute]

    def nulled() -> int:
        return 1

    nulled.__wrapped__ = None  # ty: ignore[missing-attribute]
    monkeypatch.setattr(tool_module, "_is_durable_object_workflow", lambda _value: True)
    assert tool_module.unwrap_workflow_method(SimpleNamespace(func=looped)) is looped
    assert tool_module.unwrap_workflow_method(SimpleNamespace(func=nulled)) is nulled


async def test_call_tool_runs_workflow_tools_in_workflow_body(monkeypatch):
    calls: list[int] = []

    @Durable.workflow_tool
    def sync_tool(value: int) -> int:
        calls.append(value)
        return value + 1

    @Durable.workflow_tool
    async def async_tool(value: int) -> int:
        calls.append(value)
        return value + 2

    monkeypatch.setattr(tool_module, "in_workflow_body", lambda: True)

    def no_step(*_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError("workflow tools must not run inside a step")

    monkeypatch.setattr(tool_module, "_run_sync_step", no_step)
    assert tool_module.call_tool(sync_tool, (1,), {}) == 2
    assert await tool_module.call_tool_async(sync_tool, (2,), {}) == 3
    assert await tool_module.call_tool_async(async_tool, (3,), {}) == 5
    assert calls == [1, 2, 3]


def test_tool_helpers(monkeypatch):
    class Anonymous:
        pass

    assert tool_module.tool_name(Anonymous()).startswith("Anonymous")
    assert tool_module.summarize(None) is None
    assert tool_module.summarize(1) == 1
    assert tool_module.summarize("x" * 600).endswith("...")
    assert tool_module.summarize([1, "x"]) == [1, "x"]
    assert tool_module.summarize({"a": 1}) == {"a": 1}
    assert (
        tool_module.summarize(datetime(2026, 12, 23, 23, 51, tzinfo=UTC))
        == "2026-12-23T23:51:00+00:00"
    )
    assert tool_module.summarize(object()).startswith("<object>")

    def add(a: int, b: int) -> int:
        """Add."""
        return a + b

    tool = dspy.Tool(add)
    wrapped = tool_module.wrap_tool(tool)
    assert wrapped.name == "add"
    assert wrapped(a=1, b=2) == 3
    assert tool_module.wrap_tool(wrapped) is wrapped

    human = Human(add)
    assert tool_module.wrap_tool(human) is human

    governed = tool_module.wrap_tool(tool, approval=True)
    assert getattr(governed.func, "__human__", None) is not None
    monkeypatch.setattr(human_module, "_can_prompt", lambda: True)
    monkeypatch.setattr("builtins.input", lambda _prompt: "y")
    assert governed(a=1, b=2) == 3

    with pytest.raises(TypeError):
        tool_module.wrap_tool(42)


async def test_tool_helpers_run_coroutine_in_event_loop():
    async def value() -> int:
        return 1

    assert tool_module.run_coroutine(value()) == 1

    async def broken() -> int:
        raise ValueError("boom")

    with pytest.raises(ValueError):
        tool_module.run_coroutine(broken())


def test_async_tool_and_failing_tool_in_react():
    calls: list[str] = []

    async def fetch(value: str) -> str:
        """Fetch a value."""
        calls.append(value)
        return "fetched"

    def broken() -> str:
        """Always fail."""
        raise RuntimeError("boom")

    answers = {
        "Turn 3 of": react_submit(answer="ok"),
        "Turn 2 of": react_call("broken", thought="broken"),
        "Turn 1 of": react_call("fetch", {"value": "x"}, thought="fetch"),
    }
    dspy.configure(lm=KeyedLM(answers))
    agent = Durable(
        _react("question -> answer", tools=[fetch, broken]),
        name=unique_name("async-tool"),
    )
    run = agent.start(question="?")
    assert run.result().answer == "ok"
    assert calls == ["x"]
    types = [event.type for event in run.events()]
    assert EventType.TOOL_FAILED in types


def test_human_prompt_helpers(monkeypatch):
    assert human_module._can_prompt() in {True, False}
    with human_module._interactive(True):
        assert human_module._can_prompt() is True
    with human_module._interactive(False):
        assert human_module._can_prompt() is False

    request = {
        "id": "q",
        "run_id": "r",
        "kind": "question",
        "event": "question.requested",
        "message": "Pick",
        "choices": ["a", "b"],
        "created_at": 0.0,
    }
    assert isinstance(human_module._request_object(request), QuestionRequest)
    with pytest.raises(NotInWorkflow):
        human_module._wait_for_human("question", EventType.QUESTION_REQUESTED, "q")

    answers = iter(["9", "2"])
    monkeypatch.setattr(human_module, "_can_prompt", lambda: True)
    monkeypatch.setattr("builtins.input", lambda _prompt: next(answers))
    assert human_module._prompt("Pick", request) == "b"

    monkeypatch.setattr("builtins.input", lambda _prompt: "free")
    assert human_module._prompt("Open", {"choices": None}) == "free"

    class BrokenClient:
        def get_event(self, *_args: Any, **_kwargs: Any) -> Any:
            raise ValueError("missing")

    monkeypatch.setattr(
        human_module, "runtime", lambda: SimpleNamespace(client=lambda: BrokenClient())
    )
    assert human_module._pending("missing") == []

    monkeypatch.setattr(human_module, "_can_prompt", lambda: False)
    with pytest.raises(HumanInputRequired):
        human_module._confirm("ok?", request)
    with pytest.raises(HumanInputRequired):
        human_module._prompt("Open", {"choices": None})


async def test_async_matches_falls_back_when_binding_fails():
    async def predicate(*_args: Any, **_kwargs: Any) -> bool:
        return True

    def tool(one: int, two: int) -> int:
        return one + two

    assert await human_module._matches_async(predicate, tool, (1, 2, 3), {}) is True


async def test_async_wait_for_human_requires_workflow():
    with pytest.raises(NotInWorkflow):
        await human_module._wait_for_human_async(
            "question", EventType.QUESTION_REQUESTED, "q"
        )


def test_matches_supports_async_predicate():
    async def predicate(*_args: Any, **_kwargs: Any) -> bool:
        return True

    def tool() -> None:
        return None

    assert human_module._matches(predicate, tool, (), {}) is True


async def test_matches_async_supports_async_predicate():
    async def predicate(*_args: Any, **_kwargs: Any) -> bool:
        return True

    def tool() -> None:
        return None

    assert await human_module._matches_async(predicate, tool, (), {}) is True


async def test_async_approval_wrapper_outside_workflow(monkeypatch):
    monkeypatch.setattr(human_module, "_can_prompt", lambda: True)

    def deploy() -> str:
        return "deployed"

    wrapped = Human(deploy)

    monkeypatch.setattr("builtins.input", lambda _prompt: "y")
    assert await wrapped() == "deployed"
    monkeypatch.setattr("builtins.input", lambda _prompt: "n")
    assert (await wrapped())["status"] == "rejected"


def test_human_tool_and_predicate():
    def add(a: int) -> int:
        """Add."""
        return a + 1

    tool = Human(dspy.Tool(add))
    assert isinstance(tool, dspy.Tool)
    assert tool.name == "add"
    with pytest.raises(TypeError):
        Human(None)
    with pytest.raises(TypeError):
        Human(42)  # ty: ignore[no-matching-overload]

    assert human_module._matches(lambda value: value > 0, add, (1,), {}) is True

    class NoSignature:
        def __call__(self) -> bool:
            return True

        @property
        def __signature__(self) -> Any:
            raise TypeError("no signature")

    assert human_module._matches(lambda: True, NoSignature(), (), {}) is True


def test_human_in_workflow_and_timeout():
    def ask() -> str:
        return Human.ask("Which branch?", choices=["main", "develop"])

    asker = DurableFunction(ask, name=unique_name("ask-fn"))
    run = asker.start()
    request = wait_for_pending(run)[0]
    assert [item.id for item in Human.pending(run.id)] == [request.id]
    run.respond(request.id, "develop")
    assert run.result() == "develop"

    def approve() -> bool:
        return Human.approve("Proceed?")

    approver = DurableFunction(approve, name=unique_name("approve-fn"))
    run = approver.start()
    request = wait_for_pending(run)[0]
    run.approve(request.id)
    assert run.result() is True

    def timeout() -> str:
        return Human.ask("Anyone?", timeout=0.01)

    timed = DurableFunction(timeout, name=unique_name("timeout-fn"))
    with pytest.raises(AgentExecutionError, match="HumanTimeout"):
        timed()


def test_browser_and_mcp_recovery_hooks(monkeypatch):
    browser = BrowserSession()
    started: list[int] = []
    monkeypatch.setattr(browser, "_get_tab", lambda: started.append(1))
    assert browser.recover()["status"] == "ok"
    assert started == [1]

    recovered: list[int] = []

    class Connection:
        def recover(self) -> None:
            recovered.append(1)

    tools = MCPTools([], [Connection()])
    tools.recover()
    assert recovered == [1]


def test_facade_call_passes_through_outside_workflow(monkeypatch):
    from dspy.primitives import facade

    facade_module = cast(Any, facade)
    if not hasattr(facade_module, "FacadeInvocation"):
        monkeypatch.setattr(
            facade_module,
            "FacadeInvocation",
            type(
                "FacadeInvocation",
                (),
                {"call": staticmethod(lambda *args, **kwargs: None)},
            ),
            raising=False,
        )

    monkeypatch.setattr(
        facade_module.FacadeInvocation,
        "call",
        lambda invocation, handle, inputs=None: "original",
    )

    class FakeRLM(dspy.Module):
        def _prepare_execution_tools(self, budget: Any = None) -> dict[str, Any]:
            return {}

    Durable(FakeRLM(), name=unique_name("facade-pass"))
    Durable(FakeRLM(), name=unique_name("facade-pass-already-patched"))
    assert (
        facade_module.FacadeInvocation.call(cast(Any, SimpleNamespace()), "handle")
        == "original"
    )
    assert getattr(facade_module.FacadeInvocation.call, "__durable_patched__", False)

    monkeypatch.setattr(agent_module, "current_facade_agent", lambda: "agent")
    monkeypatch.setattr(agent_module, "in_workflow_body", lambda: True)
    instrumented: list[Any] = []
    fake_agent = SimpleNamespace(_instrument=instrumented.append)
    monkeypatch.setattr(agent_module, "_agent_for_name", lambda name: fake_agent)
    invocation = SimpleNamespace(_predictors={"handle": "predictor"})
    assert (
        facade_module.FacadeInvocation.call(cast(Any, invocation), "handle")
        == "original"
    )
    assert instrumented == ["predictor"]


def test_facade_call_absent_on_newer_dspy(monkeypatch):
    """DSPy 3.5 replaced FacadeInvocation with SandboxSession: no host predictor
    exists to instrument, and construction must not raise."""
    from dspy.primitives import facade

    monkeypatch.delattr(facade, "FacadeInvocation", raising=False)

    class FakeRLM(dspy.Module):
        def _prepare_execution_tools(self, budget: Any = None) -> dict[str, Any]:
            return {}

    Durable(FakeRLM(), name=unique_name("facade-absent"))


def test_durable_private_helpers_and_schedules(monkeypatch):
    callback = lambda: None
    assert agent_module._callbacks(callback) == [callback]
    assert context.current_facade_agent() is None

    class Client:
        def list_schedules(self, **filters: Any) -> list[dict[str, Any]]:
            return [{"schedule_name": "nightly", **filters}]

    monkeypatch.setattr(runtime_module.runtime(), "client", lambda: Client())
    assert Durable.list_schedules(status="ACTIVE") == [
        {"schedule_name": "nightly", "status": "ACTIVE"}
    ]


async def test_async_private_helpers():
    await context.check_pause_async()
    await Durable.pause_point_async()


async def test_async_llm_checkpoint_branches(monkeypatch, no_lm):
    from dbos import DBOS

    async def no_pause() -> None:
        return None

    monkeypatch.setattr(agent_module, "check_pause_async", no_pause)
    monkeypatch.setattr(agent_module, "next_operation_id", lambda: "op")
    monkeypatch.setattr(agent_module, "emit", lambda *args, **kwargs: None)
    fake = cast(Any, SimpleNamespace(retries=0, retry_on=None))

    async def value() -> str:
        return "value"

    monkeypatch.setattr(agent_module, "in_workflow_body", lambda: False)
    assert (
        await agent_module.DurableAgent._llm_call_async(fake, value, "p", "s", (), {})
        == "value"
    )

    monkeypatch.setattr(agent_module, "in_workflow_body", lambda: True)

    async def run_body(_options: Any, body: Any) -> Any:
        return await body()

    monkeypatch.setattr(DBOS, "run_step_async", staticmethod(run_body))
    assert (
        await agent_module.DurableAgent._llm_call_async(fake, value, "p", "s", (), {})
        == "value"
    )

    async def prediction(_options: Any, _body: Any) -> dict[str, Any]:
        return {
            agent_module._LLM_CHECKPOINT: True,
            "output": {"answer": "ok"},
            "output_type": "prediction",
            "usage": {"tokens": 1},
            "llm": [],
        }

    monkeypatch.setattr(DBOS, "run_step_async", staticmethod(prediction))
    predicted = await agent_module.DurableAgent._llm_call_async(
        fake, value, "p", "s", (), {}
    )
    assert predicted.answer == "ok"

    async def legacy_envelope(_options: Any, _body: Any) -> dict[str, Any]:
        return {
            agent_module._LLM_CHECKPOINT: True,
            "output": {"nested": (1, 2)},
            "output_type": "value",
        }

    monkeypatch.setattr(DBOS, "run_step_async", staticmethod(legacy_envelope))
    assert await agent_module.DurableAgent._llm_call_async(
        fake, value, "p", "s", (), {}
    ) == {"nested": (1, 2)}

    async def legacy(_options: Any, _body: Any) -> str:
        return "legacy"

    monkeypatch.setattr(DBOS, "run_step_async", staticmethod(legacy))
    assert (
        await agent_module.DurableAgent._llm_call_async(fake, value, "p", "s", (), {})
        == "legacy"
    )

    async def failed(_options: Any, _body: Any) -> Any:
        raise ValueError("boom")

    monkeypatch.setattr(DBOS, "run_step_async", staticmethod(failed))
    with pytest.raises(ValueError, match="boom"):
        await agent_module.DurableAgent._llm_call_async(fake, value, "p", "s", (), {})


async def test_async_pause_branches(monkeypatch):
    from dspy_agent_tools.durable import context as context_module

    messages = [
        None,
        {"control": "resume"},
        {"control": "pause"},
        {"control": "resume"},
    ]

    class DBOS:
        async def recv_async(self, *_args: Any, **_kwargs: Any) -> Any:
            return messages.pop(0)

    events: list[Any] = []
    monkeypatch.setattr(
        "dspy_agent_tools.durable._dbos.load_dbos",
        lambda: SimpleNamespace(DBOS=DBOS()),
    )
    monkeypatch.setattr(context_module, "in_workflow_body", lambda: True)
    monkeypatch.setattr(
        context_module, "emit", lambda event, **data: events.append(event)
    )
    state = context_module.WorkflowState("agent", "run")
    token = context_module._STATE.set(state)
    try:
        await context_module.check_pause_async()
        state.paused = True
        await context_module.check_pause_async()
        state.paused = False
        await context_module.check_pause_async()
    finally:
        context_module._STATE.reset(token)
    assert EventType.RUN_PAUSED in events
    assert EventType.RUN_RESUMED in events


def test_human_recovery_marker_and_limit(monkeypatch):
    recover = lambda: None

    def lookup() -> str:
        """Look up."""
        return "ok"

    vars(lookup)["__durable_recover__"] = recover
    wrapped = Human(dspy.Tool(lookup))
    assert getattr(wrapped.func, "__durable_recover__", None) is recover
    with pytest.raises(ValueError, match="limit"):
        Human.pending(limit=0)


def test_tool_recovery_markers():
    recover = lambda: None

    def lookup() -> str:
        """Look up."""
        return "ok"

    vars(lookup)["__durable_recover__"] = recover
    wrapped = Durable.tool(dspy.Tool(lookup))
    assert getattr(wrapped.func, "__durable_recover__", None) is recover
    guarded = Durable.tool(lookup, approval=True, recover=recover)
    assert getattr(guarded, "__durable_recover__", None) is recover


def test_run_pause_without_control_and_missing_request(monkeypatch):
    class Client:
        def retrieve_workflow(self, _run_id: str) -> Any:
            raise ValueError("missing")

    monkeypatch.setattr(Run, "_client", lambda self: Client())
    with pytest.raises(DurableExecutionError, match="control"):
        Run("x").pause()
    monkeypatch.setattr(Run, "pending", lambda self: [])
    assert Run("x")._request_payload("missing") is None


def test_worker_schedule_name_for_versioned_agent():
    from dspy_agent_tools.durable.worker import _scheduled_workflow_name

    agent = Durable(_module(), name=unique_name("versioned-agent"), version="v2")
    assert _scheduled_workflow_name(agent) == f"dspy-agent:{agent.name}@v2:scheduled"
    assert agent_module._agent_for_name(agent.name) is agent
    assert agent_module._agent_for_name("missing-agent") is None
    plain = Durable(_module(), name=unique_name("plain-agent"))
    assert agent_module._agent_for_name(plain.name) is plain


def test_speculation_is_disabled_for_durable_rlm(monkeypatch):
    calls: list[Any] = []

    class Hooks:
        @staticmethod
        def disable_rlm_speculation(module: Any) -> None:
            calls.append(module)

    monkeypatch.setitem(sys.modules, "dspy_rlm_hooks", Hooks)

    class FakeRLM(dspy.Module):
        def _prepare_execution_tools(self, budget: Any = None) -> dict[str, Any]:
            return {}

    fake = FakeRLM()
    Durable(fake, name=unique_name("spec-guard"))
    assert calls == [fake]

    monkeypatch.setitem(sys.modules, "dspy_rlm_hooks", object())
    Durable(FakeRLM(), name=unique_name("spec-no-disable"))

    class Raising:
        @staticmethod
        def disable_rlm_speculation(module: Any) -> None:
            raise RuntimeError("not installed")

    monkeypatch.setitem(sys.modules, "dspy_rlm_hooks", Raising)
    Durable(FakeRLM(), name=unique_name("spec-raise"))


def test_durable_rlm_keeps_only_explicit_speculative_read_only_tools(monkeypatch):
    calls: list[Any] = []

    def fake_call_tool(fn, args, kwargs, *, name=None, retries=0, retry_on=None):
        calls.append(name)
        return fn(*args, **kwargs)

    monkeypatch.setattr(agent_module, "call_tool", fake_call_tool)

    @tool(speculative=True, deterministic=True)
    def lookup(query: str) -> str:
        calls.append(("tool", query))
        return f"value:{query}"

    @tool(read_only=True)
    def read_only_but_unmarked(query: str) -> str:
        return query

    rlm = dspy.RLM("question -> answer", tools=[lookup, read_only_but_unmarked])
    Durable(rlm, name=unique_name("durable-spec"))

    spec = cast(Any, rlm._speculator)
    assert spec.registry.get("lookup").speculatable is True
    assert spec.registry.get("lookup").deterministic is True
    assert spec.registry.get("read_only_but_unmarked").speculatable is False
    assert spec.registry.get("llm_query").speculatable is False
    assert spec.registry.get("llm_query_batched").speculatable is False
    assert vars(rlm)["_speculation_config"].streaming is False
    assert spec._durable_claim_hooks_installed is True

    hook = spec.hooks()["lookup"]
    assert hook("x") == "value:x"
    assert calls == ["lookup", ("tool", "x")]


def test_durable_rlm_excludes_approved_speculative_tools():
    @tool(speculative=True)
    def lookup(query: str) -> str:
        return query

    rlm = dspy.RLM("question -> answer", tools=[lookup])
    Durable(rlm, name=unique_name("durable-spec-approval"), approvals=[lookup])

    spec = cast(Any, rlm._speculator)
    assert spec.registry.get("lookup").speculatable is False


def test_patch_keeps_durable_speculation_durable_safe():
    @tool(speculative=True)
    def lookup(query: str) -> str:
        return query

    agent = Durable(
        dspy.RLM("question -> answer", tools=[]),
        name=unique_name("durable-patch-spec"),
    )
    Patch(agent, tools=lookup)

    module = cast(Any, agent.module)
    spec = module._speculator
    assert spec.registry.get("lookup").speculatable is True
    assert spec.registry.get("llm_query").speculatable is False
    assert vars(module)["_speculation_config"].streaming is False
    assert getattr(module.generate_action, "__durable_predictor__", False)


def test_patch_noop_on_durable_rlm_reinstruments():
    @tool(speculative=True)
    def lookup(query: str) -> str:
        return query

    agent = Durable(
        dspy.RLM("question -> answer", tools=[lookup]),
        name=unique_name("durable-noop-patch"),
    )
    Patch(agent)
    Patch(agent, hooks=False)

    module = cast(Any, agent.module)
    assert "_hook_tracing_config" not in vars(module)
    spec = module._speculator
    assert spec.registry.get("lookup").speculatable is True


def test_durable_speculation_configure_fallback_and_error_paths(monkeypatch):
    from dspy_agent_tools.patch import patch as patch_module

    class FakeRLM(dspy.Module):
        def _prepare_execution_tools(self, budget: Any = None) -> dict[str, Any]:
            return {}

    agent = Durable(FakeRLM(), name=unique_name("spec-fallback"))
    fake = FakeRLM()
    settings = patch_module._SpeculationSettings(
        config=cast(Any, SimpleNamespace(streaming=True)),
        enabled=True,
    )
    calls: list[tuple[str, Any]] = []
    monkeypatch.setattr(patch_module, "_speculation_settings", lambda module: settings)
    monkeypatch.setattr(
        patch_module,
        "_disable_speculation",
        lambda module: calls.append(("disable", module)),
    )
    monkeypatch.setattr(patch_module, "_ensure_rlm_defaults", lambda module: None)
    monkeypatch.setattr(
        patch_module, "_enable_speculation", lambda module, _settings: None
    )
    monkeypatch.setattr(
        agent,
        "_disable_rlm_speculation",
        lambda module: calls.append(("agent-disable", module)),
    )

    agent._configure_rlm_speculation(fake)
    assert calls[0] == ("disable", fake)
    assert calls[-1] == ("agent-disable", fake)

    monkeypatch.setattr(
        patch_module,
        "_speculation_settings",
        lambda module: (_ for _ in ()).throw(RuntimeError("boom")),
    )
    calls.clear()
    agent._configure_rlm_speculation(fake)
    assert calls == [("agent-disable", fake)]


def test_durable_speculation_tools_fallback_and_installed_hooks(monkeypatch):
    from dspy_agent_tools.patch import patch as patch_module

    class Registry:
        def __init__(self) -> None:
            self._tools: dict[str, Any] = {}

        def names(self) -> list[str]:
            return list(self._tools)

        def get(self, name: str) -> Any:
            return self._tools.get(name)

    class FakeRLM(dspy.Module):
        def _prepare_execution_tools(self, budget: Any = None) -> dict[str, Any]:
            return {}

    fake = FakeRLM()
    vars(fake)["tools"] = {}
    vars(fake)["_speculator"] = SimpleNamespace(
        registry=Registry(),
        _durable_claim_hooks_installed=True,
    )
    vars(fake)["__durable_speculative_tools__"] = frozenset({"missing"})
    agent = Durable(
        dspy.RLM("question -> answer", tools=[]),
        name=unique_name("spec-fallback-tools"),
    )
    settings = patch_module._SpeculationSettings(
        config=cast(Any, SimpleNamespace(streaming=False)),
        enabled=True,
    )
    monkeypatch.setattr(patch_module, "_speculation_settings", lambda module: settings)

    agent._configure_rlm_speculation(fake)


def test_durable_speculation_import_and_disabled_paths(monkeypatch):
    class FakeRLM(dspy.Module):
        def _prepare_execution_tools(self, budget: Any = None) -> dict[str, Any]:
            return {}

    agent = Durable(FakeRLM(), name=unique_name("spec-import"))
    fake = FakeRLM()
    original_import = agent_module.importlib.import_module

    def raiser(name: str, *args: Any, **kwargs: Any) -> Any:
        if name == "dspy_rlm_hooks":
            raise ImportError("missing")
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(agent_module.importlib, "import_module", raiser)
    agent._configure_rlm_speculation(fake)
    agent._disable_rlm_speculation(fake)
    monkeypatch.setattr(agent_module.importlib, "import_module", original_import)

    rlm = dspy.RLM("question -> answer", tools=[])
    Patch(rlm, speculation=False)
    Durable(rlm, name=unique_name("spec-disabled"))
    assert "_speculator" not in vars(rlm)


def test_durable_rlm_speculation_revalidates_and_registers_entries():
    from dspy_agent_tools import ToolSpec

    @tool(speculative=True)
    def lookup(query: str) -> str:
        return query

    rlm = dspy.RLM("question -> answer", tools=[lookup])
    agent = Durable(rlm, name=unique_name("durable-spec-revalidate"))
    spec = cast(Any, rlm._speculator)
    spec.registry._tools.pop("lookup")
    agent._instrument()
    assert spec.registry.get("lookup").speculatable is True

    tool_obj = rlm._user_tools["lookup"]
    func = getattr(tool_obj, "func", tool_obj)
    vars(func)["__tool_spec__"] = ToolSpec(read_only=True, speculative=False)
    agent._instrument()
    assert spec.registry.get("lookup").speculatable is False


def test_durable_rlm_async_speculative_hook_uses_async_step(monkeypatch):
    async_calls: list[Any] = []

    async def fake_call_tool_async(
        fn: Any,
        args: Any,
        kwargs: Any,
        *,
        name: Any = None,
        retries: Any = 0,
        retry_on: Any = None,
    ) -> Any:
        async_calls.append(name)
        return await fn(*args, **kwargs)

    monkeypatch.setattr(agent_module, "call_tool_async", fake_call_tool_async)

    @tool(speculative=True)
    async def lookup(query: str) -> str:
        return f"value:{query}"

    rlm = dspy.RLM("question -> answer", tools=[lookup])
    Durable(rlm, name=unique_name("durable-async-spec"))
    hook = cast(Any, rlm._speculator.hooks()["lookup"])
    assert inspect.iscoroutinefunction(hook)
    import asyncio

    assert asyncio.run(hook("x")) == "value:x"
    assert async_calls == ["lookup"]


def test_tenant_scoped_pending_and_authorizer(monkeypatch):
    from dataclasses import replace

    calls: list[tuple[str, str | None]] = []

    def authorizer(action: str, run_id: str, tenant: str | None, request: Any) -> bool:
        calls.append((action, tenant))
        return tenant == "alpha"

    monkeypatch.setattr(
        runtime_module.runtime(),
        "config",
        replace(runtime_module.runtime().config, authorizer=authorizer),
    )

    asker = DurableFunction(
        lambda: Human.ask("Which tenant?"),
        name=unique_name("tenant-ask"),
        tenant="alpha",
    )
    run = asker.start()
    request = wait_for_pending(run)[0]
    assert [item.id for item in Human.pending(tenant="alpha")] == [request.id]
    assert Human.pending(tenant="beta") == []

    with pytest.raises(PermissionError):
        Run(run.id, tenant="beta").respond(request.id, "wrong")
    with pytest.raises(DurableExecutionError, match="not pending"):
        Run(run.id, tenant="alpha").respond("unknown", "wrong")
    monkeypatch.setattr(
        runtime_module.runtime(),
        "config",
        replace(runtime_module.runtime().config, authorizer=lambda *_: False),
    )
    with pytest.raises(PermissionError, match="not authorized"):
        run.respond(request.id, "denied")
    monkeypatch.setattr(
        runtime_module.runtime(),
        "config",
        replace(runtime_module.runtime().config, authorizer=authorizer),
    )
    run.respond(request.id, "alpha")
    assert run.result() == "alpha"
    assert ("respond", "alpha") in calls


def test_recovery_exhausted_run_is_terminal(monkeypatch):
    monkeypatch.setattr(Run, "status", lambda self: "MAX_RECOVERY_ATTEMPTS_EXCEEDED")
    assert Run("x").is_active() is False

    class Client:
        def read_stream(self, *_args: Any, **_kwargs: Any) -> list[Any]:
            return []

    monkeypatch.setattr(Run, "_client", lambda self: Client())
    assert list(Run("x").events()) == []


def test_run_control_helpers(monkeypatch):
    assert "Run" in repr(Run("x"))
    assert Run.get("x").id == "x"

    class Missing:
        def get_status(self) -> Any:
            raise ValueError("missing")

        def get_result(self) -> Any:
            raise TypeError("unpicklable")

    class Fake:
        def retrieve_workflow(self, _run_id: str) -> Missing:
            return Missing()

        def get_event(self, *_args: Any, **_kwargs: Any) -> Any:
            raise ValueError("missing")

    monkeypatch.setattr(Run, "_client", lambda self: Fake())
    with pytest.raises(DurableExecutionError):
        Run("x").status()
    with pytest.raises(DurableExecutionError):
        Run("x").result()

    class DurableFailure:
        def get_result(self) -> Any:
            raise DurableExecutionError("x", "boom")

    class DurableFake:
        def retrieve_workflow(self, _run_id: str) -> DurableFailure:
            return DurableFailure()

    monkeypatch.setattr(Run, "_client", lambda self: DurableFake())
    with pytest.raises(DurableExecutionError):
        Run("x").result()
    monkeypatch.setattr(Run, "_client", lambda self: Fake())
    with pytest.raises(ValueError, match="missing"):
        Run("x").pending()

    class CancelFake(Fake):
        def cancel_workflow(self, _run_id: str) -> None:
            return None

        def send(self, *_args: Any, **_kwargs: Any) -> None:
            raise ValueError("cannot send")

    monkeypatch.setattr(Run, "_client", lambda self: CancelFake())
    monkeypatch.setattr(Run, "pending", lambda self: [SimpleNamespace(id="request")])
    Run("x").cancel()

    class ResumeFake(Fake):
        def resume_workflow(self, _run_id: str) -> None:
            return None

    monkeypatch.setattr(Run, "_client", lambda self: ResumeFake())
    assert Run("x").resume().id == "x"


def test_run_fork_and_retry(monkeypatch):
    class Client:
        def fork_workflow(self, run_id: str, start_step: int, **kwargs: Any) -> Any:
            assert (run_id, start_step) == ("parent", 2)
            return SimpleNamespace(get_workflow_id=lambda: "child")

        def resume_workflow(self, run_id: str) -> None:
            return None

    monkeypatch.setattr(Run, "_client", lambda self: Client())
    assert Run("parent").fork(2).id == "child"
    assert Run("parent").retry().id == "parent"


async def test_run_async_events(direct_answers_lm, launched_runtime):
    agent = Durable(_module(), name=unique_name("events"))
    run = agent.start(question="?")
    run.result()

    assert [event async for event in run.aevents()]
    assert list(run)


def test_dbos_passthrough_alert_handler_before_launch(monkeypatch):
    calls: list[Any] = []

    class FakeDBOS:
        @classmethod
        def alert_handler(cls, func: Any) -> Any:
            calls.append(("register", func))
            return func

    monkeypatch.setattr(
        runtime_module.runtime(),
        "ensure_instance",
        lambda: calls.append("instance"),
    )
    monkeypatch.setattr(
        agent_module,
        "load_dbos",
        lambda: SimpleNamespace(DBOS=FakeDBOS),
    )
    agent_module._PASSTHROUGH_CACHE.pop("alert_handler", None)

    def handler(rule_type: str, message: str, metadata: dict[str, str]) -> None:
        return None

    assert Durable.alert_handler(handler) is handler
    agent_module._PASSTHROUGH_CACHE.pop("alert_handler", None)
    assert calls == ["instance", ("register", handler)]


def test_dbos_passthrough_missing_optional_dependency(monkeypatch):
    def missing() -> Any:
        raise ImportError("no dbos")

    monkeypatch.setattr(agent_module, "load_dbos", missing)
    with pytest.raises(AttributeError):
        _dbos_api("list_queues")
    assert "configure" in dir(Durable)


def test_dbos_passthrough_metaclass(monkeypatch):
    assert "list_workflows" in dir(Durable)
    first = _dbos_api("list_workflows")
    second = _dbos_api("list_workflows")
    assert first is second
    assert first.__name__ == "list_workflows"
    assert _dbos_api("patch").__name__ == "patch"
    with pytest.raises(AttributeError):
        _dbos_api("does_not_exist")
    with pytest.raises(AttributeError, match="has no attribute"):
        agent_module._dbos_passthrough_attribute("does_not_exist")

    monkeypatch.setattr(
        agent_module.inspect,
        "signature",
        lambda _target: (_ for _ in ()).throw(ValueError("no signature")),
    )
    agent_module._PASSTHROUGH_CACHE.pop("list_queues", None)
    assert callable(_dbos_api("list_queues"))
    agent_module._PASSTHROUGH_CACHE.pop("list_queues", None)


def test_durable_workflow_input_helpers(monkeypatch):
    def sample(a: int, b: int = 2, **extra: Any) -> Any:
        return a, b, extra

    assert agent_module._durable_workflow_inputs(sample, (1,), {"c": 3}) == {
        "a": 1,
        "c": 3,
    }

    def variadic(*args: Any) -> Any:
        return args

    with pytest.raises(TypeError, match="variadic positional"):
        agent_module._durable_workflow_inputs(variadic, (1,), {})

    monkeypatch.setattr(
        agent_module.inspect,
        "signature",
        lambda _func: (_ for _ in ()).throw(ValueError("no signature")),
    )
    with pytest.raises(TypeError, match="keyword arguments only"):
        agent_module._durable_workflow_inputs(sample, (1,), {})


def test_durable_target_lookup_and_worker_unwrap():
    func = Durable(lambda value: value, name=unique_name("lookup-fn"))
    worker_func = Worker(func)
    assert agent_module._durable_workflow_target(worker_func) is func._run_workflow
    assert (
        agent_module._durable_target_by_workflow_name(func._run_workflow_name) is func
    )

    agent = Durable(_module(), name=unique_name("lookup-agent"))
    assert agent_module._durable_workflow_target(agent) is agent._run_workflow
    assert (
        agent_module._durable_target_by_workflow_name(agent._run_workflow_name) is agent
    )
    assert agent_module._durable_target_by_workflow_name(unique_name("missing")) is None


def test_runtime_ensure_instance_paths(monkeypatch):
    monkeypatch.setattr(runtime_module, "_live_instance", lambda: object())
    runtime_module._Runtime().ensure_instance()

    monkeypatch.setattr(runtime_module, "_live_instance", lambda: None)
    unmanaged = runtime_module._Runtime()
    unmanaged.configure(manage_runtime=False)
    with pytest.raises(DurableError, match="existing DBOS"):
        unmanaged.ensure_instance()


def test_destroy_resets_runtime(monkeypatch):
    destroyed: list[dict[str, Any]] = []
    monkeypatch.setattr(
        runtime_module.runtime(),
        "destroy",
        lambda **kwargs: destroyed.append(kwargs),
    )
    Durable.destroy(destroy_registry=True, workflow_completion_timeout_sec=2)
    assert destroyed == [
        {"destroy_registry": True, "workflow_completion_timeout_sec": 2}
    ]

    fresh: Any = type(runtime_module.runtime())()
    fresh.launched = True
    fake_client = SimpleNamespace(destroyed=False)

    def destroy_client() -> None:
        fake_client.destroyed = True

    fake_client.destroy = destroy_client
    fresh.client_instance = fake_client
    live = SimpleNamespace(_launched=True)
    calls: list[dict[str, Any]] = []

    def fake_destroy(**kwargs: Any) -> None:
        calls.append(kwargs)

    monkeypatch.setattr(runtime_module, "_live_instance", lambda: live)
    monkeypatch.setattr(
        runtime_module,
        "load_dbos",
        lambda: SimpleNamespace(DBOS=SimpleNamespace(destroy=fake_destroy)),
    )
    fresh.destroy(destroy_registry=True, workflow_completion_timeout_sec=3)
    assert fake_client.destroyed is True
    assert calls == [{"destroy_registry": True, "workflow_completion_timeout_sec": 3}]
    assert fresh.launched is False
    assert fresh.client_instance is None
    monkeypatch.setattr(runtime_module, "_live_instance", lambda: None)
    fresh.destroy()
    assert len(calls) == 1


def test_schedule_helpers_and_target_resolution(monkeypatch):
    from dbos import _dbos as dbos_module

    assert (
        schedule_module._target_kind(Durable(_module(), name=unique_name("kind-agent")))
        == "agent"
    )
    assert (
        schedule_module._target_kind(Durable(lambda: None, name=unique_name("kind-fn")))
        == "function"
    )
    assert schedule_module._target_kind(object()) == "dbos"

    def unknown(_target: Any) -> str:
        raise RuntimeError("not registered")

    monkeypatch.setattr(dbos_module, "get_dbos_func_name", unknown)
    with pytest.raises(DurableError, match="not a Durable"):
        schedule_module.resolve_target(object())

    monkeypatch.setattr(dbos_module, "get_dbos_func_name", lambda _target: "Obj.tick")
    monkeypatch.setattr(
        dbos_module,
        "get_func_info",
        lambda _target: SimpleNamespace(
            durable_object=SimpleNamespace(object_name="Obj"),
            func_type=SimpleNamespace(name="Instance"),
            class_info=None,
        ),
    )
    with pytest.raises(DurableError, match="must be scheduled"):
        schedule_module.resolve_target(SimpleNamespace())
    bound = SimpleNamespace(__self__=SimpleNamespace(object_id="object-1"))
    assert schedule_module.resolve_target(bound) == {
        "workflow_name": "Obj.tick",
        "object_name": "Obj",
        "object_id": "object-1",
    }

    monkeypatch.setattr(
        dbos_module,
        "get_func_info",
        lambda _target: SimpleNamespace(
            durable_object=None,
            func_type=SimpleNamespace(name="Instance"),
            class_info=None,
        ),
    )
    with pytest.raises(DurableError, match="configured instance"):
        schedule_module.resolve_target(object())

    monkeypatch.setattr(
        dbos_module,
        "get_func_info",
        lambda _target: SimpleNamespace(
            durable_object=None,
            func_type=SimpleNamespace(name="Class"),
            class_info=SimpleNamespace(registered_name="Service"),
        ),
    )
    assert schedule_module.resolve_target(object()) == {
        "workflow_name": "Obj.tick",
        "workflow_class_name": "Service",
    }

    agent = Durable(_module(), name=unique_name("resolve-agent"))
    worker = Worker(agent)
    assert schedule_module.resolve_target(agent) == {
        "workflow_name": agent._scheduled_workflow_name
    }
    assert schedule_module.resolve_target(worker) == {
        "workflow_name": agent._scheduled_workflow_name
    }
    assert schedule_module._workflow_fn(worker) is agent._scheduled_workflow
    assert schedule_module._target_kind(worker) == "agent"

    with pytest.raises(DurableError, match="cron is required"):
        schedule_module.pick_option("cron", None, "schedule", None, required=True)
    with pytest.raises(DurableError, match="workflow_fn"):
        schedule_module.register(name=unique_name("missing"), cron="0 0 0 1 1 *")


def test_agent_scheduled_inputs(monkeypatch):
    class ScheduledModule(dspy.Module):
        def __init__(self) -> None:
            super().__init__()

        def forward(
            self,
            context: Any = None,
            scheduled_at: Any = None,
            scheduled_time: Any = None,
        ) -> Any:
            return context, scheduled_at, scheduled_time

    agent = Durable(
        ScheduledModule(),
        name=unique_name("scheduled-agent-inputs"),
    )
    at = datetime.now(UTC)
    assert agent._scheduled_inputs(at, None) == {
        "context": {},
        "scheduled_at": at,
        "scheduled_time": at,
    }
    with pytest.raises(DurableError, match="mapping"):
        agent._scheduled_inputs(at, "not-a-mapping")
    monkeypatch.setattr(
        agent_module.inspect,
        "signature",
        lambda _target: (_ for _ in ()).throw(ValueError("no signature")),
    )
    assert agent._scheduled_inputs(at, {"question": "?"}) == {"question": "?"}


def test_schedule_repr_and_backfill(monkeypatch):
    assert "nightly" in repr(Schedule("nightly"))
    assert Schedule.get("nightly").name == "nightly"

    class Client:
        def backfill_schedule(self, name: str, start: Any, end: Any) -> list[Any]:
            assert name == "nightly"
            return [SimpleNamespace(get_workflow_id=lambda: "backfilled")]

    monkeypatch.setattr(Schedule, "_client", lambda self: Client())
    assert [run.id for run in Schedule("nightly").backfill(1, 2)] == ["backfilled"]


def test_worker_variants_and_tools(monkeypatch):
    dspy.configure(lm=KeyedLM(DIRECT_ANSWERS))
    agent = Durable(_module(), name=unique_name("worker-agent"))
    worker = Worker(agent)
    assert "question" in inspect.signature(worker).parameters

    def plain(value: int) -> int:
        return value

    function_worker = Worker(plain)
    assert function_worker.name.endswith("plain")
    with pytest.raises(TypeError):
        Worker(42)

    @Durable.worker(name=unique_name("echo"), queue=unique_name("echo-queue"))
    def echo(value: int) -> int:
        """Echo."""
        return value

    worker = Worker(echo)
    tools = {tool.name: tool for tool in worker_tools([worker])}
    assert "schedule_worker" in tools
    assert tools["list_workers"]() == [worker.name]
    run_id = tools["start_worker"](name=worker.name, inputs={"value": 5})
    assert tools["worker_result"](run_id=run_id) == 5
    assert tools["worker_status"](run_id=run_id) == "SUCCESS"
    assert tools["wait_for_workers"](run_ids=[run_id]) == {run_id: 5}
    assert "cancelled" in tools["cancel_worker"](run_id=run_id)
    schedule_name = tools["schedule_worker"](
        name=worker.name, cron="0 0 0 1 1 *", inputs={"value": 1}
    )
    assert any(
        row["schedule_name"] == schedule_name for row in tools["list_schedules"]()
    )
    Durable.get_schedule(schedule_name).delete()

    limited = worker_tools([worker], schedules=False)
    assert {tool.name for tool in limited} == {
        "list_workers",
        "start_worker",
        "worker_status",
        "worker_result",
        "cancel_worker",
        "wait_for_workers",
    }
    with pytest.raises(DurableError):
        worker_tools([])


def test_verbose_logging_controls(caplog):
    runtime = runtime_module._Runtime(
        config=runtime_module.RuntimeConfig(name="verbose-test")
    )
    runtime.set_verbose(True)
    assert logging.getLogger("dbos").level == logging.INFO
    assert logging.getLogger("dspy.primitives.module").level == logging.WARNING
    runtime.set_verbose(False)
    assert logging.getLogger("dbos").level == logging.WARNING
    assert logging.getLogger("dspy.primitives.module").level == logging.ERROR

    explicit = runtime_module._Runtime(
        config=runtime_module.RuntimeConfig(name="explicit", log_level="ERROR")
    )
    explicit.set_verbose(False)
    assert logging.getLogger("dbos").level == logging.ERROR
    runtime.set_verbose(False)

    dspy.configure(lm=KeyedLM(DIRECT_ANSWERS))
    with caplog.at_level(logging.WARNING, logger="dspy.primitives.module"):
        Durable(
            _react("question -> answer", tools=[]),
            name=unique_name("quiet"),
            verbose=True,
        )
    assert not [
        record
        for record in caplog.records
        if "Calling module.forward" in record.getMessage()
    ]
    runtime_module.runtime().set_verbose(False)


async def test_capturing_lm():
    from dspy.clients.base_lm import BaseLM

    from dspy_agent_tools.durable.lm import CapturingLM, capture_lm

    class FakeLM(BaseLM):
        def __init__(self) -> None:
            super().__init__(model="fake")
            self.extra = "delegated"

        def __call__(self, *args: Any, **kwargs: Any) -> Any:
            return ["sync"]

        async def acall(self, *args: Any, **kwargs: Any) -> Any:
            return ["async"]

    lm = FakeLM()
    capture = capture_lm(lm)
    assert isinstance(capture, CapturingLM)
    assert capture("prompt") == ["sync"]
    assert await capture.acall("prompt") == ["async"]
    assert capture.responses == [["sync"], ["async"]]
    assert capture.extra == "delegated"
    assert repr(capture) == "CapturingLM(fake)"
    with pytest.raises(AttributeError):
        CapturingLM.__getattr__(capture, "_lm")
    assert capture_lm(None) is None
    assert capture_lm(object()) is None
    assert capture_lm(capture) is None


def test_capturing_lm_mirrors_capabilities():
    from dspy.clients.base_lm import BaseLM

    from dspy_agent_tools.durable.lm import capture_lm

    class DeclaredLM(BaseLM):
        supports_function_calling = True
        supports_reasoning = True
        supports_response_schema = True

        @property
        def supported_params(self) -> set[str]:
            return {"tools", "reasoning_effort"}

        @property
        def supported_tool_result_media(self) -> set[str]:
            return {"image"}

    capture = capture_lm(DeclaredLM("declared"))
    assert capture is not None
    # The adapter reads these to decide between native tools/reasoning and
    # inlining them into the prompt; the proxy must answer for the real LM.
    assert capture.supports_function_calling is True
    assert capture.supports_reasoning is True
    assert capture.supports_response_schema is True
    assert capture.supported_params == {"tools", "reasoning_effort"}
    assert capture.supported_tool_result_media == {"image"}


def test_summarize_and_checkpoint_value():
    class Broken:
        def toDict(self) -> Any:
            raise RuntimeError("no")

    assert tool_module.summarize(Broken()) == "<Broken>"
    lock = threading.Lock()
    with pytest.raises(DurableError, match="cannot serialize"):
        tool_module.checkpoint_value({"lock": lock})
    assert tool_module.checkpoint_value({"value": 1}) == {"value": 1}


def test_llm_checkpoint_fallback_and_legacy(monkeypatch):
    monkeypatch.setattr(agent_module, "in_workflow_body", lambda: True)
    monkeypatch.setattr(agent_module, "next_operation_id", lambda: "op")
    dspy.configure(lm=None)
    fake_self = SimpleNamespace(retries=0)
    monkeypatch.setattr(
        "dbos.DBOS.run_step",
        staticmethod(lambda options, body: body()),
    )
    result = agent_module.DurableAgent._llm_call(
        cast(Any, fake_self), lambda: "direct", "predictor", "step", (), {}
    )
    assert result == "direct"

    monkeypatch.setattr(
        "dbos.DBOS.run_step",
        staticmethod(
            lambda options, body: {
                agent_module._LLM_CHECKPOINT: True,
                "output": {"nested": (1, 2)},
                "output_type": "value",
            }
        ),
    )
    result = agent_module.DurableAgent._llm_call(
        cast(Any, fake_self), lambda: "unused", "predictor", "step", (), {}
    )
    assert result == {"nested": (1, 2)}

    monkeypatch.setattr(
        "dbos.DBOS.run_step",
        staticmethod(lambda options, body: "legacy"),
    )
    result = agent_module.DurableAgent._llm_call(
        cast(Any, fake_self), lambda: "unused", "predictor", "step", (), {}
    )
    assert result == "legacy"


def test_llm_checkpoint_restores_prediction_usage(monkeypatch):
    monkeypatch.setattr(agent_module, "in_workflow_body", lambda: True)
    monkeypatch.setattr(agent_module, "next_operation_id", lambda: "op")
    monkeypatch.setattr(
        "dbos.DBOS.run_step",
        staticmethod(
            lambda options, body: {
                agent_module._LLM_CHECKPOINT: True,
                "output": {"answer": "ok"},
                "output_type": "prediction",
                "usage": {"tokens": 3},
                "llm": [],
            }
        ),
    )
    output = agent_module.DurableAgent._llm_call(
        cast(Any, SimpleNamespace(retries=0)),
        lambda: "unused",
        "predictor",
        "step",
        (),
        {},
    )
    assert output.answer == "ok"
    assert output.get_lm_usage() == {"tokens": 3}


def test_jsonable_renders_diagnostic_data():
    import json
    from dataclasses import dataclass

    @dataclass
    class Point:
        x: int

    class ToDict:
        def toDict(self) -> Any:
            return {"ok": True}

    class SelfDict:
        def toDict(self) -> Any:
            return self

    class Named:
        name = "tool"

    class Broken:
        def toDict(self) -> Any:
            raise RuntimeError("no")

    class ModelDump:
        def model_dump(self) -> Any:
            return {"model": True}

    class OldDict:
        def dict(self) -> Any:
            return {"old": True}

    rendered = tool_module.jsonable(
        {
            "none": None,
            "flag": True,
            "number": 1,
            "float": 1.5,
            "string": "x",
            "datetime": datetime(2026, 12, 23, 23, 51, tzinfo=UTC),
            "bytes": b"abc",
            "sequence": (1, 2),
            "set": {1},
            "point": Point(1),
            "todict": ToDict(),
            "selfdict": SelfDict(),
            "named": Named(),
            "broken": Broken(),
            "model": ModelDump(),
            "old": OldDict(),
            "plain": object(),
        }
    )
    json.dumps(rendered)
    assert rendered["bytes"] == "<bytes:3>"
    assert rendered["datetime"] == "2026-12-23T23:51:00+00:00"
    assert rendered["point"] == {"x": 1}
    assert rendered["todict"] == {"ok": True}
    assert rendered["model"] == {"model": True}
    assert rendered["old"] == {"old": True}
    assert rendered["named"] == "<Named:tool>"
    assert rendered["selfdict"] == "<SelfDict>"
    assert rendered["broken"] == "<Broken>"
    assert rendered["plain"] == "<object>"


def test_write_event_skips_existing(monkeypatch):
    from sqlalchemy import Column, Integer, MetaData, String, Table

    streams = Table(
        "streams",
        MetaData(),
        Column("workflow_uuid", String),
        Column("key", String),
        Column("function_id", Integer),
        Column("offset", Integer),
    )

    class Result:
        def first(self) -> Any:
            return (0,)

    class Connection:
        def __enter__(self) -> Any:
            return self

        def __exit__(self, *args: object) -> None:
            return None

        def execute(self, statement: Any) -> Result:
            return Result()

    class Engine:
        def connect(self) -> Connection:
            return Connection()

    class SysDB:
        engine = Engine()
        tables = SimpleNamespace(streams=streams)

        def write_stream_from_step(self, *args: Any, **kwargs: Any) -> None:
            raise AssertionError("existing event must not be written again")

    fake = SimpleNamespace(_sys_db=SysDB())
    monkeypatch.setattr("dbos._dbos._get_dbos_instance", lambda: fake)
    context._write_event("run-1", 0, {"type": "run.started"})


def test_set_workflow_event_outside_workflow_is_noop():
    assert context.set_workflow_event("agent.input", {"question": "?"}) is None


def test_auto_factory_names_fall_back_to_callable_defaults():
    from dspy_agent_tools.durable.agent import DurableAgent

    class Factory:
        def __call__(self, required: str):
            return _module()

    first = DurableAgent(factory=Factory())
    second = DurableAgent(factory=Factory())

    expected = f"{Factory.__module__}.factory"
    assert first.name == expected
    assert second.name == f"{expected}#2"


def test_factory_with_uninspectable_signature_builds_at_registration(monkeypatch):
    calls: list[int] = []

    def factory():
        calls.append(1)
        return _module()

    monkeypatch.setattr(
        agent_module.inspect,
        "signature",
        lambda _target: (_ for _ in ()).throw(TypeError("no signature")),
    )
    agent = Durable.agent(name=unique_name("uninspectable-factory"))(factory)

    assert calls == [1]
    assert agent.module is not None


def test_factory_positional_only_inputs_are_split():
    def factory(first, second=2, /):
        return _module()

    agent = Durable.agent(name=unique_name("positional-only"))(factory)

    assert agent._split_factory_inputs({}) == ((), {}, {})
    assert agent._split_factory_inputs({"first": "a"}) == (("a", 2), {}, {})
    assert agent._split_factory_inputs(
        {"first": "a", "second": 3, "question": "?"}
    ) == (("a", 3), {}, {"question": "?"})


def test_scheduled_inputs_fill_factory_parameters():
    def factory(
        work: str,
        scheduled_time: Any = None,
        scheduled_at: Any = None,
        context: Any = None,
    ):
        return _module()

    agent = Durable.agent(name=unique_name("scheduled-factory"))(factory)
    at = datetime.now(UTC)

    assert agent._scheduled_inputs(at, None) == {
        "scheduled_time": at,
        "scheduled_at": at,
        "context": {},
    }
    assert agent._scheduled_inputs(
        at,
        {"scheduled_time": "time", "scheduled_at": "at", "context": {"x": 1}},
    ) == {"scheduled_time": "time", "scheduled_at": "at", "context": {"x": 1}}


def test_prediction_checkpoint_preserves_completions_and_field_types(monkeypatch):
    from dspy_agent_tools.durable.serializer import _dumps, _loads

    monkeypatch.setattr(agent_module, "in_workflow_body", lambda: True)
    monkeypatch.setattr(agent_module, "next_operation_id", lambda: "op")
    monkeypatch.setattr(
        "dbos.DBOS.run_step",
        staticmethod(lambda options, body: _loads(_dumps(body()))),
    )
    prediction = dspy.Prediction.from_completions({"answer": [(1, 2), (3, 4)]})
    result = agent_module.DurableAgent._llm_call(
        cast(Any, SimpleNamespace(retries=0)),
        lambda: prediction,
        "predictor",
        "step",
        (),
        {},
    )
    assert result.answer == (1, 2)
    assert result.completions.answer == [(1, 2), (3, 4)]


class _RecordingSpan:
    def __init__(self) -> None:
        self.attributes: dict[str, Any] = {}

    def is_recording(self) -> bool:
        return True

    def set_attribute(self, key: str, value: Any) -> None:
        self.attributes[key] = value


def test_set_span_attributes_serializes_payloads(monkeypatch):
    import opentelemetry.trace as otel_trace

    from dspy_agent_tools.durable._tracing import set_span_attributes

    span = _RecordingSpan()
    monkeypatch.setattr(otel_trace, "get_current_span", lambda: span)
    circular: dict[str, Any] = {}
    circular["self"] = circular
    set_span_attributes(
        text="hello",
        number=3,
        flag=True,
        data={"items": [1, 2]},
        raw=b"abc",
        skipped=None,
        circular=circular,
    )
    assert span.attributes["text"] == "hello"
    assert span.attributes["number"] == 3
    assert span.attributes["flag"] is True
    assert span.attributes["data"] == '{"items":[1,2]}'
    assert span.attributes["raw"] == "<bytes:3>"
    assert "skipped" not in span.attributes
    assert span.attributes["circular"]


def test_set_span_attributes_without_active_span_is_noop(monkeypatch):
    import opentelemetry.trace as otel_trace

    from dspy_agent_tools.durable._tracing import set_span_attributes

    monkeypatch.setattr(otel_trace, "get_current_span", lambda: None)
    set_span_attributes(input={"question": "?"})
    monkeypatch.setattr(
        otel_trace,
        "get_current_span",
        lambda: SimpleNamespace(is_recording=lambda: False),
    )
    set_span_attributes(input={"question": "?"})


def test_llm_step_records_payload_on_span(monkeypatch):
    import opentelemetry.trace as otel_trace

    span = _RecordingSpan()
    monkeypatch.setattr(otel_trace, "get_current_span", lambda: span)
    monkeypatch.setattr(agent_module, "in_workflow_body", lambda: True)
    monkeypatch.setattr(agent_module, "next_operation_id", lambda: "op")
    monkeypatch.setattr(
        "dbos.DBOS.run_step",
        staticmethod(lambda options, body: body()),
    )
    result = agent_module.DurableAgent._llm_call(
        cast(Any, SimpleNamespace(retries=0)),
        lambda **kwargs: "answer",
        "predictor",
        "step",
        (),
        {"question": "q"},
    )
    assert result == "answer"
    assert span.attributes["input"] == '{"args":[],"kwargs":{"question":"q"}}'
    assert span.attributes["output"] == "answer"
    assert span.attributes["llm"] == "[]"


def test_tool_step_records_payload_on_span(monkeypatch):
    import opentelemetry.trace as otel_trace

    span = _RecordingSpan()
    monkeypatch.setattr(otel_trace, "get_current_span", lambda: span)
    monkeypatch.setattr(tool_module, "in_workflow_body", lambda: True)
    monkeypatch.setattr(tool_module, "has_workflow_state", lambda: False)
    monkeypatch.setattr(
        tool_module,
        "_run_sync_step",
        lambda name, body, retries, retry_on: body(),
    )
    result = tool_module.call_tool(
        lambda city: f"sunny in {city}",
        ("Paris",),
        {},
    )
    assert result == "sunny in Paris"
    assert span.attributes["input"] == '{"args":["Paris"],"kwargs":{}}'
    assert span.attributes["output"] == "sunny in Paris"
