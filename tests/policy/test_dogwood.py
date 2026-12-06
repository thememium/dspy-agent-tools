"""Integration tests against the optional dogwood-py native engine."""

from __future__ import annotations

import sys
import threading
import types
from pathlib import Path
from typing import Any, cast

import pytest

import dspy_agent_tools.policy.backends as backend_module
from dspy_agent_tools import (
    Policy,
    PolicyBackendError,
    PolicyConfigurationError,
    PolicyDenied,
    PolicySchemaError,
)
from dspy_agent_tools.policy import (
    BackendCapabilities,
    PolicyBundle,
    PolicyEvent,
    PolicyRequest,
    PolicyScope,
    load_backend,
)
from dspy_agent_tools.policy.backends import base as backend_base
from dspy_agent_tools.policy.backends.dogwood import DogwoodBackend, DogwoodSession

FIXTURES = Path(__file__).parent / "fixtures"
SCHEMA = FIXTURES / "schema.cedarschema"
EVENT = FIXTURES / "event.dwschema"
TRANSFER = FIXTURES / "transfer.dw"


def transfer_policy(**options: Any) -> Policy:
    options.setdefault("action", "Agent::Action::Transfer")
    options.setdefault(
        "input",
        lambda name, payload, scope: {"amount": payload["amount"], "user": "alice"},
    )
    return Policy.from_files(
        TRANSFER,
        policy_schema=SCHEMA,
        event_schema=EVENT,
        **options,
    )


def test_allows_then_denies_temporal_cap():
    calls: list[int] = []
    policy = transfer_policy()

    def transfer(amount: int) -> int:
        calls.append(amount)
        return amount

    tool = policy.wrap(transfer)
    with policy.session(
        "s",
        principal='Agent::OAuthUser::"alice"',
        resource='Agent::Gateway::"trading"',
    ):
        assert tool(20) == 20
        assert tool(20) == 20
        with pytest.raises(PolicyDenied) as info:
            tool(20)
    assert calls == [20, 20]
    assert info.value.decision.decision == "Deny"
    assert policy.describe()["capabilities"]["temporal"] is True
    assert policy.describe()["policy_ids"] == ["transfer_window_limit"]


def test_sessions_do_not_share_temporal_history():
    policy = transfer_policy()

    def transfer(amount: int) -> int:
        return amount

    tool = policy.wrap(transfer)
    scope = {
        "principal": 'Agent::OAuthUser::"alice"',
        "resource": 'Agent::Gateway::"trading"',
    }
    with policy.session("s", **scope):
        tool(20)
        tool(20)
        with pytest.raises(PolicyDenied):
            tool(20)
    with policy.session("s", **scope):
        assert tool(20) == 20


def test_tenants_are_isolated():
    policy = transfer_policy()
    tool = policy.wrap(lambda amount: amount)
    scope = {
        "principal": 'Agent::OAuthUser::"alice"',
        "resource": 'Agent::Gateway::"trading"',
    }
    with policy.session("s", tenant_id="a", **scope):
        tool(20)
        tool(20)
    with policy.session("s", tenant_id="b", **scope):
        tool(20)
        tool(20)


def test_quoted_runtime_action_is_normalized():
    policy = transfer_policy(action='Agent::Action::"Transfer"')
    tool = policy.wrap(lambda amount: amount)
    with policy.session(
        "s",
        principal='Agent::OAuthUser::"alice"',
        resource='Agent::Gateway::"trading"',
    ):
        assert tool(20) == 20


def test_untyped_identifiers_are_formatted_by_backend_options():
    policy = transfer_policy(
        backend_options={
            "principal_type": "Agent::OAuthUser",
            "resource_type": "Agent::Gateway",
        }
    )
    tool = policy.wrap(lambda amount: amount)
    with policy.session("s", principal="alice", resource="trading"):
        assert tool(20) == 20


def test_invalid_untyped_identifier_fails_closed():
    policy = transfer_policy()
    tool = policy.wrap(lambda amount: amount)
    with policy.session(
        "s",
        principal='bad"value',
        resource='Agent::Gateway::"trading"',
    ):
        with pytest.raises(PolicyBackendError, match="not a valid entity UID"):
            tool(20)


def test_missing_optional_dependency_is_actionable(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setitem(sys.modules, "dogwood", None)
    with pytest.raises(PolicyConfigurationError, match="requires dogwood-py"):
        Policy.from_files(
            TRANSFER,
            policy_schema=SCHEMA,
            event_schema=EVENT,
            backend="dogwood",
        )


def test_unavailable_native_extension_is_actionable(monkeypatch: pytest.MonkeyPatch):
    dogwood = pytest.importorskip("dogwood")
    monkeypatch.setattr(dogwood.native, "available", lambda: False)
    with pytest.raises(PolicyConfigurationError, match="native Rust extension"):
        Policy.from_files(TRANSFER, policy_schema=SCHEMA, backend="dogwood")


def test_invalid_policy_and_schema_are_schema_errors():
    source = "permit (principal, action, resource);"
    with pytest.raises(PolicySchemaError):
        Policy(
            PolicyBundle.from_source("garbage", policy_schema=SCHEMA.read_text()),
            backend="dogwood",
        )
    with pytest.raises(PolicySchemaError):
        Policy(
            PolicyBundle.from_source(source, policy_schema="garbage"),
            backend="dogwood",
        )


def test_provider_scripts_are_rejected_by_native_backend():
    bundle = PolicyBundle.from_source(
        "permit (principal, action, resource);",
        policy_schema=SCHEMA.read_text(),
        extras={"providers.json": "{}"},
    )
    with pytest.raises(PolicyConfigurationError, match="providers.json"):
        Policy(bundle, backend="dogwood")


def test_backend_constructor_rejects_bad_entity_types():
    with pytest.raises(PolicyConfigurationError, match="entity type names"):
        DogwoodBackend(principal_type="")
    with pytest.raises(PolicyConfigurationError, match="entity type names"):
        DogwoodBackend(resource_type='Agent::"Resource"')


def test_direct_session_observe_and_close_are_noops():
    backend = DogwoodBackend()
    bundle = PolicyBundle.from_files(TRANSFER, policy_schema=SCHEMA, event_schema=EVENT)
    scope = PolicyScope("s", 'Agent::OAuthUser::"alice"', 'Agent::Gateway::"trading"')
    session = cast(DogwoodSession, backend.open(bundle, scope))
    event = PolicyEvent(
        kind="response",
        tool="transfer",
        operation_id="op",
        scope=scope,
        timestamp=0,
    )
    assert session.observe(event) is None
    assert session.close() is None


def test_calls_from_several_threads_share_one_native_session():
    scope = PolicyScope("s", 'Agent::OAuthUser::"alice"', 'Agent::Gateway::"trading"')
    policy = transfer_policy(scope=scope)
    tool = policy.wrap(lambda amount: amount)
    errors: list[BaseException] = []

    def call() -> None:
        try:
            assert tool(20) == 20
        except BaseException as exc:  # noqa: BLE001 - observed by the test
            errors.append(exc)

    try:
        threads = [threading.Thread(target=call) for _ in range(2)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        assert errors == []
        # The cap is shared, so both worker calls hit one temporal history.
        with pytest.raises(PolicyDenied):
            tool(20)
    finally:
        policy.close()


def test_session_close_and_authorize_after_close_from_any_thread():
    backend = DogwoodBackend()
    bundle = PolicyBundle.from_files(TRANSFER, policy_schema=SCHEMA, event_schema=EVENT)
    scope = PolicyScope("s", 'Agent::OAuthUser::"alice"', 'Agent::Gateway::"trading"')
    session = cast(DogwoodSession, backend.open(bundle, scope))
    request = PolicyRequest(
        action="Agent::Action::Transfer",
        principal=scope.principal,
        resource=scope.resource,
        input={"amount": 20, "user": "alice"},
        scope=scope,
        tool="transfer",
        operation_id="op",
        timestamp=0,
    )
    assert session.authorize(request).allowed
    errors: list[BaseException] = []

    def close() -> None:
        try:
            session.close()
        except BaseException as exc:  # noqa: BLE001 - observed by the test
            errors.append(exc)

    thread = threading.Thread(target=close)
    thread.start()
    thread.join()
    assert errors == []
    with pytest.raises(PolicyBackendError, match="closed"):
        session.authorize(request)


def test_engine_error_from_the_owner_thread_fails_closed(
    monkeypatch: pytest.MonkeyPatch,
):
    dogwood = pytest.importorskip("dogwood")

    def fail(*_args: Any) -> str:
        raise RuntimeError("engine offline")

    monkeypatch.setattr(dogwood.native.NativeAuthorizer, "authorize_request", fail)
    backend = DogwoodBackend()
    bundle = PolicyBundle.from_files(TRANSFER, policy_schema=SCHEMA, event_schema=EVENT)
    scope = PolicyScope("s", 'Agent::OAuthUser::"alice"', 'Agent::Gateway::"trading"')
    session = cast(DogwoodSession, backend.open(bundle, scope))
    request = PolicyRequest(
        action="Agent::Action::Transfer",
        principal=scope.principal,
        resource=scope.resource,
        input={"amount": 20, "user": "alice"},
        scope=scope,
        tool="transfer",
        operation_id="op",
        timestamp=0,
    )
    try:
        with pytest.raises(PolicyBackendError, match="engine offline"):
            session.authorize(request)
    finally:
        session.close()


def test_unknown_decision_and_engine_error_fail_closed():
    bundle = PolicyBundle.from_files(TRANSFER, policy_schema=SCHEMA, event_schema=EVENT)
    backend = DogwoodBackend()
    scope = PolicyScope("s", 'Agent::OAuthUser::"alice"', 'Agent::Gateway::"trading"')
    session = cast(DogwoodSession, backend.open(bundle, scope))
    request = PolicyRequest(
        action="Agent::Action::Transfer",
        principal=scope.principal,
        resource=scope.resource,
        input={"amount": 20, "user": "alice"},
        scope=scope,
        tool="transfer",
        operation_id="op",
        timestamp=0,
    )

    class Unknown:
        def authorize_request(self, *args):
            return "Maybe"

    class Broken:
        def authorize_request(self, *args):
            raise RuntimeError("engine offline")

    session.authorizer = Unknown()
    with pytest.raises(PolicyBackendError, match="unknown decision"):
        session.authorize(request)
    session.authorizer = Broken()
    with pytest.raises(PolicyBackendError, match="engine offline"):
        session.authorize(request)


def test_builtin_and_factory_backend_paths():
    assert isinstance(load_backend("dogwood"), DogwoodBackend)
    assert isinstance(
        load_backend("dspy_agent_tools.policy.backends.dogwood:DogwoodBackend"),
        DogwoodBackend,
    )
    with pytest.raises(
        PolicyConfigurationError, match="cannot load policy backend factory"
    ):
        load_backend("missing.module:Factory")


def test_backend_options_are_passed_to_factory():
    backend = load_backend("dogwood", {"principal_type": "Agent::User"})
    assert cast(DogwoodBackend, backend).principal_type == "Agent::User"
    with pytest.raises(PolicyConfigurationError, match="backend_options"):
        load_backend(object(), {"x": 1})


def test_unknown_backend_and_entry_points(monkeypatch: pytest.MonkeyPatch):
    with pytest.raises(PolicyConfigurationError, match="unknown policy backend"):
        load_backend("nope")

    class Entry:
        name = "custom"

        def load(self):
            return lambda: types.SimpleNamespace(
                name="custom",
                capabilities=BackendCapabilities(),
                validate=lambda bundle: (),
                open=lambda bundle, scope: None,
            )

    monkeypatch.setattr(backend_module, "entry_points", lambda *, group: [Entry()])
    assert load_backend("custom").name == "custom"

    class Same(Entry):
        pass

    monkeypatch.setattr(
        backend_module, "entry_points", lambda *, group: [Entry(), Same()]
    )
    with pytest.raises(PolicyConfigurationError, match="multiple policy backends"):
        load_backend("custom")

    class Broken(Entry):
        def load(self):
            raise ImportError("broken")

    monkeypatch.setattr(backend_module, "entry_points", lambda *, group: [Broken()])
    with pytest.raises(PolicyConfigurationError, match="cannot load policy backend"):
        load_backend("custom")

    monkeypatch.setattr(backend_module, "entry_points", lambda *, group: [Entry()])
    monkeypatch.setattr(Entry, "load", lambda self: 42)
    with pytest.raises(PolicyConfigurationError, match="callable factory"):
        load_backend("custom")


def test_check_backend_reports_missing_surface():
    with pytest.raises(PolicyConfigurationError, match="missing"):
        backend_base.check_backend(types.SimpleNamespace(name="x"))
    with pytest.raises(PolicyConfigurationError, match="name must be"):
        backend_base.check_backend(
            types.SimpleNamespace(
                name="",
                capabilities=BackendCapabilities(),
                validate=lambda bundle: (),
                open=lambda bundle, scope: None,
            )
        )


def test_validation_failure_result_is_schema_error(monkeypatch: pytest.MonkeyPatch):
    dogwood = pytest.importorskip("dogwood")
    monkeypatch.setattr(
        dogwood.native,
        "validate_policy",
        lambda *args: {"passed": False, "errors": ["bad rule"]},
    )
    with pytest.raises(PolicySchemaError, match="bad rule"):
        Policy.from_files(TRANSFER, policy_schema=SCHEMA, backend="dogwood")


def test_validation_warnings_are_exposed(monkeypatch: pytest.MonkeyPatch):
    dogwood = pytest.importorskip("dogwood")
    monkeypatch.setattr(
        dogwood.native,
        "validate_policy",
        lambda *args: {"passed": True, "warnings": ["careful"]},
    )
    policy = Policy.from_files(TRANSFER, policy_schema=SCHEMA, backend="dogwood")
    assert policy.describe()["warnings"] == ["careful"]


def test_authorizer_open_failure_is_backend_error(monkeypatch: pytest.MonkeyPatch):
    dogwood = pytest.importorskip("dogwood")
    monkeypatch.setattr(
        dogwood.native,
        "NativeAuthorizer",
        lambda *args: (_ for _ in ()).throw(RuntimeError("open failed")),
    )
    backend = DogwoodBackend()
    bundle = PolicyBundle.from_files(TRANSFER, policy_schema=SCHEMA, event_schema=EVENT)
    scope = PolicyScope("s", 'Agent::OAuthUser::"alice"', 'Agent::Gateway::"trading"')
    with pytest.raises(PolicyBackendError, match="open failed"):
        backend.open(bundle, scope)


def test_factory_options_errors_are_wrapped():
    with pytest.raises(PolicyConfigurationError, match="cannot construct"):
        load_backend("tests.policy.conftest:factory_raises", {"x": 1})
    with pytest.raises(PolicyConfigurationError, match="boom"):
        load_backend("tests.policy.conftest:factory_policy_error", {"x": 1})


def test_default_action_naming_is_backend_owned():
    policy = transfer_policy(action=None)

    def Transfer(amount: int) -> int:
        return amount

    tool = policy.wrap(Transfer)
    with policy.session(
        "s",
        principal='Agent::OAuthUser::"alice"',
        resource='Agent::Gateway::"trading"',
    ):
        assert tool(20) == 20


FLAT_SCHEMA = """entity User; entity Resource;
action "Transfer" appliesTo {
  principal: [User],
  resource: [Resource],
  context: {
    amount: Long
  }
};
"""
FLAT_TRANSFER = (
    'permit (principal, action == Action::"Transfer", resource) '
    "when { context.amount <= 40 };\n"
)


def flat_policy(**options: Any) -> Policy:
    options.setdefault("action", "Transfer")
    options.setdefault(
        "backend_options",
        {"principal_type": "User", "resource_type": "Resource"},
    )
    return Policy.from_source(FLAT_TRANSFER, policy_schema=FLAT_SCHEMA, **options)


def test_flat_context_is_projected_for_native_enforcement():
    calls: list[int] = []
    policy = flat_policy()

    def transfer(amount: int) -> int:
        calls.append(amount)
        return amount

    tool = policy.wrap(transfer)
    with policy.session("s", principal="u", resource="r"):
        assert tool(40) == 40
        with pytest.raises(PolicyDenied):
            tool(41)
    assert calls == [40]


def test_explicit_context_group_projects_flat_schema():
    policy = flat_policy(
        backend_options={
            "principal_type": "User",
            "resource_type": "Resource",
            "context_group": "input",
        }
    )
    tool = policy.wrap(lambda amount: amount)
    with policy.session("s", principal="u", resource="r"):
        with pytest.raises(PolicyDenied):
            tool(41)


def test_invalid_context_group_is_configuration_error():
    with pytest.raises(PolicyConfigurationError, match="Cedar identifier"):
        flat_policy(backend_options={"context_group": "not-a-group"})
