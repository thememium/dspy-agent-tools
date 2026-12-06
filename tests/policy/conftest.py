"""Shared fakes for policy tests."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import pytest

from dspy_agent_tools.policy import (
    BackendCapabilities,
    BackendDecision,
    Policy,
    PolicyBundle,
    PolicyEvent,
    PolicyRequest,
    PolicyScope,
)

SOURCE = "permit (principal, action, resource);"
SCHEMA = "namespace Agent { entity Principal; entity Resource; }"


def make_bundle(source: str = SOURCE, schema: str = SCHEMA) -> PolicyBundle:
    return PolicyBundle.from_source(source, policy_schema=schema)


class FakeSession:
    def __init__(
        self,
        decide: Callable[[PolicyRequest], BackendDecision] | None = None,
        *,
        capabilities: BackendCapabilities | None = None,
    ) -> None:
        self.decide = decide or (lambda request: BackendDecision(True, "Allow"))
        self.requests: list[PolicyRequest] = []
        self.events: list[PolicyEvent] = []
        self.closed = False
        self.close_error: Exception | None = None
        self.observe_error: Exception | None = None
        self.capabilities = capabilities or BackendCapabilities(
            observes_outcomes=True, replayable=True
        )

    def authorize(self, request: PolicyRequest) -> BackendDecision:
        self.requests.append(request)
        return self.decide(request)

    def observe(self, event: PolicyEvent) -> None:
        if self.observe_error is not None:
            raise self.observe_error
        self.events.append(event)

    def close(self) -> None:
        if self.close_error is not None:
            raise self.close_error
        self.closed = True


class FakeBackend:
    name = "fake"
    capabilities = BackendCapabilities(observes_outcomes=True, replayable=True)

    def __init__(
        self,
        decide: Callable[[PolicyRequest], BackendDecision] | None = None,
        *,
        capabilities: BackendCapabilities | None = None,
    ) -> None:
        self.decide = decide
        self.capabilities = capabilities or BackendCapabilities(
            observes_outcomes=True, replayable=True
        )
        self.sessions: list[FakeSession] = []
        self.validated: list[PolicyBundle] = []
        self.warnings: tuple[str, ...] = ()
        self.validate_error: Exception | None = None
        self.open_error: Exception | None = None

    def validate(self, bundle: PolicyBundle) -> tuple[str, ...]:
        self.validated.append(bundle)
        if self.validate_error is not None:
            raise self.validate_error
        return self.warnings

    def open(self, bundle: PolicyBundle, scope: PolicyScope) -> FakeSession:
        if self.open_error is not None:
            raise self.open_error
        session = FakeSession(self.decide, capabilities=self.capabilities)
        self.sessions.append(session)
        return session


@pytest.fixture
def backend() -> FakeBackend:
    return FakeBackend()


def make_policy(backend: Any | None = None, **options: Any) -> Policy:
    return Policy(make_bundle(), backend=backend or FakeBackend(), **options)


def factory_raises(**kwargs: Any) -> None:
    raise ValueError("boom")


def factory_policy_error(**kwargs: Any) -> None:
    from dspy_agent_tools.policy import PolicyConfigurationError

    raise PolicyConfigurationError("boom")
