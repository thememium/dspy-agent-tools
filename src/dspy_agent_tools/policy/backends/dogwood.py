"""Dogwood backend using the optional ``dogwood-py`` native binding.

The native authorizer is stateful: every ``authorize_request`` appends a
request event to that session's history, which is what temporal policies
observe. It does not accept response or error events, so
``capabilities.observes_outcomes`` is false. Dogwood policies in this mode must
encode completion in request fields (the upstream shopping example uses
``status``) or wait for a backend that can record outcomes.

The binding's ``NativeAuthorizer`` is an unsendable PyO3 class: calling it, or
dropping it, on any thread but its creator panics. Tool calls arrive on
arbitrary threads (agent workers, ``asyncio.to_thread``), and garbage
collection can run anywhere, so each authorizer is created on and served by a
dedicated owner thread.
"""

from __future__ import annotations

import queue
import re
import threading
import weakref
from collections.abc import Callable
from typing import Any

from ..bundle import PolicyBundle
from ..exceptions import (
    PolicyBackendError,
    PolicyConfigurationError,
    PolicySchemaError,
)
from ..models import (
    BackendCapabilities,
    BackendDecision,
    PolicyEvent,
    PolicyRequest,
    PolicyScope,
)
from .base import BackendSession
from .context import runtime_bundle

_QUOTED_ACTION = re.compile(r'^(.*::)"([^"]*)"$')


def _detach_traceback(exc: BaseException) -> None:
    """Cut references that would keep owner-thread frames alive.

    A traceback crossing to the calling thread can outlive the owner thread,
    and its frames keep the native authorizer reachable from whichever thread
    eventually releases the exception. Dropping the traceback chain here keeps
    the object's release on its owner.
    """
    seen: set[int] = set()
    current: BaseException | None = exc
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        current.__traceback__ = None
        following = current.__cause__ or current.__context__
        current.__cause__ = None
        current.__context__ = None
        current = following


class _AuthorizerThread:
    """A queue-backed owner for one unsendable native authorizer.

    ``factory`` runs on the new thread, so the object it returns is created,
    used, and released there. Jobs run in submission order; per-session
    serialization is the caller's responsibility.
    """

    def __init__(self, factory: Callable[[], Any]) -> None:
        self._jobs: queue.SimpleQueue[Any] = queue.SimpleQueue()
        self._lock = threading.Lock()
        self._closed = False
        self._error: BaseException | None = None
        self._ready = threading.Event()
        self._thread = threading.Thread(
            target=self._serve,
            args=(factory,),
            name="dogwood-authorizer",
            daemon=True,
        )
        self._thread.start()
        self._ready.wait()
        error, self._error = self._error, None
        if error is not None:
            self._closed = True
            self._thread.join()
            raise error

    def call(self, callback: Callable[[Any], Any]) -> Any:
        """Run ``callback(authorizer)`` on the owner thread and return its result."""
        done = threading.Event()
        outcome: list[Any] = []
        with self._lock:
            if self._closed:
                raise RuntimeError("dogwood authorizer is closed")
            self._jobs.put((callback, outcome, done))
        done.wait()
        succeeded, value = outcome[0]
        if succeeded:
            return value
        raise value

    def stop(self) -> None:
        """Ask the owner thread to release the authorizer without waiting."""
        with self._lock:
            if not self._closed:
                self._closed = True
                self._jobs.put(None)

    def close(self) -> None:
        """Release the authorizer on its owner thread and wait for the exit."""
        self.stop()
        self._thread.join()

    def _serve(self, factory: Callable[[], Any]) -> None:
        try:
            authorizer = factory()
        except BaseException as exc:  # noqa: BLE001 - re-raised to the caller
            _detach_traceback(exc)
            self._error = exc
            return
        finally:
            self._ready.set()
        while True:
            job = self._jobs.get()
            if job is None:
                return
            callback, outcome, done = job
            try:
                outcome.append((True, callback(authorizer)))
            except BaseException as exc:  # noqa: BLE001 - re-raised to the caller
                # A traceback would keep this frame, and its native local,
                # alive after the owner thread exits; the object would then be
                # dropped by whichever thread releases the exception.
                _detach_traceback(exc)
                outcome.append((False, exc))
            finally:
                done.set()


class _AffineAuthorizer:
    """Handle for a native authorizer that may only run on its owner thread."""

    def __init__(self, factory: Callable[[], Any]) -> None:
        self._thread = _AuthorizerThread(factory)
        self._finalizer = weakref.finalize(self, self._thread.stop)

    def authorize_request(
        self,
        action: str,
        principal: str,
        resource: str,
        payload: dict[str, Any],
    ) -> str:
        return self._thread.call(
            lambda authorizer: authorizer.authorize_request(
                action, principal, resource, payload
            )
        )

    def close(self) -> None:
        self._finalizer.detach()
        self._thread.close()


class DogwoodBackend:
    """Validate and run Dogwood policy sets through ``dogwood.native``."""

    name = "dogwood"
    capabilities = BackendCapabilities(
        observes_outcomes=False,
        observes_events=False,
        temporal=True,
        supports_providers=False,
        replayable=True,
        async_native=False,
    )

    def __init__(
        self,
        *,
        principal_type: str = "Agent::Principal",
        resource_type: str = "Agent::Resource",
        context_group: str = "auto",
    ) -> None:
        for value in (principal_type, resource_type):
            if not isinstance(value, str) or not value or '"' in value:
                raise PolicyConfigurationError(
                    "principal_type and resource_type must be unquoted Cedar "
                    "entity type names such as 'Agent::OAuthUser'"
                )
        self.principal_type = principal_type
        self.resource_type = resource_type
        self.context_group = context_group

    def default_action(self, tool: str) -> str:
        """Map a tool name to Cypher-free Cedar action syntax used at runtime."""
        return f"Agent::Action::{tool}"

    def validate(self, bundle: PolicyBundle) -> tuple[str, ...]:
        """Lower and validate the whole policy set once."""
        bundle = runtime_bundle(bundle, self.context_group)
        native = _native()
        names = {name for name, _ in bundle.extras}
        if "providers.json" in names:
            raise PolicyConfigurationError(
                "dogwood-py 0.0.12 does not execute provider scripts; remove "
                "providers.json or use a backend that models providers"
            )
        try:
            result = native.validate_policy(
                bundle.policy_source,
                bundle.policy_schema,
                bundle.event_schema,
            )
        except Exception as exc:
            raise PolicySchemaError(f"Dogwood policy validation failed: {exc}") from exc
        if not result.get("passed"):
            errors = result.get("errors") or ["validation failed"]
            raise PolicySchemaError(
                "Dogwood policy validation failed: " + "; ".join(map(str, errors))
            )
        return tuple(str(item) for item in result.get("warnings") or ())

    def open(self, bundle: PolicyBundle, scope: PolicyScope) -> BackendSession:
        """Create an isolated native authorizer for one trusted scope."""
        bundle = runtime_bundle(bundle, self.context_group)
        native = _native()
        try:
            authorizer = _AffineAuthorizer(
                lambda: native.NativeAuthorizer(
                    bundle.policy_source,
                    bundle.policy_schema,
                    bundle.event_schema,
                )
            )
        except Exception as exc:
            raise PolicyBackendError(
                f"cannot open Dogwood authorizer for session "
                f"{scope.session_id!r}: {exc}"
            ) from exc
        return DogwoodSession(self, authorizer, scope)


class DogwoodSession:
    """One native authorizer with request-only history."""

    def __init__(
        self, backend: DogwoodBackend, authorizer: Any, scope: PolicyScope
    ) -> None:
        self.backend = backend
        self.authorizer = authorizer
        self.scope = scope

    def authorize(self, request: PolicyRequest) -> BackendDecision:
        action = _runtime_action(request.action)
        principal = _entity(request.principal, self.backend.principal_type, "principal")
        resource = _entity(request.resource, self.backend.resource_type, "resource")
        try:
            decision = self.authorizer.authorize_request(
                action,
                principal,
                resource,
                dict(request.input),
            )
        except Exception as exc:
            raise PolicyBackendError(
                f"Dogwood authorization failed for {request.tool!r}: {exc}"
            ) from exc
        if decision not in {"Allow", "Deny"}:
            raise PolicyBackendError(
                f"Dogwood returned an unknown decision for {request.tool!r}: "
                f"{decision!r}"
            )
        return BackendDecision(
            allowed=decision == "Allow",
            decision=decision,
        )

    def observe(self, event: PolicyEvent) -> None:
        """Dogwood 0.0.12 has no public response/error event submission."""
        del event

    def close(self) -> None:
        """Release the native authorizer on its owner thread."""
        close = getattr(self.authorizer, "close", None)
        if callable(close):
            close()


def _native() -> Any:
    try:
        from dogwood import native
    except ImportError as exc:
        raise PolicyConfigurationError(
            "the Dogwood backend requires dogwood-py. Install it with: "
            "uv add 'dspy-agent-tools[policy]'"
        ) from exc
    if not native.available():
        raise PolicyConfigurationError(
            "dogwood-py is installed but its native Rust extension is not "
            "available on this platform; reinstall a supported wheel"
        )
    return native


def _runtime_action(action: str) -> str:
    """Dogwood's runtime API takes ``Agent::Action::Transfer``, not quoted."""
    match = _QUOTED_ACTION.fullmatch(action)
    return f"{match.group(1)}{match.group(2)}" if match else action


def _entity(value: str, entity_type: str, label: str) -> str:
    if "::" in value:
        return value
    if '"' in value:
        raise PolicyBackendError(
            f"{label} {value!r} is not a valid entity UID; pass a plain "
            f'identifier or a fully typed value like {entity_type}::"value"'
        )
    return f'{entity_type}::"{value}"'
