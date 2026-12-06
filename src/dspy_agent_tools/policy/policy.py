"""Public :class:`Policy` facade and the enforcement pipeline.

The wrapper binds exactly the arguments a tool will receive, resolves trusted
identity from a session, asks a backend for a decision, and only then executes
the original tool once. Backends own policy language semantics; this module
owns binding, mode, denial behavior, sessions, and audit.
"""

from __future__ import annotations

import contextlib
import copy
import dataclasses
import datetime as dt
import inspect
import math
import threading
import time
import uuid
from collections.abc import Callable, Generator, Iterator, Mapping, Sequence
from contextvars import ContextVar
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any, Literal, Self, cast

from .audit import AuditSink, JsonlAuditSink, NullAuditSink
from .backends import load_backend
from .bundle import PolicyBundle
from .exceptions import (
    PolicyAuditError,
    PolicyBackendError,
    PolicyConfigurationError,
    PolicyDenied,
    PolicyError,
    PolicySessionError,
)
from .models import (
    BackendDecision,
    PolicyDecision,
    PolicyEvent,
    PolicyRequest,
    PolicyScope,
)
from .session import PolicySession
from .tool import ToolPolicy, tool_name, wrap_target

__all__ = ["Policy"]

_MODE = ("enforce", "log_only")
_ON_DENIED = ("raise", "return")
_CURRENT: ContextVar[tuple[PolicySession, ...]] = ContextVar(
    "dspy_agent_tools_policy_sessions", default=()
)
_LAST_CHECKPOINT: ContextVar[dict[str, Any] | None] = ContextVar(
    "dspy_agent_tools_policy_checkpoint", default=None
)


@dataclass
class _SessionEntry:
    session: PolicySession
    references: int = 1


@dataclass(frozen=True)
class _Invocation:
    session: PolicySession
    spec: ToolPolicy
    request: PolicyRequest
    payload: Mapping[str, Any]
    timestamp: float
    checkpoint: dict[str, Any]


_LOCAL_SCOPE = PolicyScope("default", "local", "local")


def _load_bundle(
    bundle: PolicyBundle | None,
    *,
    directory: str | Path | None,
    files: Sequence[str | Path] | None,
    source: str | None,
    policy_schema: str | Path | None,
    event_schema: str | Path | None,
    require_manifest: bool,
) -> PolicyBundle:
    """Load exactly one policy source, or return the given bundle."""
    if sum(value is not None for value in (bundle, directory, files, source)) != 1:
        raise PolicyConfigurationError(
            "Policy requires exactly one of bundle, directory=, files=, or source="
        )
    if bundle is not None:
        return bundle
    if directory is not None:
        return PolicyBundle.from_directory(
            directory,
            policy_schema=policy_schema,
            event_schema=event_schema,
            require_manifest=require_manifest,
        )
    if files is not None:
        paths = (files,) if isinstance(files, (str, Path)) else tuple(files)
        if not paths:
            raise PolicyConfigurationError("files= must contain at least one path")
        if policy_schema is None:
            raise PolicyConfigurationError("files= requires policy_schema=")
        return PolicyBundle.from_files(
            *paths,
            policy_schema=policy_schema,
            event_schema=event_schema,
        )
    if source is None or policy_schema is None:
        raise PolicyConfigurationError("source= requires policy_schema=")
    return PolicyBundle.from_source(
        source,
        policy_schema=str(policy_schema),
        event_schema=None if event_schema is None else str(event_schema),
    )


def _factory_options(
    scope: PolicyScope | None, options: dict[str, Any]
) -> dict[str, Any]:
    """Install a default scope for the file/source constructors.

    The convenience constructors use the same local default scope as the
    direct ``Policy(...)`` constructor; callers that need per-call identity
    keep using ``policy.session(...)`` or pass ``default_scope=None`` to make
    the constructor fail closed.
    """
    if scope is not None and "default_scope" in options:
        raise PolicyConfigurationError("pass scope= or default_scope=, not both")
    if "default_scope" not in options:
        options["default_scope"] = scope or _LOCAL_SCOPE
    return options


class Policy:
    """Load policy files and enforce them before agent tools execute.

    The constructor accepts the policy source and tools directly::

        policy = Policy(
            directory="./policies",
            tools=[read_file, edit_file, delete_file],
        )
        agent = dspy.RLM("task -> answer", tools=policy)

    ``files=[...]`` and ``source=...`` (with ``policy_schema=...``) are the
    other source forms. Wrapped tools are available as ``policy.tools`` and
    through iteration, so the policy itself can be passed as ``tools=policy``.

    Trusted identity is optional on the constructor: ``session=`` accepts a
    session id, ``PolicyScope``, or ``PolicySession``. A passed
    ``PolicySession`` is pinned and reuses its backend state; this policy does
    not close it. ``session_principal=``, ``session_resource=``, and
    ``tenant_id=`` fill in a new scope; ``scope=`` and ``default_scope=`` accept
    the scope object directly.

    A ``Policy`` is reusable across sessions. The backend is validated once at
    construction; each trusted :meth:`session` opens an isolated stateful
    backend session. Wrapping is provider-neutral: swap ``backend=`` to change
    the engine without changing tool code.

    By default the constructor installs a local single-user scope, so calls work
    without a ``with`` block. Pass ``default_scope=None`` to require an explicit
    trusted session instead.
    """

    def __init__(
        self,
        bundle: PolicyBundle | None = None,
        *,
        directory: str | Path | None = None,
        files: Sequence[str | Path] | None = None,
        source: str | None = None,
        policy_schema: str | Path | None = None,
        event_schema: str | Path | None = None,
        require_manifest: bool = False,
        tools: Any = (),
        session: str | PolicyScope | PolicySession | None = None,
        session_id: str | None = None,
        session_principal: str | None = None,
        session_resource: str | None = None,
        tenant_id: str | None = None,
        scope: PolicyScope | None = None,
        backend: Any = "dogwood",
        backend_options: Mapping[str, Any] | None = None,
        mode: Literal["enforce", "log_only"] = "enforce",
        audit: AuditSink | str | Path | None = None,
        default_scope: PolicyScope | None = _LOCAL_SCOPE,
        action: str | Callable[[str], str] | None = None,
        actions: Mapping[str, str] | None = None,
        principal: str | Callable[[PolicyScope], str] | None = None,
        resource: str | Callable[[PolicyScope], str] | None = None,
        input: Callable[[str, Mapping[str, Any], PolicyScope], Mapping[str, Any]]
        | None = None,
        outcomes: Mapping[str, Callable[[Any], str]] | None = None,
        on_denied: Literal["raise", "return"] = "raise",
    ) -> None:
        if mode not in _MODE:
            raise PolicyConfigurationError(
                f"unknown mode {mode!r}: expected 'enforce' or 'log_only'"
            )
        if on_denied not in _ON_DENIED:
            raise PolicyConfigurationError(
                f"unknown on_denied {on_denied!r}: expected 'raise' or 'return'"
            )
        pinned_session: PolicySession | None = None
        if isinstance(session, PolicySession):
            if any(
                value is not None
                for value in (
                    session_id,
                    session_principal,
                    session_resource,
                    tenant_id,
                )
            ):
                raise PolicyConfigurationError(
                    "session=PolicySession cannot be combined with identity arguments"
                )
            if scope is not None:
                raise PolicyConfigurationError("pass session= or scope=, not both")
            pinned_session = session
            session = session.scope
        if isinstance(session, PolicyScope):
            if any(
                value is not None
                for value in (
                    session_id,
                    session_principal,
                    session_resource,
                    tenant_id,
                )
            ):
                raise PolicyConfigurationError(
                    "session=PolicyScope cannot be combined with identity arguments"
                )
            if scope is not None:
                raise PolicyConfigurationError("pass session= or scope=, not both")
            scope = session
            session = None
        if session is not None and not isinstance(session, str):
            raise PolicyConfigurationError(
                "session must be a session id or PolicyScope"
            )
        if session is not None and session_id is not None and session != session_id:
            raise PolicyConfigurationError("session= and session_id= disagree")
        if (
            session is not None
            or session_id is not None
            or session_principal is not None
            or session_resource is not None
            or tenant_id is not None
        ):
            if scope is not None:
                raise PolicyConfigurationError("pass session= or scope=, not both")
            if (
                session_principal is not None
                and isinstance(principal, str)
                and principal != session_principal
            ):
                raise PolicyConfigurationError(
                    "principal= and session_principal= disagree"
                )
            if (
                session_resource is not None
                and isinstance(resource, str)
                and resource != session_resource
            ):
                raise PolicyConfigurationError(
                    "resource= and session_resource= disagree"
                )
            scope = PolicyScope(
                session if isinstance(session, str) else (session_id or "default"),
                session_principal
                or (principal if isinstance(principal, str) else "local"),
                session_resource
                or (resource if isinstance(resource, str) else "local"),
                tenant_id,
            )
        if scope is not None:
            if default_scope is not _LOCAL_SCOPE:
                raise PolicyConfigurationError(
                    "pass scope= or default_scope=, not both"
                )
            default_scope = scope
        if default_scope is not None and not isinstance(default_scope, PolicyScope):
            raise PolicyConfigurationError("default_scope must be a PolicyScope")
        bundle = _load_bundle(
            bundle,
            directory=directory,
            files=files,
            source=source,
            policy_schema=policy_schema,
            event_schema=event_schema,
            require_manifest=require_manifest,
        )
        if not isinstance(bundle, PolicyBundle):
            raise PolicyConfigurationError("Policy requires a PolicyBundle")

        self.bundle = bundle
        self.mode = mode
        self._backend = load_backend(backend, dict(backend_options or {}))
        self._audit = _sink(audit)
        self._default_scope = default_scope
        self._action = action
        self._actions = dict(actions or {})
        self._principal = principal
        self._resource = resource
        self._input = input
        self._outcomes = dict(outcomes or {})
        self._on_denied = on_denied
        try:
            self._warnings = tuple(self._backend.validate(bundle))
        except PolicyError:
            raise
        except Exception as exc:
            raise PolicyConfigurationError(
                f"policy backend {self._backend.name!r} rejected the bundle: {exc}"
            ) from exc
        self._sessions: dict[tuple[str, str, str, str], _SessionEntry] = {}
        self._lock = threading.RLock()
        self._closed = False
        self._pinned_session = pinned_session
        wrapped_tools = self.wrap(tools) if tools is not None else ()
        self._tools = (
            wrapped_tools
            if isinstance(wrapped_tools, (list, tuple))
            else (wrapped_tools,)
        )

    # Wrapped tool collection ----------------------------------------------

    @property
    def tools(self) -> Any:
        """Tools wrapped by this policy, if ``tools=`` was supplied."""
        return self._tools

    def __iter__(self) -> Iterator[Any]:
        return iter(self._tools)

    def __len__(self) -> int:
        return len(self._tools)

    def __getitem__(self, index: int | slice) -> Any:
        return self._tools[index]

    # Construction ---------------------------------------------------------

    @classmethod
    def from_directory(
        cls,
        directory: str | Path,
        *,
        policy_schema: str | Path | None = None,
        event_schema: str | Path | None = None,
        require_manifest: bool = False,
        scope: PolicyScope | None = None,
        **options: Any,
    ) -> Policy:
        """Load every ``.dw`` file directly under *directory*.

        Without ``scope=`` or ``default_scope=``, the policy uses a local
        single-user scope so calls work without a ``with`` block. Pass a
        trusted ``scope=PolicyScope(...)`` (or use ``policy.session``) for
        production integrations.
        """
        bundle = PolicyBundle.from_directory(
            directory,
            policy_schema=policy_schema,
            event_schema=event_schema,
            require_manifest=require_manifest,
        )
        return cls(bundle, **_factory_options(scope, options))

    @classmethod
    def from_files(
        cls,
        *sources: str | Path,
        policy_schema: str | Path,
        event_schema: str | Path | None = None,
        scope: PolicyScope | None = None,
        **options: Any,
    ) -> Policy:
        """Load explicitly selected policy files as one policy set."""
        bundle = PolicyBundle.from_files(
            *sources,
            policy_schema=policy_schema,
            event_schema=event_schema,
        )
        return cls(bundle, **_factory_options(scope, options))

    @classmethod
    def from_source(
        cls,
        source: str,
        *,
        policy_schema: str,
        event_schema: str | None = None,
        scope: PolicyScope | None = None,
        **options: Any,
    ) -> Policy:
        """Build an in-memory policy, mainly for tests and generated policy."""
        bundle = PolicyBundle.from_source(
            source,
            policy_schema=policy_schema,
            event_schema=event_schema,
        )
        return cls(bundle, **_factory_options(scope, options))

    # Sessions -------------------------------------------------------------

    @contextlib.contextmanager
    def session(
        self,
        session_id: str,
        *,
        principal: str,
        resource: str | None = None,
        tenant_id: str | None = None,
    ) -> Generator[PolicySession]:
        """Open a trusted scope; the same identity reuses backend history.

        Re-entering an identical scope increments a reference count and restores
        the previous scope on exit. ``resource`` defaults to
        ``default_scope.resource``; otherwise it is required so the wrapper
        never authorizes an implicit resource.
        """
        self._ensure_open()
        if resource is None:
            if self._default_scope is None:
                raise PolicyConfigurationError(
                    "policy.session() requires resource= unless default_scope "
                    "was configured"
                )
            resource = self._default_scope.resource
        try:
            scope = PolicyScope(
                session_id=session_id,
                principal=principal,
                resource=resource,
                tenant_id=tenant_id,
            )
        except ValueError as exc:
            raise PolicyConfigurationError(str(exc)) from exc
        session = self._acquire(scope)
        token = _CURRENT.set((*_CURRENT.get(), session))
        try:
            yield session
        finally:
            _CURRENT.reset(token)
            self._release(session)

    def open_session(
        self,
        session_id: str,
        *,
        principal: str,
        resource: str | None = None,
        tenant_id: str | None = None,
    ) -> PolicySession:
        """Open a session that stays open until ``close_session``/``release``.

        Unlike :meth:`session`, this returns immediately and does not use a
        ``with`` block. The returned session may be passed to several
        ``Policy(..., session=session)`` instances; the owner policy remains
        responsible for closing it.
        """
        self._ensure_open()
        if resource is None:
            if self._default_scope is None:
                raise PolicyConfigurationError(
                    "policy.open_session() requires resource= unless "
                    "default_scope was configured"
                )
            resource = self._default_scope.resource
        try:
            scope = PolicyScope(
                session_id=session_id,
                principal=principal,
                resource=resource,
                tenant_id=tenant_id,
            )
        except ValueError as exc:
            raise PolicyConfigurationError(str(exc)) from exc
        return self._acquire(scope)

    def close_session(self, session: PolicySession) -> None:
        """Release a session opened by :meth:`open_session`."""
        if not isinstance(session, PolicySession):
            raise PolicyConfigurationError("close_session requires a PolicySession")
        if session.policy is not self:
            raise PolicyConfigurationError("session belongs to a different Policy")
        self._release(session)

    def _acquire(self, scope: PolicyScope) -> PolicySession:
        key = scope.key()
        with self._lock:
            entry = self._sessions.get(key)
            if entry is not None:
                entry.references += 1
                return entry.session
            try:
                backend_session = self._backend.open(self.bundle, scope)
            except PolicyError:
                raise
            except Exception as exc:
                raise PolicyBackendError(
                    f"cannot open policy session {scope.session_id!r}: {exc}"
                ) from exc
            session = PolicySession(self, scope, backend_session)
            self._sessions[key] = _SessionEntry(session)
        try:
            self._session_event("session.open", session)
        except PolicyError:
            with self._lock:
                self._sessions.pop(key, None)
            session.close()
            raise
        return session

    def _release(self, session: PolicySession) -> None:
        key = session.scope.key()
        with self._lock:
            entry = self._sessions.get(key)
            if entry is None or entry.session is not session:
                return
            entry.references -= 1
            if entry.references > 0:
                return
            del self._sessions[key]
        self._session_event_after("session.close", session)
        session.close()

    def _default_session(self) -> PolicySession:
        scope = self._default_scope
        assert scope is not None
        with self._lock:
            entry = self._sessions.get(scope.key())
            if entry is not None:
                return entry.session
        return self._acquire(scope)

    def _require_session(self) -> PolicySession:
        self._ensure_open()
        for session in reversed(_CURRENT.get()):
            if session.policy is self:
                session.ensure_healthy()
                return session
        if self._pinned_session is not None:
            self._pinned_session.ensure_healthy()
            return self._pinned_session
        if self._default_scope is not None:
            session = self._default_session()
            session.ensure_healthy()
            return session
        raise PolicySessionError(
            "tool call is not inside policy.session(...) and this Policy has no "
            "default_scope; trusted identity must be supplied by application code"
        )

    # Wrapping -------------------------------------------------------------

    def wrap(
        self,
        tools: Any,
        *,
        name: str | None = None,
        action: str | Callable[[str], str] | None = None,
        input: Callable[[str, Mapping[str, Any], PolicyScope], Mapping[str, Any]]
        | None = None,
        resource: str | Callable[[PolicyScope], str] | None = None,
        outcome: Callable[[Any], str] | None = None,
        on_denied: Literal["raise", "return"] | None = None,
    ) -> Any:
        """Protect one tool, a collection, or a :class:`Toolbox`.

        Lists and iterables return a list of protected tools. A ``Toolbox`` is
        rebuilt with the same mode and names, wrapping each catalog leaf rather
        than the discovery facade.
        """
        self._ensure_open()
        if _is_mcp_tools(tools):
            return self._wrap_mcp(
                tools,
                name=name,
                action=action,
                input=input,
                resource=resource,
                outcome=outcome,
                on_denied=on_denied,
            )
        if _is_toolbox(tools):
            from ..toolbox.toolbox import Toolbox

            return Toolbox(tools, mode=tools.mode, policy=self)
        if _is_tool(tools) or callable(tools):
            return self._wrap_one(
                tools,
                name=name,
                action=action,
                input=input,
                resource=resource,
                outcome=outcome,
                on_denied=on_denied,
            )
        if isinstance(tools, (str, bytes)):
            raise TypeError("Policy.wrap() does not accept strings")
        try:
            items = list(tools)
        except TypeError as exc:
            raise TypeError(
                "Policy.wrap() takes functions, dspy.Tool objects, Toolboxes, "
                f"or iterables of them; got {type(tools).__name__}"
            ) from exc
        if name is not None and len(items) != 1:
            raise PolicyConfigurationError("name= applies to a single tool only")
        return [
            self._wrap_one(
                item,
                name=name if len(items) == 1 else None,
                action=action,
                input=input,
                resource=resource,
                outcome=outcome,
                on_denied=on_denied,
            )
            for item in items
        ]

    def _wrap_mcp(
        self,
        tools: Any,
        *,
        name: str | None,
        action: str | Callable[[str], str] | None,
        input: Callable[[str, Mapping[str, Any], PolicyScope], Mapping[str, Any]]
        | None,
        resource: str | Callable[[PolicyScope], str] | None,
        outcome: Callable[[Any], str] | None,
        on_denied: Literal["raise", "return"] | None,
    ) -> Any:
        """Wrap MCP tools while retaining the live server session and catalog."""
        from ..toolbox.catalog import CatalogEntry

        entries = tuple(getattr(tools, "entries", ()))
        if len(entries) != len(tools):
            if name is not None and len(tools) != 1:
                raise PolicyConfigurationError("name= applies to a single tool only")
            wrapped = [
                self._wrap_one(
                    tool,
                    name=name if len(tools) == 1 else None,
                    action=action,
                    input=input,
                    resource=resource,
                    outcome=outcome,
                    on_denied=on_denied,
                )
                for tool in tools
            ]
            return tools.clone(wrapped, ())
        if name is not None and len(entries) != 1:
            raise PolicyConfigurationError("name= applies to a single tool only")
        wrapped_entries = []
        for entry in entries:
            exposed = name or entry.name
            wrapped_entries.append(
                CatalogEntry(
                    name=exposed,
                    description=entry.description,
                    schema=entry.schema,
                    tool=self._wrap_one(
                        entry.tool,
                        name=exposed,
                        action=action,
                        input=input,
                        resource=resource,
                        outcome=outcome,
                        on_denied=on_denied,
                    ),
                )
            )
        return tools.clone(
            [entry.tool for entry in wrapped_entries], tuple(wrapped_entries)
        )

    def _wrap_one(
        self,
        target: Any,
        *,
        name: str | None,
        action: str | Callable[[str], str] | None,
        input: Callable[[str, Mapping[str, Any], PolicyScope], Mapping[str, Any]]
        | None,
        resource: str | Callable[[PolicyScope], str] | None,
        outcome: Callable[[Any], str] | None,
        on_denied: Literal["raise", "return"] | None,
    ) -> Any:
        exposed = name or tool_name(target)
        spec = ToolPolicy(
            name=exposed,
            action=self._action_for(exposed, action),
            input=input or self._input or _default_input,
            resource=_resource_resolver(
                resource if resource is not None else self._resource
            ),
            outcome=outcome or self._outcomes.get(exposed),
            on_denied=on_denied or self._on_denied,
        )
        return wrap_target(target, self, spec)

    def _action_for(
        self,
        name: str,
        override: str | Callable[[str], str] | None,
    ) -> str:
        value: Any = override
        if value is None:
            value = self._actions.get(name, self._action)
        if value is None:
            resolver = getattr(self._backend, "default_action", None)
            return resolver(name) if callable(resolver) else name
        if callable(value):
            value = value(name)
        elif isinstance(value, str):
            if "{tool}" in value:
                try:
                    value = value.format(tool=name)
                except (IndexError, KeyError, ValueError) as exc:
                    raise PolicyConfigurationError(
                        f"invalid action template for tool {name!r}: {exc}"
                    ) from exc
        else:
            raise PolicyConfigurationError(
                "action must be a string, a '{tool}' template, or a callable"
            )
        if not isinstance(value, str) or not value.strip():
            raise PolicyConfigurationError(f"empty action for tool {name!r}")
        return value

    # Invocation -----------------------------------------------------------

    def _invoke_sync(
        self,
        spec: ToolPolicy,
        payload: Mapping[str, Any],
        call: Callable[[], Any],
    ) -> Any:
        session = self._require_session()
        _LAST_CHECKPOINT.set(None)
        with session.serialized():
            session.ensure_healthy()
            invocation = self._prepare(session, spec, payload)
            self._request_event("tool.request", invocation)
            decision = self._decide(session, invocation)
            invocation.checkpoint["decision"] = decision.to_dict()
            self._decision_event(invocation, decision)
            if decision.denied:
                result = self._denied(invocation, decision)
                _LAST_CHECKPOINT.set(invocation.checkpoint)
                return result
            try:
                result = call()
            except BaseException as exc:
                self._error_event(invocation, exc)
                raise
            if inspect.isawaitable(result):
                if inspect.iscoroutine(result):
                    result.close()
                error = PolicyConfigurationError(
                    f"tool {spec.name!r} is asynchronous but was called through "
                    "its synchronous path; use acall() or an async agent"
                )
                self._error_event(invocation, error)
                raise error
            self._success_event(invocation, result)
            _LAST_CHECKPOINT.set(invocation.checkpoint)
            return result

    async def _invoke_async(
        self,
        spec: ToolPolicy,
        payload: Mapping[str, Any],
        call: Callable[[], Any],
    ) -> Any:
        session = self._require_session()
        _LAST_CHECKPOINT.set(None)
        async with session.serialized_async():
            session.ensure_healthy()
            invocation = self._prepare(session, spec, payload)
            self._request_event("tool.request", invocation)
            decision = await self._decide_async(session, invocation)
            invocation.checkpoint["decision"] = decision.to_dict()
            self._decision_event(invocation, decision)
            if decision.denied:
                result = self._denied(invocation, decision)
                _LAST_CHECKPOINT.set(invocation.checkpoint)
                return result
            try:
                result = call()
                if inspect.isawaitable(result):
                    result = await result
            except BaseException as exc:
                self._error_event(invocation, exc)
                raise
            self._success_event(invocation, result)
            _LAST_CHECKPOINT.set(invocation.checkpoint)
            return result

    def _prepare(
        self,
        session: PolicySession,
        spec: ToolPolicy,
        payload: Mapping[str, Any],
    ) -> _Invocation:
        bound = _canonical_mapping(payload, "tool arguments")
        mapped = spec.input(spec.name, bound, session.scope)
        if not isinstance(mapped, Mapping):
            raise PolicyConfigurationError(
                f"input mapper for {spec.name!r} must return a mapping, got "
                f"{type(mapped).__name__}"
            )
        policy_input = _canonical_mapping(mapped, "policy input")
        action = spec.action
        resource = spec.resource(session.scope)
        if not isinstance(resource, str) or not resource.strip():
            raise PolicyConfigurationError(
                f"resource resolver for {spec.name!r} returned an empty value"
            )
        principal = self._principal_value(session.scope)
        now = time.time()
        request = PolicyRequest(
            action=action,
            principal=principal,
            resource=resource,
            input=policy_input,
            scope=session.scope,
            tool=spec.name,
            operation_id=uuid.uuid4().hex,
            timestamp=now,
            tenant_id=session.scope.tenant_id,
        )
        checkpoint = {
            "schema_version": 1,
            "backend": self._backend.name,
            "policy_hash": self.bundle.policy_hash,
            "mode": self.mode,
            "scope": dataclasses.asdict(session.scope),
            "request": {
                "action": request.action,
                "principal": request.principal,
                "resource": request.resource,
                "input": policy_input,
                "tool": request.tool,
                "operation_id": request.operation_id,
                "timestamp": request.timestamp,
                "tenant_id": request.tenant_id,
            },
            "decision": None,
            "events": [],
        }
        return _Invocation(
            session=session,
            spec=spec,
            request=request,
            payload=policy_input,
            timestamp=now,
            checkpoint=checkpoint,
        )

    def _principal_value(self, scope: PolicyScope) -> str:
        value: Any = scope.principal
        if self._principal is not None:
            value = (
                self._principal(scope) if callable(self._principal) else self._principal
            )
        if not isinstance(value, str) or not value.strip():
            raise PolicyConfigurationError("principal resolver returned an empty value")
        return value

    def _decide(
        self, session: PolicySession, invocation: _Invocation
    ) -> PolicyDecision:
        try:
            raw = session.backend.authorize(invocation.request)
        except PolicyError:
            raise
        except Exception as exc:
            raise PolicyBackendError(
                f"policy backend failed for {invocation.spec.name!r}: {exc}"
            ) from exc
        return self._effective(raw, invocation.spec.name)

    async def _decide_async(
        self, session: PolicySession, invocation: _Invocation
    ) -> PolicyDecision:
        authorize_async = getattr(session.backend, "authorize_async", None)
        if authorize_async is None:
            return self._decide(session, invocation)
        try:
            raw = await authorize_async(invocation.request)
        except PolicyError:
            raise
        except Exception as exc:
            raise PolicyBackendError(
                f"policy backend failed for {invocation.spec.name!r}: {exc}"
            ) from exc
        return self._effective(raw, invocation.spec.name)

    def _effective(self, raw: Any, tool: str) -> PolicyDecision:
        if not isinstance(raw, BackendDecision):
            raise PolicyBackendError(
                f"policy backend returned {type(raw).__name__} for {tool!r}; "
                "expected BackendDecision"
            )
        would_have_denied = self.mode == "log_only" and not raw.allowed
        return PolicyDecision(
            allowed=raw.allowed or would_have_denied,
            policy_hash=self.bundle.policy_hash,
            mode=self.mode,
            decision=raw.decision or ("Allow" if raw.allowed else "Deny"),
            reasons=tuple(str(item) for item in raw.reasons),
            diagnostics=tuple(str(item) for item in raw.diagnostics),
            would_have_denied=would_have_denied,
            policy_allowed=raw.allowed,
        )

    def _denied(self, invocation: _Invocation, decision: PolicyDecision) -> Any:
        denied = PolicyDenied(invocation.spec.name, decision)
        if invocation.spec.on_denied == "return":
            return denied.to_dict()
        raise denied

    # Durable helpers ------------------------------------------------------

    def _checkpoint(self) -> dict[str, Any] | None:
        """Return the last completed policy operation for a durable checkpoint."""
        checkpoint = _LAST_CHECKPOINT.get()
        return copy.deepcopy(checkpoint) if checkpoint is not None else None

    def _restore_checkpoint(self, metadata: Mapping[str, Any]) -> None:
        """Replay a checkpointed request into a fresh backend session.

        Durable steps restore their output without re-running the tool body.
        The backend session is process-local, so the wrapper replays the exact
        recorded request (and any observed outcome events) in order, verifies
        that the backend still reaches the recorded decision, and fails closed
        on any policy, mode, backend, or scope mismatch.
        """
        if not isinstance(metadata, Mapping):
            raise PolicyBackendError("policy checkpoint is not a mapping")
        if metadata.get("schema_version") != 1:
            raise PolicyBackendError(
                f"unsupported policy checkpoint version: "
                f"{metadata.get('schema_version')!r}"
            )
        session = self._require_session()
        if not self._backend.capabilities.replayable:
            raise PolicyBackendError(
                f"policy backend {self._backend.name!r} does not support "
                "durable request replay; fail closed instead of losing history"
            )
        if metadata.get("backend") != self._backend.name:
            raise PolicyBackendError(
                "policy checkpoint backend does not match the active backend"
            )
        if metadata.get("policy_hash") != self.bundle.policy_hash:
            raise PolicyBackendError(
                "policy checkpoint hash does not match the loaded policy bundle"
            )
        if metadata.get("mode") != self.mode:
            raise PolicyBackendError(
                "policy checkpoint mode does not match the active enforcement mode"
            )
        recorded_scope = metadata.get("scope")
        if not isinstance(recorded_scope, Mapping) or dict(
            recorded_scope
        ) != dataclasses.asdict(session.scope):
            raise PolicyBackendError(
                "policy checkpoint scope does not match the active session"
            )
        request_data = metadata.get("request")
        decision_data = metadata.get("decision")
        if not isinstance(request_data, Mapping) or not isinstance(
            decision_data, Mapping
        ):
            raise PolicyBackendError(
                "policy checkpoint is missing its request or decision"
            )
        request = PolicyRequest(
            action=str(request_data["action"]),
            principal=str(request_data["principal"]),
            resource=str(request_data["resource"]),
            input=_canonical_mapping(request_data["input"], "checkpoint input"),
            scope=session.scope,
            tool=str(request_data["tool"]),
            operation_id=str(request_data["operation_id"]),
            timestamp=float(request_data["timestamp"]),
            tenant_id=request_data.get("tenant_id"),
        )
        with session.serialized():
            try:
                raw = session.backend.authorize(request)
            except PolicyError:
                raise
            except Exception as exc:
                raise PolicyBackendError(
                    f"policy replay failed for {request.tool!r}: {exc}"
                ) from exc
            if not isinstance(raw, BackendDecision):
                raise PolicyBackendError(
                    f"policy backend returned {type(raw).__name__} during replay"
                )
            recorded_allowed = decision_data.get("policy_allowed")
            if recorded_allowed is None:
                recorded_allowed = decision_data.get("allowed")
            if raw.allowed != recorded_allowed:
                raise PolicyBackendError(
                    f"policy replay diverged for {request.tool!r}: recorded "
                    f"{recorded_allowed!r}, backend returned {raw.allowed!r}"
                )
            recorded_decision = decision_data.get("decision")
            if (
                recorded_decision is not None
                and raw.decision is not None
                and raw.decision != recorded_decision
            ):
                raise PolicyBackendError(
                    f"policy replay decision changed for {request.tool!r}: "
                    f"{recorded_decision!r} != {raw.decision!r}"
                )
            for event_data in metadata.get("events") or ():
                if not self._backend.capabilities.observes_outcomes:
                    raise PolicyBackendError(
                        "policy checkpoint contains events the backend cannot replay"
                    )
                if not isinstance(event_data, Mapping):
                    raise PolicyBackendError("policy checkpoint event is not a mapping")
                session.backend.observe(
                    PolicyEvent(
                        kind=str(event_data["kind"]),
                        tool=str(event_data["tool"]),
                        operation_id=str(event_data["operation_id"]),
                        scope=session.scope,
                        timestamp=float(event_data["timestamp"]),
                        input=_canonical_mapping(
                            event_data.get("input") or {}, "checkpoint event input"
                        ),
                        output=event_data.get("output"),
                        error=event_data.get("error"),
                        outcome=str(event_data.get("outcome", "unknown")),
                        tenant_id=event_data.get("tenant_id"),
                    )
                )
        record = self._base_event("policy.replay", session)
        record.update(
            {
                "tool": request.tool,
                "operation_id": request.operation_id,
                "call_id": request.operation_id,
                "action": request.action,
                "decision": raw.decision,
                "effective_action": "allowed" if raw.allowed else "blocked",
                "replayed": True,
            }
        )
        self._emit(record)

    def observe_event(
        self,
        kind: str,
        *,
        tool: str = "",
        operation_id: str | None = None,
        outcome: str = "unknown",
        **fields: Any,
    ) -> None:
        """Submit trusted host evidence, such as a resolved approval.

        This is a host-only method; it is never exposed as an agent tool. The
        backend must advertise ``capabilities.observes_events``. Dogwood's
        native binding does not accept arbitrary events, so it raises rather
        than silently dropping approval evidence.
        """
        if not self._backend.capabilities.observes_events:
            raise PolicyConfigurationError(
                f"policy backend {self._backend.name!r} cannot observe trusted "
                "events; use a backend that supports approval evidence"
            )
        session = self._require_session()
        payload = _canonical_mapping(fields, "policy event")
        with session.serialized():
            event = PolicyEvent(
                kind=kind,
                tool=tool,
                operation_id=operation_id or uuid.uuid4().hex,
                scope=session.scope,
                timestamp=time.time(),
                input=payload,
                outcome=outcome,
                tenant_id=session.scope.tenant_id,
            )
            try:
                session.backend.observe(event)
            except PolicyError:
                raise
            except Exception as exc:
                raise PolicyBackendError(
                    f"policy backend could not record {kind!r}: {exc}"
                ) from exc
        record = self._base_event("policy.event", session)
        record.update(
            {
                "kind": kind,
                "tool": tool,
                "operation_id": event.operation_id,
                "outcome": outcome,
            }
        )
        self._emit(record)

    def require_human(
        self,
        tool: Any,
        *,
        when: Any = None,
        message: str | None = None,
        timeout: float = 86_400,
        **options: Any,
    ) -> Any:
        """Compose ``Human(policy.wrap(tool))`` in the safe order.

        Approval happens first; the policy then authorizes the exact call that
        will execute. For backends with ``observes_events``, trusted approval
        evidence can be submitted with :meth:`observe_event` before the tool
        call. The resulting tool keeps the ``Human`` marker so Durable waits at
        the workflow body instead of checkpointing the approval wait.
        """
        from ..durable.human import Human

        return Human(
            self.wrap(tool, **options),
            when=when,
            message=message,
            timeout=timeout,
        )

    @property
    def default_scope(self) -> PolicyScope | None:
        """Return the configured single-user development scope, if any."""
        return self._default_scope

    @property
    def capabilities(self) -> Any:
        """Return the active backend's capability record."""
        return self._backend.capabilities

    def _success_event(self, invocation: _Invocation, result: Any) -> None:
        outcome = "success"
        if invocation.spec.outcome is not None:
            try:
                mapped = invocation.spec.outcome(result)
            except Exception as exc:  # noqa: BLE001 - mapper failure is non-fatal
                outcome = "unknown"
                self._emit_after(
                    "outcome.mapping_error",
                    invocation,
                    error=f"{type(exc).__name__}: {exc}",
                )
            else:
                outcome = (
                    mapped if mapped in {"success", "failure", "unknown"} else "unknown"
                )
        self._emit_after(
            "tool.response",
            invocation,
            outcome=outcome,
            output_keys=_keys(result),
        )
        self._observe_after(
            invocation,
            kind="response",
            outcome=outcome,
            output=_jsonable_or_none(result),
        )

    def _error_event(self, invocation: _Invocation, exc: BaseException) -> None:
        message = f"{type(exc).__name__}: {exc}"
        self._emit_after("tool.error", invocation, error=message)
        self._observe_after(
            invocation,
            kind="error",
            outcome="failure",
            error=message,
        )

    def _observe_after(
        self,
        invocation: _Invocation,
        *,
        kind: str,
        outcome: str,
        output: Any = None,
        error: str | None = None,
    ) -> None:
        if not self._backend.capabilities.observes_outcomes:
            return
        event = PolicyEvent(
            kind=kind,
            tool=invocation.spec.name,
            operation_id=invocation.request.operation_id,
            scope=invocation.session.scope,
            timestamp=time.time(),
            input=invocation.payload,
            output=output,
            error=error,
            outcome=outcome,
            tenant_id=invocation.session.scope.tenant_id,
        )
        try:
            invocation.session.backend.observe(event)
        except Exception as exc:  # noqa: BLE001 - outcome is already executed
            invocation.session.mark_unhealthy(
                f"backend could not record {kind} evidence: {exc}"
            )
            return
        invocation.checkpoint["events"].append(
            {
                "kind": kind,
                "tool": event.tool,
                "operation_id": event.operation_id,
                "timestamp": event.timestamp,
                "input": dict(event.input),
                "output": event.output,
                "error": event.error,
                "outcome": event.outcome,
                "tenant_id": event.tenant_id,
            }
        )

    # Audit ----------------------------------------------------------------

    def _base_event(self, event: str, session: PolicySession) -> dict[str, Any]:
        scope = session.scope
        return {
            "schema_version": 1,
            "event_id": uuid.uuid4().hex,
            "event": event,
            "timestamp": _utc_now(),
            "sequence": session.next_sequence(),
            "policy_hash": self.bundle.policy_hash,
            "mode": self.mode,
            "session_id": scope.session_id,
            "principal_id": scope.principal,
            "resource_id": scope.resource,
            "tenant_id": scope.tenant_id,
            "backend": self._backend.name,
        }

    def _emit(self, event: dict[str, Any]) -> None:
        try:
            self._audit.emit(event)
        except Exception as exc:
            raise PolicyAuditError(
                f"cannot write audit event {event.get('event')!r}: {exc}"
            ) from exc

    def _emit_after(self, event: str, invocation: _Invocation, **fields: Any) -> None:
        record = self._base_event(event, invocation.session)
        record.update(
            {
                "tool": invocation.spec.name,
                "operation_id": invocation.request.operation_id,
                "call_id": invocation.request.operation_id,
            }
        )
        record.update(fields)
        try:
            self._emit(record)
        except PolicyAuditError as exc:
            invocation.session.mark_unhealthy(str(exc))

    def _session_event(self, event: str, session: PolicySession) -> None:
        self._emit(self._base_event(event, session))

    def _session_event_after(self, event: str, session: PolicySession) -> None:
        try:
            self._session_event(event, session)
        except PolicyAuditError as exc:
            session.mark_unhealthy(str(exc))

    def _request_event(self, event: str, invocation: _Invocation) -> None:
        record = self._base_event(event, invocation.session)
        record.update(
            {
                "tool": invocation.spec.name,
                "operation_id": invocation.request.operation_id,
                "call_id": invocation.request.operation_id,
                "action": invocation.request.action,
                "input_keys": sorted(invocation.payload),
            }
        )
        self._emit(record)

    def _decision_event(
        self, invocation: _Invocation, decision: PolicyDecision
    ) -> None:
        record = self._base_event("policy.decision", invocation.session)
        record.update(
            {
                "tool": invocation.spec.name,
                "operation_id": invocation.request.operation_id,
                "call_id": invocation.request.operation_id,
                "action": invocation.request.action,
                "decision": decision.decision,
                "effective_action": (
                    "would_have_denied"
                    if decision.would_have_denied
                    else ("blocked" if decision.denied else "allowed")
                ),
                "reasons": list(decision.reasons),
                "diagnostics": list(decision.diagnostics),
            }
        )
        self._emit(record)

    # Introspection and lifecycle -----------------------------------------

    def describe(self) -> dict[str, Any]:
        """Report actual loaded state, not inferred directory contents."""
        return {
            "mode": self.mode,
            "policy_hash": self.bundle.policy_hash,
            "files": list(self.bundle.files),
            "policies": [name for name, _ in self.bundle.policies],
            "policy_ids": list(self.bundle.policy_ids),
            "backend": self._backend.name,
            "capabilities": dataclasses.asdict(self._backend.capabilities),
            "warnings": list(self._warnings),
            "manifest": bool(self.bundle.manifest),
            "default_scope": (
                dataclasses.asdict(self._default_scope)
                if self._default_scope is not None
                else None
            ),
        }

    def status(self) -> dict[str, Any]:
        """Report open sessions, reference counts, and health."""
        with self._lock:
            sessions = [
                {
                    "session_id": entry.session.scope.session_id,
                    "principal": entry.session.scope.principal,
                    "resource": entry.session.scope.resource,
                    "tenant_id": entry.session.scope.tenant_id,
                    "references": entry.references,
                    "unhealthy": entry.session.unhealthy,
                }
                for entry in self._sessions.values()
            ]
        return {"closed": self._closed, "sessions": sessions}

    def close(self) -> None:
        """Close every session opened by this policy.

        A borrowed ``PolicySession`` passed to the constructor is not closed;
        its owner remains responsible for its lifecycle.
        """
        with self._lock:
            if self._closed:
                return
            self._closed = True
            entries = [entry.session for entry in self._sessions.values()]
            self._sessions.clear()
        first: PolicyError | None = None
        for session in entries:
            self._session_event_after("session.close", session)
            try:
                session.close()
            except PolicyError as exc:
                first = first or exc
        if first is not None:
            raise first

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def _ensure_open(self) -> None:
        if self._closed:
            raise PolicySessionError("Policy is closed")


def _sink(audit: AuditSink | str | Path | None) -> AuditSink:
    if audit is None:
        return NullAuditSink()
    if isinstance(audit, (str, Path)):
        return JsonlAuditSink(audit)
    if not callable(getattr(audit, "emit", None)):
        raise PolicyConfigurationError("audit must be a path or an object with emit()")
    return audit


def _default_input(
    name: str, payload: Mapping[str, Any], scope: PolicyScope
) -> Mapping[str, Any]:
    del name, scope
    return payload


def _resource_resolver(
    value: str | Callable[[PolicyScope], str] | None,
) -> Callable[[PolicyScope], str]:
    if value is None:
        return lambda scope: scope.resource
    if callable(value):
        return cast(Callable[[PolicyScope], str], value)
    if isinstance(value, str) and value.strip():
        return lambda scope: value
    raise PolicyConfigurationError("resource must be a non-empty string or callable")


def _canonical_mapping(value: Mapping[str, Any], where: str) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise PolicyConfigurationError(f"{where} must be a mapping")
    result: dict[str, Any] = {}
    for key, item in value.items():
        if not isinstance(key, str):
            raise PolicyConfigurationError(f"{where} keys must be strings")
        result[key] = _jsonable(item, f"{where}.{key}")
    return result


def _jsonable(value: Any, where: str) -> Any:
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise PolicyConfigurationError(f"{where} is not a finite number")
        return value
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, Enum):
        return _jsonable(value.value, where)
    if isinstance(value, (dt.datetime, dt.date, dt.time)):
        return value.isoformat()
    if isinstance(value, uuid.UUID):
        return str(value)
    if isinstance(value, Mapping):
        return {
            str(key): _jsonable(item, f"{where}.{key}") for key, item in value.items()
        }
    if isinstance(value, (list, tuple, set, frozenset)):
        return [_jsonable(item, f"{where}[]") for item in value]
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return {
            field.name: _jsonable(getattr(value, field.name), f"{where}.{field.name}")
            for field in dataclasses.fields(value)
        }
    raise PolicyConfigurationError(
        f"{where} contains unsupported {type(value).__name__}; pass a policy "
        "input mapper that returns JSON-safe values"
    )


def _jsonable_or_none(value: Any) -> Any:
    try:
        return _jsonable(value, "tool output")
    except PolicyConfigurationError:
        return None


def _keys(value: Any) -> list[str] | None:
    if isinstance(value, Mapping):
        return sorted(str(key) for key in value)
    return None


def _utc_now() -> str:
    return (
        dt.datetime.now(dt.UTC)
        .isoformat(timespec="milliseconds")
        .replace("+00:00", "Z")
    )


def _is_tool(value: Any) -> bool:
    try:
        from dspy import Tool
    except ImportError:  # pragma: no cover - depends on the environment
        return False
    return isinstance(value, Tool)


def _is_toolbox(value: Any) -> bool:
    from ..toolbox.toolbox import Toolbox

    return isinstance(value, Toolbox)


def _is_mcp_tools(value: Any) -> bool:
    try:
        from ..mcp.tools import MCPTools
    except ImportError:  # pragma: no cover - depends on the environment
        return False
    return isinstance(value, MCPTools)
