"""One trusted authorization session and its execution serializer.

Backends are stateful. A spending cap that depends on earlier completed calls
cannot be decided by a lock around ``authorize`` alone; the wrapper therefore
serializes authorize, execute, and outcome per session. Nested protected calls
in the same execution context are re-entrant; mixing sync and async contexts
concurrently is rejected instead of risking a deadlock.
"""

from __future__ import annotations

import asyncio
import threading
import weakref
from collections.abc import AsyncGenerator, Generator
from contextlib import asynccontextmanager, contextmanager
from typing import TYPE_CHECKING, Any, Self

from .exceptions import PolicyBackendError, PolicySessionError
from .models import PolicyScope

if TYPE_CHECKING:
    from .backends.base import BackendSession


def _current_task() -> Any:
    try:
        return asyncio.current_task()
    except RuntimeError:
        return None


class PolicySession:
    """A backend session plus the ordered boundary around each tool call."""

    def __init__(
        self,
        policy: Any,
        scope: PolicyScope,
        backend_session: BackendSession,
    ) -> None:
        self.policy = policy
        self.scope = scope
        self.backend = backend_session
        self.unhealthy = False
        self.last_audit_error: str | None = None
        self._closed = False
        self._state_lock = threading.Lock()
        self._sync_lock = threading.RLock()
        self._sync_depth = 0
        self._sync_thread: int | None = None
        self._async_locks: weakref.WeakKeyDictionary[Any, asyncio.Lock] = (
            weakref.WeakKeyDictionary()
        )
        self._async_owner: Any = None
        self._async_depth = 0
        self._sequence = 0

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def next_sequence(self) -> int:
        """Return the next ordered audit sequence number for this session."""
        with self._state_lock:
            self._sequence += 1
            return self._sequence

    def mark_unhealthy(self, reason: str) -> None:
        """Stop future calls after post-execution evidence was lost."""
        self.unhealthy = True
        self.last_audit_error = reason

    def ensure_healthy(self) -> None:
        """Raise if this session is closed or lost outcome evidence."""
        if self._closed:
            raise PolicySessionError(
                f"policy session {self.scope.session_id!r} is closed"
            )
        if self.unhealthy:
            raise PolicySessionError(
                f"policy session {self.scope.session_id!r} is unhealthy: "
                f"{self.last_audit_error or 'outcome evidence was lost'}"
            )

    @contextmanager
    def serialized(self) -> Generator[None]:
        """Serialize one sync authorize/execute/observe sequence."""
        self.ensure_healthy()
        tid = threading.get_ident()
        with self._state_lock:
            if self._async_depth and self._async_owner is not _current_task():
                raise PolicySessionError(
                    "cannot start a sync policy call while an async call holds "
                    "the same session"
                )
        self._sync_lock.acquire()
        try:
            with self._state_lock:
                if (  # pragma: no cover - defensive re-check after acquiring
                    self._async_depth and self._async_owner is not _current_task()
                ):
                    raise PolicySessionError(
                        "cannot start a sync policy call while an async call "
                        "holds the same session"
                    )
                self._sync_depth += 1
                self._sync_thread = tid
            try:
                yield
            finally:
                with self._state_lock:
                    self._sync_depth -= 1
                    if self._sync_depth == 0:
                        self._sync_thread = None
        finally:
            self._sync_lock.release()

    @asynccontextmanager
    async def serialized_async(self) -> AsyncGenerator[None]:
        """Serialize one async authorize/execute/observe sequence."""
        self.ensure_healthy()
        task = asyncio.current_task()
        tid = threading.get_ident()
        with self._state_lock:
            if self._sync_depth and self._sync_thread != tid:
                raise PolicySessionError(
                    "cannot start an async policy call while a sync call holds "
                    "the same session"
                )
            lock = self._async_locks.get(asyncio.get_running_loop())
            if lock is None:
                lock = asyncio.Lock()
                self._async_locks[asyncio.get_running_loop()] = lock
            owner = self._async_owner
        if owner is task:
            self._async_depth += 1
            try:
                yield
            finally:
                self._async_depth -= 1
            return
        await lock.acquire()
        try:
            with self._state_lock:
                if (  # pragma: no cover - defensive re-check after acquiring
                    self._sync_depth and self._sync_thread != tid
                ):
                    raise PolicySessionError(
                        "cannot start an async policy call while a sync call "
                        "holds the same session"
                    )
                self._async_owner = task
                self._async_depth = 1
            try:
                yield
            finally:
                with self._state_lock:
                    self._async_owner = None
                    self._async_depth = 0
        finally:
            lock.release()

    def release(self) -> None:
        """Release this session from the policy that opened it."""
        policy = self.policy
        close_session = getattr(policy, "close_session", None)
        if callable(close_session):
            close_session(self)
        else:  # pragma: no cover - defensive for custom PolicySession owners
            self.close()

    def close(self) -> None:
        """Close the backend session once."""
        with self._state_lock:
            if self._closed:
                return
            self._closed = True
        try:
            self.backend.close()
        except Exception as exc:
            raise PolicyBackendError(
                f"cannot close policy session {self.scope.session_id!r}: {exc}"
            ) from exc
