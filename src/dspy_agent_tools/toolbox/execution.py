"""Opt-in execution policies shared by eager tools and discovery dispatch."""

from __future__ import annotations

import asyncio
import copy
import inspect
import json
import math
import re
import time
from collections import OrderedDict, deque
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from contextvars import copy_context
from dataclasses import dataclass, field
from threading import RLock
from typing import Any
from uuid import uuid4

from ..utils.call import dual, unwrap_dual
from .catalog import CatalogEntry


@dataclass(frozen=True)
class ToolError:
    code: str
    message: str
    retryable: bool = False
    suggestion: str | None = None


@dataclass
class ToolResult:
    data: Any = None
    error: ToolError | None = None
    duration_ms: float = 0
    truncated: bool = False
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return self.error is None


@dataclass(frozen=True)
class Trace:
    name: str
    duration_ms: float
    error_code: str | None
    attempts: int
    cached: bool
    truncated: bool


def _error(exc: Exception) -> ToolError:
    if isinstance(exc, TimeoutError):
        return ToolError("TIMEOUT", str(exc) or "Tool deadline exceeded", True)
    if isinstance(exc, ConnectionError):
        return ToolError("CONNECTION_ERROR", str(exc), True)
    if isinstance(exc, FileNotFoundError):
        return ToolError(
            "NOT_FOUND", str(exc), suggestion="Check the path and try again."
        )
    if isinstance(exc, PermissionError):
        return ToolError("PERMISSION_DENIED", str(exc))
    if isinstance(exc, RuntimeError) and "changed since it was read" in str(exc):
        return ToolError(
            "STALE_SNAPSHOT", str(exc), suggestion="Read the file again before editing."
        )
    if isinstance(exc, (TypeError, ValueError)):
        return ToolError(
            "INVALID_ARGUMENT", str(exc), suggestion="Check the tool input schema."
        )
    return ToolError("TOOL_ERROR", str(exc))


def _normalize(entry: CatalogEntry, value: Any) -> ToolResult:
    if isinstance(value, ToolResult):
        return copy.copy(value)
    if (
        getattr(entry.tool.func, "__managed_tool__", False)
        and isinstance(value, dict)
        and isinstance(value.get("error"), dict)
        and "metadata" in value
    ):
        return ToolResult(data=value.get("data"), error=ToolError(**value["error"]))
    result = ToolResult(data=value)
    if (
        entry.spec.family == "browser"
        and isinstance(value, dict)
        and value.get("status") == "error"
    ):
        result.error = ToolError(
            "BROWSER_ERROR", str(value.get("error", "Browser operation failed"))
        )
    if entry.spec.family == "mcp":
        from ..mcp.adapter import _error_payload

        if _error_payload(value):
            result.error = ToolError("MCP_ERROR", "Server returned an error payload")
    if (
        entry.spec.family == "web"
        and isinstance(value, dict)
        and value.get("status") == "error"
    ):
        result.error = ToolError(
            "SEARCH_ERROR", str(value.get("error", "Search failed")), True
        )
    if entry.spec.family in ("shell", "commands") and isinstance(value, str):
        match = re.search(r"\[exit code (-?\d+)\]\n\([\d.]+s\)$", value)
        if match:
            result.metadata["exit_code"] = int(match[1])
            result.error = ToolError("NONZERO_EXIT", match[0].splitlines()[0])
        elif re.search(r"\[command timed out .*?\]\n\([\d.]+s\)$", value):
            result.error = ToolError("TIMEOUT", "Command timed out", True)
        elif value.startswith("[Error] "):
            result.error = ToolError("TOOL_ERROR", value.splitlines()[0])
    return result


def positive(value: float) -> None:
    if not math.isfinite(value) or value <= 0:
        raise ValueError("Expected a finite positive value")


class Execution:
    def __init__(self):
        self.timeout: float | None = None
        self.retries = 0
        self.cache_ttl: float | None = None
        self.approvals: dict[str, Callable[..., Any] | None] = {}
        self.traces: deque[Trace] = deque(maxlen=1000)
        self.tracing = False
        self.limit: int | None = None
        self._cache: OrderedDict[str, tuple[float, ToolResult]] = OrderedDict()
        self._artifacts: OrderedDict[str, str] = OrderedDict()
        self._lock = RLock()
        self._workers: ThreadPoolExecutor | None = None

    def close(self):
        with self._lock:
            self._cache.clear()
            self._artifacts.clear()
            if self._workers:
                self._workers.shutdown(wait=False, cancel_futures=True)
                self._workers = None

    def page(self, handle: str, offset: int = 0) -> dict[str, Any]:
        """Read a page of a truncated result using its handle and next offset."""
        if offset < 0:
            raise ValueError("offset must be nonnegative")
        with self._lock:
            text = self._artifacts[handle]
        stop = offset + (self.limit or len(text))
        return {
            "text": text[offset:stop],
            "next_offset": stop if stop < len(text) else None,
        }

    def _truncate(self, result: ToolResult):
        if self.limit is None:
            return
        text = (
            result.data
            if isinstance(result.data, str)
            else json.dumps(result.data, default=str, ensure_ascii=False)
        )
        if len(text) <= self.limit:
            return
        handle = uuid4().hex
        with self._lock:
            self._artifacts[handle] = text
            if len(self._artifacts) > 32:
                self._artifacts.popitem(last=False)
        result.data = text[: self.limit]
        result.truncated = True
        result.metadata.update(
            handle=handle, next_offset=self.limit, total_chars=len(text)
        )

    async def _invoke(self, entry: CatalogEntry, args: dict[str, Any]) -> Any:
        deadline = min(self.timeout or math.inf, entry.spec.timeout or math.inf)
        if math.isinf(deadline):
            if not inspect.iscoroutinefunction(entry.tool.func) and not hasattr(
                entry.tool.func, "__dspy_agent_tools_dual__"
            ):
                return await asyncio.to_thread(entry.tool, **args)
            return await entry.tool.acall(**args)
        async with asyncio.timeout(deadline):
            if inspect.iscoroutinefunction(unwrap_dual(entry.tool.func)):
                return await entry.tool.acall(**args)
            # A deadline stops waiting. Python cannot kill a running worker thread.
            with self._lock:
                if self._workers is None:
                    self._workers = ThreadPoolExecutor(max_workers=8)
                future = self._workers.submit(copy_context().run, entry.tool, **args)
            return await asyncio.wrap_future(future)

    async def _run(
        self, entry: CatalogEntry, args: dict[str, Any], meta: dict[str, Any]
    ) -> ToolResult:
        missing = set(entry.required) - args.keys()
        if missing:
            raise ValueError(f"Missing arguments: {', '.join(sorted(missing))}")
        if entry.name in self.approvals:
            check = self.approvals[entry.name]
            allowed = (
                await asyncio.to_thread(check, entry.name, copy.deepcopy(args))
                if check
                else False
            )
            if inspect.isawaitable(allowed):
                allowed = await allowed
            if allowed is not True:
                return ToolResult(
                    error=ToolError(
                        "APPROVAL_REQUIRED", f"Approval required for {entry.name}"
                    )
                )
        ttl = entry.spec.cache_ttl or self.cache_ttl
        key = None
        if entry.spec.read_only and ttl:
            try:
                key = json.dumps([entry.name, args], sort_keys=True, allow_nan=False)
            except (ValueError, TypeError):
                pass
            with self._lock:
                if key and key in self._cache:
                    expires, stored = self._cache[key]
                    if expires > time.monotonic():
                        meta["cached"] = True
                        return copy.deepcopy(stored)
                    del self._cache[key]
        retries = self.retries if entry.spec.read_only else 0
        while True:
            meta["attempts"] += 1
            try:
                result = _normalize(entry, await self._invoke(entry, args))
            except Exception as exc:  # noqa: BLE001 - public result boundary
                result = ToolResult(error=_error(exc))
            if (
                not result.error
                or not result.error.retryable
                or meta["attempts"] > retries
            ):
                break
            await asyncio.sleep(min(0.05 * 2 ** (meta["attempts"] - 1), 1.0))
        if result.ok and key and ttl:
            with self._lock:
                self._cache[key] = (time.monotonic() + ttl, copy.deepcopy(result))
                if len(self._cache) > 128:
                    self._cache.popitem(last=False)
        return result

    async def run(self, entry: CatalogEntry, args: dict[str, Any]) -> ToolResult:
        start = time.monotonic()
        meta = {"name": entry.name, "attempts": 0, "cached": False}
        try:
            result = await self._run(entry, args, meta)
            result.metadata = {**result.metadata, **meta}
            self._truncate(result)
        except Exception as exc:  # noqa: BLE001 - public result boundary
            result = ToolResult(error=_error(exc), metadata=meta)
        result.duration_ms = (time.monotonic() - start) * 1000
        if self.tracing:
            self.traces.append(
                Trace(
                    entry.name,
                    result.duration_ms,
                    result.error.code if result.error else None,
                    meta["attempts"],
                    meta["cached"],
                    result.truncated,
                )
            )
        return result

    def wrap(self, entry: CatalogEntry) -> CatalogEntry:
        @dual
        async def dispatch(**kwargs: Any) -> Any:
            result = await self.run(entry, kwargs)
            if result.error:
                return {
                    "error": vars(result.error),
                    "data": result.data,
                    "metadata": result.metadata,
                }
            if result.truncated:
                return {"data": result.data, "truncated": True, **result.metadata}
            return result.data

        if hasattr(entry.tool.func, "__durable_recover__"):
            vars(dispatch)["__durable_recover__"] = entry.tool.func.__durable_recover__
        vars(dispatch)["__managed_tool__"] = True
        vars(dispatch)["__tool_spec__"] = entry.spec
        vars(dispatch)["__tool_original_doc__"] = getattr(
            entry.tool.func, "__tool_original_doc__", entry.description
        )
        wrapped = copy.copy(entry.tool)
        wrapped.func = dispatch
        return CatalogEntry(entry.name, entry.description, entry.schema, wrapped)
