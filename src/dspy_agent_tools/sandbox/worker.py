"""Guest worker protocol and call transport."""

from __future__ import annotations

import asyncio
import logging
import pickle  # nosec  # sandbox protocol payloads
from typing import Any
from uuid import uuid4

from .constants import _WORKER_READY_TIMEOUT
from .errors import SandboxError, SandboxToolError

logger = logging.getLogger(__name__)

_WORKER = r"""
import asyncio
import inspect
import os
import pickle
import sys
import time
import traceback

if (
    os.environ.get("DSPY_AGENT_TOOLS_ISOLATE_NETWORK") == "1"
    and sys.platform.startswith("linux")
):
    if not hasattr(os, "unshare"):
        raise SystemExit("network isolation requires os.unshare")
    os.unshare(os.CLONE_NEWNET)
    import fcntl
    import socket
    import struct

    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    request = struct.pack("16sH", b"lo", 0)
    flags = struct.unpack("16sH", fcntl.ioctl(sock, 0x8913, request))[1]
    fcntl.ioctl(sock, 0x8914, struct.pack("16sH", b"lo", flags | 0x1))
    sock.close()

root = sys.argv[1]
for path in reversed(sys.argv[2:]):
    sys.path.insert(0, path)
try:
    import cloudpickle
except ImportError:  # pragma: no cover - the wrapper ships it
    cloudpickle = pickle

os.makedirs(root, exist_ok=True)
with open(os.path.join(root, ".ready"), "wb"):
    pass

cache = {}
while True:
    try:
        names = os.listdir(root)
    except OSError:
        names = []
    for name in names:
        if not name.endswith(".request.pkl"):
            continue
        path = os.path.join(root, name)
        request_id = name[: -len(".request.pkl")]
        try:
            with open(path, "rb") as stream:
                key, func, kwargs = cloudpickle.load(stream)
            if key == "__register__":
                for tool_name, tool_func in func:
                    cache[tool_name] = tool_func
                value = None
            else:
                if func is not None:
                    cache[key] = func
                value = cache[key](**kwargs)
                if inspect.isawaitable(value):
                    value = asyncio.run(value)
            payload = {"ok": True, "value": value}
        except BaseException as exc:
            payload = {
                "ok": False,
                "error": f"{type(exc).__name__}: {exc}",
                "traceback": traceback.format_exc(),
            }
        response = os.path.join(root, request_id + ".response.pkl")
        temporary = response + ".tmp"
        try:
            with open(temporary, "wb") as stream:
                cloudpickle.dump(payload, stream)
        except BaseException:
            with open(temporary, "wb") as stream:
                pickle.dump(
                    {
                        "ok": False,
                        "error": "tool result is not serializable",
                        "traceback": traceback.format_exc(),
                    },
                    stream,
                )
        os.replace(temporary, response)
        try:
            os.remove(path)
        except OSError:
            pass
    time.sleep(0.005)
"""


class WorkerMixin:
    """Run tool calls through a persistent guest worker."""

    async def _wait_worker_ready(self: Any, handle: Any) -> None:
        loop = asyncio.get_running_loop()
        deadline = loop.time() + _WORKER_READY_TIMEOUT
        ready = f"{self._worker_root}/.ready"
        while loop.time() < deadline:
            try:
                await handle.fs.read(ready)
                return
            except Exception:  # noqa: BLE001 - not written yet
                await asyncio.sleep(0.05)
        raise SandboxError(
            "Sandbox worker did not start"
            + self._worker_logs_suffix(await self._worker_logs())
        )

    async def _register_tools(self: Any, handle: Any) -> None:
        """Register all tool callables in one payload.

        Pickling every tool in one operation preserves shared objects such as a
        ``BrowserSession`` captured by several tool closures. Registering each
        tool separately would give every call its own session.
        """
        entries = [
            (name, func)
            for name, func in self._originals.items()
            if name not in self._host_tools
        ]
        if not entries:
            self._sent_tools = set()
            return
        try:
            import cloudpickle

            payload = cloudpickle.dumps(("__register__", entries, {}))
        except Exception as exc:  # noqa: BLE001 - fall back to per-call pickling
            logger.debug("Could not register tools up front: %s", exc)
            return
        token = uuid4().hex
        request_path = f"{self._worker_root}/{token}.request.pkl"
        response_path = f"{self._worker_root}/{token}.response.pkl"
        temporary = request_path + ".tmp"
        try:
            await handle.fs.write(temporary, payload)
            await handle.fs.rename(temporary, request_path)
            raw = await self._wait_response(handle, response_path, "__register__")
        except Exception as exc:  # noqa: BLE001 - per-call registration remains
            logger.debug("Could not register tools in the worker: %s", exc)
            return
        finally:
            await _discard(handle, request_path)
            await _discard(handle, response_path)
        try:
            result = pickle.loads(raw)  # nosec  # trusted worker protocol
        except Exception as exc:  # noqa: BLE001 - retry lazily on first call
            logger.debug("Could not read the registration response: %s", exc)
            return
        if not result.get("ok"):
            logger.debug("Worker rejected tool registration: %s", result.get("error"))
            return
        self._sent_tools = {name for name, _ in entries}

    async def _worker_logs(self: Any) -> str:
        try:
            entries = await self._worker_job.logs(tail=20)
        except Exception:  # noqa: BLE001 - diagnostics are best-effort
            return ""
        return "\n".join(
            entry.data.decode(errors="replace")
            for entry in entries
            if getattr(entry, "data", b"")
        ).strip()

    @staticmethod
    def _worker_logs_suffix(logs: str) -> str:
        return f":\n{logs}" if logs else ""

    async def _wait_response(
        self: Any, handle: Any, response_path: str, name: str
    ) -> bytes:
        loop = asyncio.get_running_loop()
        started = loop.time()
        last_check = 0.0
        while True:
            raw = await _read_optional(handle, response_path)
            if raw is not None:
                return raw
            now = loop.time()
            if self._timeout and now - started > self._timeout:
                raise SandboxError(
                    f"{name} timed out after {self._timeout}s in the sandbox"
                )
            if self._worker_job is not None and now - last_check >= 0.5:
                last_check = now
                try:
                    info = await self._worker_job.inspect()
                except Exception:  # noqa: BLE001 - inspect is diagnostic
                    info = None
                state = getattr(info, "state", None)
                state = getattr(state, "value", state)
                if state in {"exited", "failed", "lost"}:
                    logs = await self._worker_logs()
                    raise SandboxError(
                        f"Sandbox worker stopped while running {name}"
                        + self._worker_logs_suffix(logs)
                    )
            await asyncio.sleep(0.01)

    async def _invoke(self: Any, func: Any, kwargs: dict[str, Any], name: str) -> Any:
        try:
            import cloudpickle
        except ImportError as exc:  # pragma: no cover - environment specific
            raise ImportError(
                "dspy_agent_tools.Sandbox requires cloudpickle. "
                "Install it with: uv add 'dspy-agent-tools[sandbox]'"
            ) from exc

        handle = await self._ensure_handle()
        await self._prepare(handle)
        if self._rewrite_paths:
            kwargs = {
                key: self._rewrite(value) if isinstance(value, str) else value
                for key, value in kwargs.items()
            }

        token = uuid4().hex
        request_path = f"{self._worker_root}/{token}.request.pkl"
        response_path = f"{self._worker_root}/{token}.response.pkl"
        sent = name in self._sent_tools
        try:
            payload = cloudpickle.dumps((name, None if sent else func, kwargs))
        except Exception as exc:
            raise SandboxError(
                f"{name} could not be serialized for the sandbox"
            ) from exc

        temporary = request_path + ".tmp"
        try:
            await handle.fs.write(temporary, payload)
            await handle.fs.rename(temporary, request_path)
            try:
                raw = await self._wait_response(handle, response_path, name)
            finally:
                await _discard(handle, request_path)
                await _discard(handle, response_path)
            self._sent_tools.add(name)
        except SandboxError:
            raise
        except Exception as exc:
            raise SandboxError(f"{name} failed in the sandbox: {exc}") from exc

        try:
            result = pickle.loads(raw)  # nosec  # trusted worker protocol
        except Exception as exc:
            raise SandboxError(f"{name} returned an unreadable result") from exc
        if not result.get("ok"):
            raise SandboxToolError(
                name,
                str(result.get("error", "unknown error")),
                str(result.get("traceback", "")),
            )
        return result.get("value")


async def _read_optional(handle: Any, path: str) -> bytes | None:
    try:
        return await handle.fs.read(path)
    except Exception:  # noqa: BLE001 - the worker has not answered yet
        return None


async def _discard(handle: Any, path: str) -> None:
    try:
        await handle.fs.remove(path)
    except Exception:  # noqa: BLE001 - cleanup is best-effort
        return
