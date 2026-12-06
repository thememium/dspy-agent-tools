"""Execute a tool catalog inside a microsandbox microVM.

The wrapper keeps the host-side ``dspy.Tool`` definitions (name, description,
and JSON schema) but replaces every function with a proxy. A proxy serializes
the call with cloudpickle, writes it into the guest, runs the guest bootstrap
with the sandbox's Python interpreter, and reads the pickled result back.

The guest image therefore needs a working Python interpreter at ``python`` and
every dependency of the wrapped tools. The wrapper ships its own pure-Python
``cloudpickle`` into the guest, so the image needs no pip, network access, or
preinstalled cloudpickle. The host folder supplied as ``path`` is bind-mounted
at ``workspace`` and used as the working directory for every call.
"""

from __future__ import annotations

import asyncio
import io
import pickle
import posixpath
import zipfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, Self
from uuid import uuid4

from ..toolbox import Toolbox
from ..toolbox.toolbox import _collect_entries
from ..utils.dspy import load_tool, sync_tool_class

if TYPE_CHECKING:
    from dspy import Tool

_DEFAULT_IMAGE = "python:3.13"
_DEFAULT_WORKSPACE = "/workspace"
_DEFAULT_PYTHON = "python3"


@lru_cache(maxsize=1)
def _cloudpickle_archive() -> bytes:
    """Zip the host's pure-Python cloudpickle for the guest to import."""
    import cloudpickle

    root = Path(cloudpickle.__file__).parent
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(root.rglob("*.py")):
            archive.write(path, f"cloudpickle/{path.relative_to(root).as_posix()}")
    return buffer.getvalue()


# Runs inside the guest. argv[1] is the request pickle, argv[2] the response.
# The result envelope is a plain dict so stdlib pickle can always read it back.
_GUEST = r"""
import asyncio
import inspect
import pickle
import sys
import traceback

request_path, response_path = sys.argv[1], sys.argv[2]
if len(sys.argv) > 3:
    sys.path.insert(0, sys.argv[3])
try:
    import cloudpickle

    with open(request_path, "rb") as stream:
        func, args, kwargs = cloudpickle.load(stream)
    value = func(*args, **kwargs)
    if inspect.isawaitable(value):
        value = asyncio.run(value)
    payload = {"ok": True, "value": value}
except BaseException as exc:
    payload = {
        "ok": False,
        "error": f"{type(exc).__name__}: {exc}",
        "traceback": traceback.format_exc(),
    }

try:
    import cloudpickle

    with open(response_path, "wb") as stream:
        cloudpickle.dump(payload, stream)
except BaseException:
    with open(response_path, "wb") as stream:
        pickle.dump(
            {
                "ok": False,
                "error": "tool result is not serializable",
                "traceback": traceback.format_exc(),
            },
            stream,
        )
"""


class SandboxError(RuntimeError):
    """A call could not run inside the sandbox."""


class SandboxToolError(SandboxError):
    """The wrapped tool raised inside the sandbox."""

    def __init__(self, tool: str, error: str, remote_traceback: str) -> None:
        self.tool = tool
        self.error = error
        self.remote_traceback = remote_traceback
        remote = remote_traceback.strip()
        detail = f"{error}\n{remote}" if remote else error
        super().__init__(f"{tool} failed in the sandbox:\n{detail}")


@dataclass(frozen=True, slots=True)
class Mount:
    """One host folder bind-mounted into the sandbox.

    ``guest`` defaults to ``workspace/<host folder name>``. Relative host
    paths resolve against the current directory; ``~`` is expanded.
    """

    host: str
    guest: str | None = None
    readonly: bool = False


def _normalized_guest(path: str) -> str:
    normalized = posixpath.normpath(path)
    if not normalized.startswith("/"):
        raise ValueError(f"Sandbox mount destination must be absolute: {path!r}")
    return normalized


def _parse_mount(value: Any, workspace: str) -> Mount:
    if isinstance(value, Mount):
        mount = value
    elif isinstance(value, (str, Path)):
        mount = Mount(str(value))
    elif isinstance(value, (tuple, list)) and len(value) in (2, 3):
        mount = Mount(value[0], value[1], value[2] if len(value) == 3 else False)
    else:
        raise TypeError(
            "mounts entries must be Mount, a host path, or "
            f"(host, guest[, readonly]); got {type(value).__name__}"
        )
    host = Path(mount.host).expanduser().resolve()
    if not host.is_dir():
        raise ValueError(f"Sandbox mount source is not a directory: {host}")
    guest = mount.guest
    if guest is None:
        guest = posixpath.join(workspace, host.name)
    return Mount(str(host), _normalized_guest(str(guest)), bool(mount.readonly))


def _resolve_mounts(mounts: Sequence[Any], workspace: str) -> tuple[Mount, ...]:
    resolved: list[Mount] = []
    seen = {workspace}
    for value in mounts:
        mount = _parse_mount(value, workspace)
        if mount.guest in seen:
            raise ValueError(f"Duplicate sandbox mount destination: {mount.guest}")
        seen.add(mount.guest)
        resolved.append(mount)
    return tuple(resolved)


def _proxied(tool: Tool, name: str, invoke: Any) -> Tool:
    """Rebuild ``tool`` around ``invoke`` while keeping its public schema."""
    original = tool.func

    async def call(**kwargs: Any) -> Any:
        return await invoke(original, kwargs, name)

    Tool = sync_tool_class()
    args = tool.args if isinstance(tool.args, dict) else {}
    arg_types = tool.arg_types if isinstance(tool.arg_types, dict) else {}
    arg_desc = tool.arg_desc if isinstance(tool.arg_desc, dict) else None
    return Tool(
        func=call,
        name=name,
        desc=tool.desc,
        args=args,
        arg_types=arg_types,
        arg_desc=arg_desc,
    )


class Sandbox(Toolbox):
    """Run a tool catalog inside a microsandbox microVM.

    ``sandbox`` is either a live ``microsandbox.Sandbox`` handle or an OCI
    image reference (for example ``"python:3.13"``). With an image the
    wrapper creates the VM on the first tool call, mounts ``path`` at
    ``workspace`` (default ``/workspace``) plus every entry in ``mounts``,
    and stops and removes it from :meth:`aclose` / :meth:`close`. With a live
    handle the caller owns the VM and must have configured the same mounts.

    Tool calls run in the guest's Python interpreter. Install the optional
    extra on the host and keep the wrapped tools' dependencies in the guest
    image; the wrapper uploads its own ``cloudpickle`` copy automatically.

    Example:
        >>> from dspy_agent_tools import Sandbox, bash_exec, read_file
        >>> tools = Sandbox(
        ...     [bash_exec, read_file],
        ...     sandbox="python:3.13",
        ...     path="./project",
        ...     mounts=["./data"],
        ... )
        >>> agent = dspy.ReActV2("question -> answer", tools=tools)
    """

    def __init__(
        self,
        tools: Any = (),
        *,
        sandbox: Any = None,
        path: str | Path = ".",
        image: str = _DEFAULT_IMAGE,
        name: str | None = None,
        mounts: Sequence[Any] = (),
        workspace: str = _DEFAULT_WORKSPACE,
        readonly: bool = False,
        python: str = _DEFAULT_PYTHON,
        timeout: float | None = None,
        rewrite_paths: bool = True,
        sandbox_options: Mapping[str, Any] | None = None,
        mode: Literal["search", "code"] | None = None,
        name_prefix: str = "",
    ) -> None:
        host = Path(path).expanduser().resolve()
        if not host.is_dir():
            raise ValueError(f"Sandbox workspace path is not a directory: {host}")
        self._host = str(host)
        self._workspace = _normalized_guest(workspace)
        self._mounts = _resolve_mounts(mounts, self._workspace)
        self._readonly = bool(readonly)
        self._python = python
        self._timeout = timeout
        self._rewrite_paths = rewrite_paths
        self._options = dict(sandbox_options or {})
        for reserved in ("image", "volumes"):
            if reserved in self._options:
                raise ValueError(
                    f"Pass {reserved!r} to Sandbox directly, not sandbox_options."
                )

        self._handle: Any = None
        self._owned = False
        self._name = name
        self._cloudpickle_path = f"/tmp/dspy-agent-tools-cloudpickle-{uuid4().hex}.zip"
        self._cloudpickle_ready = False
        self._stop_requested = False
        self._close_task: asyncio.Task[None] | None = None
        self._lock: asyncio.Lock | None = None

        if isinstance(sandbox, str):
            self._image: str | None = sandbox
            self._handle = None
        elif sandbox is not None:
            if self._mounts:
                raise ValueError(
                    "mounts can only be applied when Sandbox creates the microVM; "
                    "pass an image reference instead of a live sandbox handle"
                )
            self._image = None
            self._handle = sandbox
            self._owned = False
        else:
            self._image = image
            self._handle = None

        if self._image is not None:
            self._owned = True
            if self._name is None:
                self._name = f"dspy-sandbox-{uuid4().hex[:12]}"

        Tool = load_tool(
            "dspy_agent_tools.Sandbox requires DSPy. "
            "Install it with: uv add 'dspy-agent-tools[sandbox]'"
        )
        entries, sources = _collect_entries(tools, Tool, name_prefix)
        proxied = [_proxied(entry.tool, entry.name, self._invoke) for entry in entries]
        super().__init__(proxied, mode=mode, name_prefix="")
        self._sources.extend(sources)
        self.name_prefix = name_prefix

    # -- lifecycle ---------------------------------------------------------

    @property
    def workspace(self) -> str:
        """Guest path of the mounted workspace and the calls' working dir."""
        return self._workspace

    @property
    def mounts(self) -> tuple[Mount, ...]:
        """Resolved bind mounts, workspace included as the first entry."""
        return (Mount(self._host, self._workspace, self._readonly), *self._mounts)

    @property
    def sandbox(self) -> Any:
        """The live microsandbox handle, or ``None`` before the first call."""
        return self._handle

    async def ensure_sandbox(self) -> Any:
        """Return the live handle, creating an image-backed sandbox if needed.

        The handle exposes the rest of the microsandbox SDK: ``exec``,
        ``shell``, ``fs``, ``ssh``, snapshots, services, networking, images,
        and the agent client.
        """
        return await self._ensure_handle()

    def _get_lock(self) -> asyncio.Lock:
        if self._lock is None:
            self._lock = asyncio.Lock()
        return self._lock

    async def _ensure_cloudpickle(self, handle: Any) -> None:
        """Upload the guest's cloudpickle once per sandbox."""
        if self._cloudpickle_ready:
            return
        async with self._get_lock():
            if self._cloudpickle_ready:
                return
            await handle.fs.write(self._cloudpickle_path, _cloudpickle_archive())
            self._cloudpickle_ready = True

    async def _ensure_handle(self) -> Any:
        if self._handle is not None:
            return self._handle
        async with self._get_lock():
            if self._handle is not None:
                return self._handle
            try:
                from microsandbox import Sandbox as Microsandbox
                from microsandbox import Volume
            except ImportError as exc:  # pragma: no cover - environment specific
                raise ImportError(
                    "dspy_agent_tools.Sandbox requires microsandbox. "
                    "Install it with: uv add 'dspy-agent-tools[sandbox]'"
                ) from exc

            volumes = {
                self._workspace: Volume.bind(self._host, readonly=self._readonly)
            }
            for mount in self._mounts:
                guest = mount.guest
                assert guest is not None  # resolved in _parse_mount
                volumes[guest] = Volume.bind(mount.host, readonly=mount.readonly)
            assert self._image is not None  # only image-backed sandboxes get here
            name = self._name
            assert name is not None
            self._handle = await Microsandbox.create(
                name,
                image=self._image,
                volumes=volumes,
                **self._options,
            )
            return self._handle

    async def aclose(self) -> None:
        """Stop and remove a sandbox this wrapper created, then close sources."""
        await self._stop_owned()
        super().close()

    def close(self) -> None:
        """Close sources and release the owned microVM.

        Inside a running event loop the stop is scheduled as a task; use
        ``await aclose()`` when the caller must observe completion.
        """
        if self._stop_requested:
            return
        self._stop_requested = True
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            asyncio.run(self._stop_owned())
        else:
            self._close_task = loop.create_task(self._stop_owned())
        super().close()

    async def _stop_owned(self) -> None:
        if not self._owned or self._handle is None:
            return
        handle, name = self._handle, self._name
        self._handle = None
        self._cloudpickle_ready = False
        try:
            await handle.stop()
        finally:
            try:
                from microsandbox import Sandbox as Microsandbox
            except ImportError:  # pragma: no cover - handle implies the install
                return
            if name is not None:
                try:
                    await Microsandbox.remove(name)
                except Exception:  # noqa: BLE001  # pragma: no cover
                    return

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(self, *exc_info: object) -> None:
        await self.aclose()

    # -- call path ---------------------------------------------------------

    def _rewrite(self, value: str) -> str:
        if not value.startswith(("/", "~")):
            return value
        try:
            candidate = Path(value).expanduser().resolve()
            relative = candidate.relative_to(self._host)
        except (OSError, RuntimeError, ValueError):
            return value
        if not relative.parts:
            return self._workspace
        return posixpath.join(self._workspace, relative.as_posix())

    async def _invoke(self, func: Any, kwargs: dict[str, Any], name: str) -> Any:
        try:
            import cloudpickle
        except ImportError as exc:  # pragma: no cover - environment specific
            raise ImportError(
                "dspy_agent_tools.Sandbox requires cloudpickle. "
                "Install it with: uv add 'dspy-agent-tools[sandbox]'"
            ) from exc

        handle = await self._ensure_handle()
        await self._ensure_cloudpickle(handle)
        if self._rewrite_paths:
            kwargs = {
                key: self._rewrite(value) if isinstance(value, str) else value
                for key, value in kwargs.items()
            }

        token = uuid4().hex
        request_path = f"/tmp/dspy-agent-tools-{token}.request.pkl"
        response_path = f"/tmp/dspy-agent-tools-{token}.response.pkl"
        try:
            payload = cloudpickle.dumps((func, (), kwargs))
        except Exception as exc:
            raise SandboxError(
                f"{name} could not be serialized for the sandbox"
            ) from exc

        try:
            await handle.fs.write(request_path, payload)
            try:
                output = await handle.exec(
                    self._python,
                    [
                        "-c",
                        _GUEST,
                        request_path,
                        response_path,
                        self._cloudpickle_path,
                    ],
                    cwd=self._workspace,
                    timeout=self._timeout,
                )
                try:
                    raw = await handle.fs.read(response_path)
                except Exception as exc:
                    detail = (
                        getattr(output, "stderr_text", "")
                        or getattr(output, "stdout_text", "")
                        or ""
                    ).strip()
                    raise SandboxError(
                        f"{name} failed in the sandbox"
                        + (f": {detail}" if detail else "")
                    ) from exc
            finally:
                await _discard(handle, request_path)
                await _discard(handle, response_path)
        except SandboxError:
            raise
        except Exception as exc:
            raise SandboxError(f"{name} failed in the sandbox: {exc}") from exc

        try:
            result = pickle.loads(raw)
        except Exception as exc:
            raise SandboxError(f"{name} returned an unreadable result") from exc
        if not result.get("ok"):
            raise SandboxToolError(
                name,
                str(result.get("error", "unknown error")),
                str(result.get("traceback", "")),
            )
        return result.get("value")


async def _discard(handle: Any, path: str) -> None:
    try:
        await handle.fs.remove(path)
    except Exception:  # noqa: BLE001 - cleanup is best-effort
        return


__all__ = ["Mount", "Sandbox", "SandboxError", "SandboxToolError"]
