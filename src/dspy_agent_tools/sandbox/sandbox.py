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
import base64
import hashlib
import io
import json
import logging
import os
import pickle
import posixpath
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
import zipfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from functools import lru_cache
from importlib.metadata import PackageNotFoundError
from importlib.metadata import requires as distribution_requires
from importlib.metadata import version as distribution_version
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, Self
from uuid import uuid4

from ..toolbox import Toolbox
from ..toolbox.toolbox import _collect_entries
from ..utils.dspy import load_tool, sync_tool_class

if TYPE_CHECKING:
    from dspy import Tool

logger = logging.getLogger(__name__)

_HOST_VERSION = sys.version_info[:2]
_DEFAULT_IMAGE = (
    f"mirror.gcr.io/library/python:{_HOST_VERSION[0]}.{_HOST_VERSION[1]}-slim"
)
_DEFAULT_WORKSPACE = "/workspace"
_DEFAULT_PYTHON = "auto"
_DEFAULT_SETUP_TIMEOUT = 600.0
_WORKER_READY_TIMEOUT = 30.0
_EXTRA_MODULES = (
    ("dspy_agent_tools.mcp", "mcp"),
    ("dspy_agent_tools.browser", "browser"),
    ("dspy_agent_tools.durable", "dbos"),
)
_FAMILY_MODULES = (
    ("dspy_agent_tools.bash", "bash"),
    ("dspy_agent_tools.browser", "browser"),
)
# Package-manager specific system packages per tool family.
_SYSTEM_PACKAGES = {
    "bash": {
        "apt": (
            "bash",
            "ca-certificates",
            "coreutils",
            "curl",
            "fd-find",
            "findutils",
            "grep",
            "ripgrep",
        ),
        "apk": (
            "bash",
            "ca-certificates",
            "coreutils",
            "curl",
            "fd",
            "findutils",
            "grep",
            "ripgrep",
        ),
        "rpm": (
            "bash",
            "ca-certificates",
            "coreutils",
            "curl",
            "fd-find",
            "findutils",
            "grep",
            "ripgrep",
        ),
    },
    "browser": {
        "apt": ("chromium", "ffmpeg", "fonts-liberation"),
        "apk": ("chromium", "ffmpeg", "font-liberation"),
        "rpm": ("chromium", "ffmpeg", "liberation-fonts"),
    },
}
_BROWSER_LINK = r"""
set -e
if [ -x /usr/bin/google-chrome ] || [ -x /usr/bin/google-chrome-stable ]; then
  exit 0
fi
for name in chromium chromium-browser google-chrome-stable google-chrome; do
  p=$(command -v "$name" 2>/dev/null) || continue
  case "$p" in *snap*) continue;; esac
  "$p" --version >/dev/null 2>&1 || continue
  ln -sf "$p" /usr/bin/google-chrome
  exit 0
done
exit 1
"""
_PLAYWRIGHT_LINK = r"""
set -e
chrome=$(find /root/.cache/ms-playwright /home -path '*/chrome-linux/chrome' -type f 2>/dev/null | head -n 1)
[ -n "$chrome" ] || exit 1
ln -sf "$chrome" /usr/bin/google-chrome
"""
_SATISFIED_PACKAGES = r"""
import importlib.metadata as metadata
import sys

for spec in sys.argv[1:]:
    name, separator, version = spec.partition("==")
    if not separator or not name or not version:
        raise SystemExit(1)
    try:
        installed = metadata.version(name)
    except metadata.PackageNotFoundError:
        raise SystemExit(1)
    if installed != version:
        raise SystemExit(1)
"""
_VERSION_PROBE = "import sys; print('%d.%d' % sys.version_info[:2])"
_EXTRA_MARKER = re.compile(r"""extra\s*==\s*['"]([^'"]+)['"]""")
_REQUIREMENT_NAME = re.compile(r"^\s*([A-Za-z0-9][A-Za-z0-9._-]*)")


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


def _registry_host(reference: str) -> str:
    """Return the registry hostname for an OCI image reference."""
    if "/" not in reference:
        return "docker.io"
    first = reference.split("/", 1)[0]
    if "." in first or ":" in first or first == "localhost":
        return first
    return "docker.io"


def _docker_registry_auth(reference: str) -> tuple[str, str] | None:
    """Load registry credentials from Docker's config or credential helper."""
    host = _registry_host(reference)
    config_dir = Path(
        os.environ.get("DOCKER_CONFIG", str(Path.home() / ".docker"))
    ).expanduser()
    try:
        config = json.loads((config_dir / "config.json").read_text())
    except (OSError, ValueError):
        return None

    helper = (config.get("credHelpers") or {}).get(host) or config.get("credsStore")
    if helper:
        server = "https://index.docker.io/v1/" if host == "docker.io" else host
        try:
            process = subprocess.run(
                [f"docker-credential-{helper}", "get"],
                input=server,
                capture_output=True,
                text=True,
                timeout=10,
                check=False,
            )
        except (OSError, subprocess.SubprocessError):
            process = None
        if process is not None and process.returncode == 0:
            try:
                payload = json.loads(process.stdout)
            except ValueError:
                payload = {}
            username = payload.get("Username")
            secret = payload.get("Secret")
            if username and secret:
                return str(username), str(secret)

    auths = config.get("auths") or {}
    keys = [host, f"https://{host}", f"https://{host}/v1/"]
    if host == "docker.io":
        keys += ["https://index.docker.io/v1/", "index.docker.io"]
    for key in keys:
        encoded = (auths.get(key) or {}).get("auth")
        if not encoded:
            continue
        try:
            decoded = base64.b64decode(encoded).decode()
        except (ValueError, UnicodeDecodeError):
            continue
        username, separator, secret = decoded.partition(":")
        if separator and username:
            return username, secret
    return None


def _pin_requirement(requirement: str) -> str:
    """Pin a requirement to the host's installed version when available."""
    match = _REQUIREMENT_NAME.match(requirement)
    if match is None:
        return requirement
    name = match.group(1)
    try:
        installed = distribution_version(name)
    except PackageNotFoundError:
        return requirement
    return f"{name}=={installed}"


def _exact_pin(requirement: str) -> tuple[str, str] | None:
    """Return ``(name, version)`` for a plain ``name==version`` requirement."""
    match = _REQUIREMENT_NAME.match(requirement)
    if match is None:
        return None
    remainder = requirement[match.end() :].strip()
    if not remainder.startswith("=="):
        return None
    version = remainder[2:].split(";", 1)[0].strip()
    if not version or any(marker in version for marker in "<>!~*,"):
        return None
    return match.group(1), version


@lru_cache(maxsize=1)
def _package_archive() -> bytes:
    """Zip the host's ``dspy_agent_tools`` source for the guest to import."""
    import dspy_agent_tools

    root = Path(dspy_agent_tools.__file__).parent
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(root.rglob("*")):
            if not path.is_file():
                continue
            if path.suffix != ".py" and path.name != "py.typed":
                continue
            archive.write(path, f"dspy_agent_tools/{path.relative_to(root).as_posix()}")
    return buffer.getvalue()


# The guest worker stays alive for the sandbox's lifetime so stateful tool
# closures (browser sessions, caches) survive between calls. Requests and
# responses are pickled files in a shared /tmp directory.
_WORKER = r"""
import asyncio
import inspect
import os
import pickle
import sys
import time
import traceback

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

    Python is resolved after the VM starts. ``python="auto"`` (the default)
    searches for an interpreter matching the host's major/minor version and
    raises ``SandboxError`` on a mismatch unless
    ``allow_python_mismatch=True``.

    The wrapper also provisions the guest on the first call:

    - it uploads its own ``cloudpickle`` and ``dspy_agent_tools`` source as
      zip files (``install_package=False`` disables the package),
    - it pip-installs the package's core requirements plus the extras implied
      by the wrapped tools (``install_dependencies=False`` disables this),
    - it adds ``packages`` and runs ``setup`` shell commands.

    Any image with a compatible ``python`` works; ``setup`` runs first so an
    image can install Python or system tools before provisioning.

    Example:
        >>> from dspy_agent_tools import Sandbox, bash_exec, read_file
        >>> tools = Sandbox(
        ...     [bash_exec, read_file],
        ...     sandbox="python:3.13",
        ...     path="./project",
        ...     mounts=["./data"],
        ...     packages=["pandas"],
        ...     setup=["apt-get update && apt-get install -y ripgrep"],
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
        dockerfile: str | Path | None = None,
        build_context: str | Path | None = None,
        build_args: Mapping[str, str] | None = None,
        build_target: str | None = None,
        build_platform: str | None = None,
        build_tag: str | None = None,
        build_no_cache: bool = False,
        registry_auth: Any = None,
        registry_insecure: bool = False,
        registry_ca_certs: Sequence[Any] | None = None,
        name: str | None = None,
        mounts: Sequence[Any] = (),
        workspace: str = _DEFAULT_WORKSPACE,
        readonly: bool = False,
        python: str = _DEFAULT_PYTHON,
        allow_python_mismatch: bool = False,
        packages: Sequence[str] = (),
        system_packages: Sequence[str] = (),
        extras: Sequence[str] = (),
        setup: Sequence[str] = (),
        install_package: bool = True,
        install_dependencies: bool = True,
        install_system_dependencies: bool = True,
        ephemeral: bool = True,
        setup_timeout: float = _DEFAULT_SETUP_TIMEOUT,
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
        self._python_request = python
        self._python = python
        self._allow_python_mismatch = bool(allow_python_mismatch)
        self._packages = tuple(packages)
        self._system_packages = tuple(system_packages)
        self._extras = set(extras)
        self._families: set[str] = set()
        self._setup = tuple(setup)
        self._install_package = bool(install_package)
        self._install_dependencies = bool(install_dependencies)
        self._install_system_dependencies = bool(install_system_dependencies)
        self._ephemeral = bool(ephemeral)
        self._setup_timeout = setup_timeout
        self._timeout = timeout
        self._rewrite_paths = rewrite_paths
        self._registry_auth = registry_auth
        self._options = dict(sandbox_options or {})
        self._dockerfile_path: str | None = None
        if dockerfile is not None:
            path = Path(dockerfile).expanduser().resolve()
            if not path.is_file():
                raise ValueError(f"Dockerfile does not exist: {path}")
            context = (
                Path(build_context).expanduser().resolve()
                if build_context is not None
                else path.parent
            )
            if not context.is_dir():
                raise ValueError(f"Docker build context is not a directory: {context}")
            self._dockerfile_path = str(path)
            self._build_context = str(context)
            self._build_args = dict(build_args or {})
            self._build_target = build_target
            self._build_platform = build_platform
            self._build_no_cache = bool(build_no_cache)
            digest = hashlib.sha256()
            digest.update(path.read_bytes())
            digest.update(str(context).encode())
            digest.update(json.dumps(self._build_args, sort_keys=True).encode())
            digest.update((build_target or "").encode())
            digest.update((build_platform or "").encode())
            self._build_tag = build_tag or f"dspy-sandbox:{digest.hexdigest()[:12]}"
        else:
            self._build_context = ""
            self._build_args = {}
            self._build_target = None
            self._build_platform = None
            self._build_no_cache = False
            self._build_tag = ""
        for reserved in (
            "image",
            "volumes",
            "ephemeral",
            "registry_auth",
            "registry_insecure",
            "registry_ca_certs",
        ):
            if reserved in self._options:
                raise ValueError(
                    f"Pass {reserved!r} to Sandbox directly, not sandbox_options."
                )
        if registry_insecure:
            self._options["registry_insecure"] = True
        if registry_ca_certs:
            self._options["registry_ca_certs"] = list(registry_ca_certs)
        self._options.setdefault("ephemeral", self._ephemeral)
        self._options.setdefault("workdir", self._workspace)

        self._handle: Any = None
        self._owned = False
        self._name = name
        token = uuid4().hex
        self._cloudpickle_path = f"/tmp/dspy-agent-tools-cloudpickle-{token}.zip"
        self._package_path = f"/tmp/dspy-agent-tools-package-{token}.zip"
        self._guest_paths: list[str] = []
        self._worker_root = ""
        self._worker_job: Any = None
        self._sent_tools: set[str] = set()
        self._prepared = False
        self._stop_requested = False
        self._close_task: asyncio.Task[None] | None = None
        self._lock: asyncio.Lock | None = None

        if self._dockerfile_path is not None:
            if sandbox is not None:
                raise ValueError(
                    "Pass either dockerfile= or sandbox=, not both; the built "
                    "image becomes the sandbox image."
                )
            self._image: str | None = None
            self._handle = None
        elif isinstance(sandbox, str):
            self._image = sandbox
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

        if self._dockerfile_path is not None or self._image is not None:
            self._owned = True
            if self._name is None:
                self._name = f"dspy-sandbox-{uuid4().hex[:12]}"

        Tool = load_tool(
            "dspy_agent_tools.Sandbox requires DSPy. "
            "Install it with: uv add 'dspy-agent-tools[sandbox]'"
        )
        entries, sources = _collect_entries(tools, Tool, name_prefix)
        for entry in entries:
            module = getattr(entry.tool.func, "__module__", "") or ""
            for prefix, extra in _EXTRA_MODULES:
                if module.startswith(prefix):
                    self._extras.add(extra)
            for prefix, family in _FAMILY_MODULES:
                if module.startswith(prefix):
                    self._families.add(family)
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

    async def prepare(self) -> None:
        """Provision the guest without invoking a tool.

        Creates the microVM if needed, then resolves Python, uploads the
        wrapper, installs any missing dependencies, links the browser, and
        starts the worker. Later tool calls reuse the prepared guest. Useful
        to snapshot a provisioned sandbox before any tool has run.
        """
        handle = await self._ensure_handle()
        await self._prepare(handle)

    def _get_lock(self) -> asyncio.Lock:
        if self._lock is None:
            self._lock = asyncio.Lock()
        return self._lock

    async def _prepare(self, handle: Any) -> None:
        """Resolve Python and provision the guest once per sandbox."""
        if self._prepared:
            return
        async with self._get_lock():
            if self._prepared:
                return
            for command in self._setup:
                output = await handle.shell(
                    command, cwd=self._workspace, timeout=self._setup_timeout
                )
                if output.exit_code != 0:
                    detail = (output.stderr_text or output.stdout_text).strip()
                    raise SandboxError(
                        f"Sandbox setup command failed: {command!r}"
                        + (f"\n{detail}" if detail else "")
                    )

            self._python = await self._resolve_python(handle)
            self._guest_paths = [self._cloudpickle_path]
            await handle.fs.write(self._cloudpickle_path, _cloudpickle_archive())
            if self._install_package:
                self._guest_paths.append(self._package_path)
                await handle.fs.write(self._package_path, _package_archive())

            await self._install_system_packages(handle)

            packages = self._requirements() if self._install_dependencies else []
            packages.extend(self._packages)
            if "browser" in self._families:
                packages.append(_pin_requirement("imageio-ffmpeg"))
            if packages:
                await self._pip_install(handle, packages)
            if "browser" in self._families:
                await self._ensure_browser(handle)
            self._worker_root = f"/tmp/dspy-agent-tools-worker-{uuid4().hex}"
            await handle.fs.mkdir(self._worker_root)
            try:
                self._worker_job = await handle.exec_detached(
                    self._python,
                    ["-c", _WORKER, self._worker_root, *self._guest_paths],
                    cwd=self._workspace,
                    env={"DSPY_AGENT_TOOLS_SANDBOX": "1"},
                )
            except Exception as exc:
                raise SandboxError(
                    f"Could not start the sandbox worker: {exc}"
                ) from exc
            await self._wait_worker_ready(handle)
            self._sent_tools = set()
            self._prepared = True

    async def _wait_worker_ready(self, handle: Any) -> None:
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

    async def _worker_logs(self) -> str:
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

    async def _install_system_packages(self, handle: Any) -> None:
        """Install family-specific system packages with the guest's manager."""
        apt = set(self._system_packages)
        apk = set(self._system_packages)
        rpm = set(self._system_packages)
        if self._install_system_dependencies:
            for family in self._families:
                spec = _SYSTEM_PACKAGES.get(family, {})
                apt.update(spec.get("apt", ()))
                apk.update(spec.get("apk", ()))
                rpm.update(spec.get("rpm", ()))
        blocks = [
            (
                "apt-get",
                apt,
                "apt-get update -qq && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends",
                (
                    "status=$(dpkg-query -W -f='${Status}' \"$package\" "
                    "2>/dev/null || true)\n"
                    '      [ "$status" = "install ok installed" ] || missing=1'
                ),
                "dpkg-query",
            ),
            (
                "apk",
                apk,
                "apk add --no-cache",
                'apk info -e "$package" >/dev/null 2>&1 || missing=1',
                "apk",
            ),
            (
                "dnf",
                rpm,
                "dnf install -y",
                'rpm -q "$package" >/dev/null 2>&1 || missing=1',
                "rpm",
            ),
            (
                "microdnf",
                rpm,
                "microdnf install -y",
                'rpm -q "$package" >/dev/null 2>&1 || missing=1',
                "rpm",
            ),
            (
                "yum",
                rpm,
                "yum install -y",
                'rpm -q "$package" >/dev/null 2>&1 || missing=1',
                "rpm",
            ),
        ]
        commands: list[str] = []
        for manager, packages, install, check, query in blocks:
            if not packages:
                continue
            quoted = " ".join(shlex.quote(name) for name in sorted(packages))
            commands.append(
                f"if command -v {manager} >/dev/null 2>&1; then\n"
                f"  if command -v {query} >/dev/null 2>&1; then\n"
                f"    missing=0\n"
                f"    for package in {quoted}; do\n"
                f"      {check}\n"
                f"    done\n"
                f'    if [ "$missing" -eq 0 ]; then exit 0; fi\n'
                f"  fi\n"
                f"  {install} {quoted}\n"
                f"  exit 0\n"
                f"fi"
            )
        if not commands:
            return
        script = (
            "set -e\n"
            + "\n".join(commands)
            + (
                '\necho "No supported package manager (apt-get, apk, dnf, microdnf, yum)" >&2\nexit 127'
            )
        )
        output = await handle.shell(
            script, cwd=self._workspace, timeout=self._setup_timeout
        )
        if output.exit_code != 0:
            detail = (output.stderr_text or output.stdout_text).strip()
            raise SandboxError(
                "Installing guest system packages failed"
                + (f":\n{detail}" if detail else "")
            )

    async def _ensure_browser(self, handle: Any) -> None:
        """Make pydoll's hard-coded Chrome path resolve to a real browser."""
        output = await handle.shell(
            _BROWSER_LINK, cwd=self._workspace, timeout=self._setup_timeout
        )
        if output.exit_code == 0:
            return
        await self._pip_install(handle, ("playwright",))
        fallback = await handle.shell(
            f"{shlex.quote(self._python)} -m playwright install --with-deps chromium",
            cwd=self._workspace,
            timeout=self._setup_timeout * 3,
        )
        if fallback.exit_code != 0:
            detail = (fallback.stderr_text or fallback.stdout_text).strip()
            raise SandboxError(
                "Could not install Chrome/Chromium in the sandbox"
                + (f":\n{detail}" if detail else "")
            )
        linked = await handle.shell(
            _PLAYWRIGHT_LINK, cwd=self._workspace, timeout=self._setup_timeout
        )
        if linked.exit_code != 0:
            raise SandboxError("Could not link the Playwright Chromium binary")

    async def _resolve_python(self, handle: Any) -> str:
        """Find a guest interpreter matching the host, or raise."""
        if self._python_request == "auto":
            candidates = [
                f"python{_HOST_VERSION[0]}.{_HOST_VERSION[1]}",
                "python3",
                "python",
            ]
        else:
            candidates = [self._python_request]
        found: list[str] = []
        fallback: str | None = None
        for candidate in candidates:
            try:
                output = await handle.exec(
                    candidate, ["-c", _VERSION_PROBE], cwd=self._workspace
                )
            except Exception as exc:  # noqa: BLE001 - missing executable
                logger.debug("Python candidate %r unavailable: %s", candidate, exc)
                continue
            if output.exit_code != 0:
                continue
            version = output.stdout_text.strip().splitlines()[-1:] or [""]
            try:
                parts = tuple(int(part) for part in version[0].split(".")[:2])
            except ValueError:
                continue
            found.append(f"{candidate} ({version[0]})")
            if parts == _HOST_VERSION:
                return candidate
            if fallback is None:
                fallback = candidate
        if fallback is not None and self._allow_python_mismatch:
            logger.warning(
                "Sandbox guest Python does not match host %d.%d; picked %r",
                _HOST_VERSION[0],
                _HOST_VERSION[1],
                fallback,
            )
            return fallback
        detail = ", ".join(found) or "no Python interpreter found"
        expected = f"{_HOST_VERSION[0]}.{_HOST_VERSION[1]}"
        raise SandboxError(
            f"Sandbox guest needs Python {expected} to match the host; found "
            f"{detail}. Use an image with Python {expected}, install it in "
            "setup=..., or pass allow_python_mismatch=True."
        )

    def _requirements(self) -> list[str]:
        """Core and inferred-extra requirements for the host package."""
        try:
            declared = distribution_requires("dspy-agent-tools") or []
        except PackageNotFoundError:  # pragma: no cover - installed package
            return []
        selected: list[str] = []
        for raw in declared:
            base, _, marker = raw.partition(";")
            extra = _EXTRA_MARKER.search(marker)
            if extra is None or extra.group(1) in self._extras:
                selected.append(_pin_requirement(base))
        return selected

    async def _pip_install(self, handle: Any, packages: Sequence[str]) -> None:
        """Install packages with the resolved guest interpreter.

        All-exact pins are probed first so a guest that already has them (for
        example a restored snapshot or a prebuilt image) skips pip entirely.
        """
        pinned: list[str] = []
        for package in packages:
            pin = _exact_pin(package)
            if pin is None:
                break
            pinned.append(f"{pin[0]}=={pin[1]}")
        else:
            if pinned:
                probe = await handle.exec(
                    self._python,
                    ["-c", _SATISFIED_PACKAGES, *pinned],
                    cwd=self._workspace,
                    timeout=self._setup_timeout,
                )
                if probe.exit_code == 0:
                    return
        argv = [
            "-m",
            "pip",
            "install",
            "--disable-pip-version-check",
            "--no-input",
            *packages,
        ]
        output = await handle.exec(
            self._python, argv, cwd=self._workspace, timeout=self._setup_timeout
        )
        combined = output.stdout_text + output.stderr_text
        if output.exit_code != 0 and "No module named pip" in combined:
            bootstrapped = await handle.exec(
                self._python,
                ["-m", "ensurepip", "--upgrade"],
                cwd=self._workspace,
                timeout=self._setup_timeout,
            )
            if bootstrapped.exit_code == 0:
                output = await handle.exec(
                    self._python,
                    argv,
                    cwd=self._workspace,
                    timeout=self._setup_timeout,
                )
                combined = output.stdout_text + output.stderr_text
        if output.exit_code != 0:
            raise SandboxError(
                "Installing guest packages failed with exit code "
                f"{output.exit_code}:\n{combined.strip()}"
            )

    def _image_registry_auth(self, image: str) -> Any:
        """Resolve an explicit, mapping, tuple, or Docker-config credential."""
        if self._registry_auth is None:
            if _registry_host(image) == "docker.io":
                return None
            credentials: Any = "auto"
        else:
            credentials = self._registry_auth
        if credentials == "auto":
            credentials = _docker_registry_auth(image)
            if credentials is None:
                return None
        if isinstance(credentials, Mapping):
            username = credentials.get("username")
            password = credentials.get("password")
            if username is not None and password is not None:
                credentials = (username, password)
        if isinstance(credentials, (tuple, list)) and len(credentials) == 2:
            try:
                from microsandbox import RegistryAuth
            except ImportError as exc:  # pragma: no cover - environment specific
                raise ImportError(
                    "dspy_agent_tools.Sandbox requires microsandbox. "
                    "Install it with: uv add 'dspy-agent-tools[sandbox]'"
                ) from exc
            return RegistryAuth.basic(str(credentials[0]), str(credentials[1]))
        return credentials

    async def _build_local_image(self) -> None:
        """Build a Dockerfile and import the image into microsandbox's cache."""
        from microsandbox import Image

        tag = self._build_tag
        if not self._build_no_cache:
            try:
                await Image.get(tag)
                self._image = tag
                return
            except Exception as exc:  # noqa: BLE001 - absent from the local cache
                logger.debug("Image %r is not cached: %s", tag, exc)
        docker = shutil.which("docker")
        if docker is None:
            raise SandboxError(
                "dockerfile= requires the Docker CLI on PATH to build the image"
            )
        await asyncio.to_thread(self._docker_build, docker)
        with tempfile.TemporaryDirectory(prefix="dspy-sandbox-image-") as temporary:
            archive = Path(temporary) / "image.tar"
            await asyncio.to_thread(self._docker_save, docker, archive)
            try:
                await Image.load(str(archive), tag=tag)
            except Exception as exc:
                raise SandboxError(
                    f"Could not import the built image {tag!r} into microsandbox"
                ) from exc
        self._image = tag

    def _docker_build(self, docker: str) -> None:
        assert self._dockerfile_path is not None
        argv = [
            docker,
            "build",
            "--load",
            "-t",
            self._build_tag,
            "-f",
            self._dockerfile_path,
        ]
        for key, value in self._build_args.items():
            argv += ["--build-arg", f"{key}={value}"]
        if self._build_target:
            argv += ["--target", self._build_target]
        if self._build_platform:
            argv += ["--platform", self._build_platform]
        if self._build_no_cache:
            argv.append("--no-cache")
        argv.append(self._build_context)
        process = subprocess.run(argv, capture_output=True, text=True, check=False)
        if process.returncode != 0:
            detail = (process.stderr or process.stdout).strip()[-4000:]
            raise SandboxError(
                f"Docker build failed with exit code {process.returncode}:\n{detail}"
            )

    def _docker_save(self, docker: str, archive: Path) -> None:
        process = subprocess.run(
            [docker, "save", self._build_tag, "-o", str(archive)],
            capture_output=True,
            text=True,
            check=False,
        )
        if process.returncode != 0:
            detail = (process.stderr or process.stdout).strip()[-4000:]
            raise SandboxError(
                f"Docker save failed with exit code {process.returncode}:\n{detail}"
            )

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
            if self._dockerfile_path is not None:
                await self._build_local_image()
            assert self._image is not None  # only image-backed sandboxes get here
            options = dict(self._options)
            if "registry_auth" not in options and self._dockerfile_path is None:
                auth = self._image_registry_auth(self._image)
                if auth is not None:
                    options["registry_auth"] = auth
            name = self._name
            assert name is not None
            self._handle = await Microsandbox.create(
                name,
                image=self._image,
                volumes=volumes,
                **options,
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
        handle = self._handle
        self._handle = None
        self._prepared = False
        self._guest_paths = []
        self._worker_root = ""
        self._worker_job = None
        self._sent_tools = set()
        self._python = self._python_request
        # The SDK's destroy() stops and removes this exact run, so it cannot
        # delete a same-name replacement.
        await handle.destroy()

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

    async def _wait_response(self, handle: Any, response_path: str, name: str) -> bytes:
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

    async def _invoke(self, func: Any, kwargs: dict[str, Any], name: str) -> Any:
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


__all__ = ["Mount", "Sandbox", "SandboxError", "SandboxToolError"]
