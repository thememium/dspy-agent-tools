"""Execute a tool catalog inside a microsandbox microVM.

The wrapper keeps the host-side ``dspy.Tool`` definitions (name, description,
and JSON schema) but replaces every function with a proxy. A proxy serializes
the call with cloudpickle, writes it into the guest, runs it through the
sandbox's persistent worker, and reads the pickled result back.

The guest image therefore needs a working Python interpreter at ``python`` and
every dependency of the wrapped tools. The wrapper ships its own pure-Python
``cloudpickle`` into the guest, so the image needs no pip, network access, or
preinstalled cloudpickle. The host folder supplied as ``path`` is bind-mounted
at ``workspace`` and used as the working directory for every call.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import posixpath
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Literal, Self
from uuid import uuid4

from ..toolbox import Toolbox
from ..toolbox.toolbox import _collect_entries
from ..utils.dspy import load_tool
from .archives import _exact_pin, _pin_requirement
from .constants import (
    _DEFAULT_IMAGE,
    _DEFAULT_PYTHON,
    _DEFAULT_SETUP_TIMEOUT,
    _DEFAULT_WORKSPACE,
    _EXTRA_MODULES,
    _FAMILY_MODULES,
)
from .errors import SandboxError, SandboxToolError
from .images import ImageMixin
from .mounts import Mount, _normalized_guest, _resolve_mounts
from .network import _network_option
from .provisioning import ProvisioningMixin
from .proxy import _proxied
from .registry import _docker_registry_auth, _registry_host
from .worker import WorkerMixin


class Sandbox(WorkerMixin, ProvisioningMixin, ImageMixin, Toolbox):
    """Run a tool catalog inside a microsandbox microVM.

    ``sandbox`` is either a live ``microsandbox.Sandbox`` handle or an OCI
    image reference (for example ``"python:3.13"``). With an image the
    wrapper creates the VM on the first tool call and stops and removes it
    from :meth:`aclose` / :meth:`close`. By default it mounts nothing;
    ``workspace`` (default ``/workspace``) is created inside the guest root
    filesystem and discarded with the VM. Pass ``path=`` to bind-mount a host
    folder there, and ``mounts=`` for additional host folders. With a live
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

    ``network=False`` (the default) blocks network access for tool calls:
    provisioning still uses the microVM's default network, then the worker
    starts in a private network namespace with only loopback. ``network=True``
    allows public internet and DNS, which is what search and browse tools
    need. Pass a ``microsandbox.Network`` (or a profile name, profile, or
    sequence of profiles such as ``"private"`` or ``["public", "private"]``)
    to configure the VM policy directly. A mapping accepts the fields of
    ``microsandbox.Network`` (including ``dns`` and ``tls`` config objects or
    their mappings) plus ``proxy`` and ``intercept_tls``. ``"none"`` disables
    the VM network entirely, so the image must already contain the guest
    dependencies; ``"all"`` allows everything. A live handle keeps its own
    network; only the default worker isolation applies to it.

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
        path: str | Path | None = None,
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
        network: Any = False,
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
        host = None if path is None else Path(path).expanduser().resolve()
        if host is not None and not host.is_dir():
            raise ValueError(f"Sandbox workspace path is not a directory: {host}")
        self._host = str(host) if host is not None else None
        self._workspace = _normalized_guest(workspace)
        self._mounts = _resolve_mounts(mounts, self._workspace)
        self._readonly = bool(readonly)
        self._network = network
        self._network_isolated = network is False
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
            "network",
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
        self._options.setdefault(
            "workdir", "/" if self._host is None else self._workspace
        )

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
            if network is not False and network is not None:
                raise ValueError(
                    "network can only be applied when Sandbox creates the microVM; "
                    "configure it on the live sandbox handle instead"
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
        self._originals = {entry.name: entry.tool.func for entry in entries}
        proxied = [_proxied(entry.tool, entry.name, self._invoke) for entry in entries]
        super().__init__(proxied, mode=mode, name_prefix="")
        self._sources.extend(sources)
        self.name_prefix = name_prefix

    # -- lifecycle ---------------------------------------------------------

    @property
    def workspace(self) -> str:
        """Guest path used as the calls' working directory."""
        return self._workspace

    @property
    def mounts(self) -> tuple[Mount, ...]:
        """Resolved bind mounts, with the workspace first when it is mounted."""
        workspace = (
            (Mount(self._host, self._workspace, self._readonly),)
            if self._host is not None
            else ()
        )
        return (*workspace, *self._mounts)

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

    async def _ensure_handle(self) -> Any:
        if self._handle is not None:
            return self._handle
        async with self._get_lock():
            if self._handle is not None:
                return self._handle
            try:
                from microsandbox import Network, NetworkProfile, Volume
                from microsandbox import Sandbox as Microsandbox
            except ImportError as exc:  # pragma: no cover - environment specific
                raise ImportError(
                    "dspy_agent_tools.Sandbox requires microsandbox. "
                    "Install it with: uv add 'dspy-agent-tools[sandbox]'"
                ) from exc

            volumes = {}
            if self._host is not None:
                volumes[self._workspace] = Volume.bind(
                    self._host, readonly=self._readonly
                )
            for mount in self._mounts:
                guest = mount.guest
                assert guest is not None  # resolved in _parse_mount
                volumes[guest] = Volume.bind(mount.host, readonly=mount.readonly)
            if self._dockerfile_path is not None:
                await self._build_local_image()
            assert self._image is not None  # only image-backed sandboxes get here
            options = dict(self._options)
            resolved_network, network_options = _network_option(
                self._network, Network, NetworkProfile
            )
            if resolved_network is not None:
                options["network"] = resolved_network
            for key, value in network_options.items():
                if key in options:
                    raise ValueError(
                        f"Pass {key!r} in network= or sandbox_options, not both"
                    )
                options[key] = value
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
        if self._host is None or not value.startswith(("/", "~")):
            return value
        try:
            candidate = Path(value).expanduser().resolve()
            relative = candidate.relative_to(self._host)
        except (OSError, RuntimeError, ValueError):
            return value
        if not relative.parts:
            return self._workspace
        return posixpath.join(self._workspace, relative.as_posix())


__all__ = [
    "Mount",
    "Sandbox",
    "SandboxError",
    "SandboxToolError",
    "_docker_registry_auth",
    "_exact_pin",
    "_pin_requirement",
    "_registry_host",
]
