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
import inspect
import json
import posixpath
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Literal, Self
from uuid import uuid4

from ..toolbox import Toolbox
from ..toolbox.toolbox import _collect_entries
from ..utils.call import unwrap_dual
from ..utils.dspy import _sandbox_extras, load_tool
from .archives import _exact_pin, _pin_requirement
from .config import Build, Provisioning, Registry, Secret
from .constants import (
    _DEFAULT_IMAGE,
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
from .secrets import _secret_specs, _secrets_option
from .worker import WorkerMixin


def _strings(value: Any) -> tuple[str, ...]:
    """Treat a bare string as one item, not an iterable of characters."""
    return (value,) if isinstance(value, str) else tuple(value)


def _reject_live_image(image: Any) -> None:
    """Fail clearly when a live handle is passed as an image source."""
    try:
        from microsandbox import Sandbox as Microsandbox
    except ImportError:  # pragma: no cover - the first call imports it again
        return
    if isinstance(image, Microsandbox):
        raise TypeError(
            "image= takes an OCI reference, a path, or microsandbox.ImageSource; "
            "pass a live microsandbox.Sandbox with sandbox="
        )


class Sandbox(WorkerMixin, ProvisioningMixin, ImageMixin, Toolbox):
    """Run a tool catalog inside a microsandbox microVM.

    ``image`` is any OCI reference (``"python:3.13"``), path, or
    ``microsandbox.ImageSource``. ``dockerfile`` builds a local image instead;
    use ``build=Build(...)`` for build args, context, target, or platform.
    ``registry=Registry(...)`` supplies pull credentials and TLS settings. A
    live ``microsandbox.Sandbox`` may be passed as ``sandbox``; the caller then
    owns the VM and must have configured the same mounts.

    With an image or Dockerfile the wrapper creates the VM on the first tool
    call. ``ephemeral=True`` (the default) destroys it on :meth:`aclose` /
    :meth:`close`; ``ephemeral=False`` stops it and keeps its state; and
    ``keep_alive=True`` leaves it running and detached. Pass a stable ``name=``
    when the sandbox must survive the process: a later ``Sandbox`` with the
    same name and ``ephemeral=False`` starts and reuses that VM instead of
    creating it again. Pass ``sandbox_options={"replace": True}`` to discard
    the preserved state and create a fresh VM. A live handle can also be
    supplied directly as ``sandbox=``. By default the wrapper mounts nothing;
    ``workspace`` (default ``/workspace``) is created inside the guest root
    filesystem and discarded with the VM. Pass ``path=`` to bind-mount a host
    folder there, and ``mounts=`` for additional host folders.

    ``provisioning=Provisioning(...)`` controls the guest environment: Python
    resolution, package installs, system packages, and setup commands. Python
    is resolved after the VM starts. The default ``python="auto"`` searches
    for an interpreter matching the host's major/minor version and raises
    ``SandboxError`` on a mismatch unless ``allow_python_mismatch=True``.

    The wrapper provisions the guest on the first call:

    - it uploads its own ``cloudpickle`` and ``dspy_agent_tools`` source as
      zip files (``install_package=False`` disables the package),
    - it pip-installs the package's core requirements plus the extras implied
      by the wrapped tools (``install_dependencies=False`` disables this),
    - it adds ``packages`` and runs ``setup`` shell commands.

    Any image with a compatible ``python`` works; ``setup`` runs first so an
    image can install Python or system tools before provisioning.

    Every tool call runs in the guest by default. ``MCP(...)`` tools carry
    their transport into the guest and open their own session there, so the
    server process and the tool calls stay inside the microVM; ``CLI(...)``
    tools execute the guest's copy of the executable. Install those programs
    and their dependencies through ``provisioning=``. ``host_tools=`` is an
    explicit opt-out that names tools to keep in the host process and outside
    ``timeout=``; use it only when a callable cannot cross at all.
    :class:`~dspy_agent_tools.MemoryStore` tools stay on the host by default
    because LanceDB connections are process-local.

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

    ``secrets=`` gives the guest placeholders for credentials that
    microsandbox substitutes at the network boundary. Each entry is a
    ``Secret``, a mapping with the same fields, or a native
    ``microsandbox.SecretEntry``. ``Secret(env="GITHUB_TOKEN")`` reads the
    host variable on the first call; pass ``value=`` for an explicit value and
    ``allow=`` for the hosts that may receive it. ``secret_violation_action=``
    sets the VM-wide default for requests that carry a placeholder to a
    destination without permission. Tool calls are still network-isolated by
    default, so the allowed hosts must also be reachable through ``network=``.

    Example:
        >>> from dspy_agent_tools import Provisioning, Sandbox, bash_exec, read_file
        >>> tools = Sandbox(
        ...     [bash_exec, read_file],
        ...     image="python:3.13",
        ...     path="./project",
        ...     mounts=["./data"],
        ...     provisioning=Provisioning(
        ...         packages=["pandas"],
        ...         setup=["apt-get update && apt-get install -y ripgrep"],
        ...     ),
        ... )
        >>> agent = dspy.ReActV2("question -> answer", tools=tools)
    """

    def __init__(
        self,
        tools: Any = (),
        *,
        image: Any = None,
        dockerfile: str | Path | None = None,
        build: Build | None = None,
        registry: Registry | None = None,
        sandbox: Any = None,
        path: str | Path | None = None,
        mounts: Sequence[Any] = (),
        workspace: str = _DEFAULT_WORKSPACE,
        readonly: bool = False,
        network: Any = False,
        secrets: Any = None,
        secret_violation_action: Any = None,
        provisioning: Provisioning | None = None,
        name: str | None = None,
        ephemeral: bool | None = None,
        keep_alive: bool = False,
        timeout: float | None = None,
        rewrite_paths: bool = True,
        sandbox_options: Mapping[str, Any] | None = None,
        mode: Literal["search", "code"] | None = None,
        name_prefix: str = "",
        host_tools: Sequence[str] = (),
    ) -> None:
        if provisioning is not None and not isinstance(provisioning, Provisioning):
            raise TypeError("provisioning= must be a Provisioning instance")
        if registry is not None and not isinstance(registry, Registry):
            raise TypeError("registry= must be a Registry instance")
        if build is not None and not isinstance(build, Build):
            raise TypeError("build= must be a Build instance")
        if dockerfile is not None and build is not None:
            raise ValueError("Pass either dockerfile= or build=, not both")
        if dockerfile is not None:
            build = Build(dockerfile=dockerfile)
        if image is not None:
            _reject_live_image(image)
        if sandbox is not None:
            if isinstance(sandbox, (str, Path)):
                raise TypeError(
                    "sandbox= takes a live microsandbox.Sandbox handle; pass "
                    "image= for an OCI reference"
                )
            if image is not None:
                raise ValueError("Pass either image= or sandbox=, not both")
            if build is not None:
                raise ValueError("Pass either dockerfile=/build= or sandbox=, not both")
            if registry is not None:
                raise ValueError(
                    "registry= applies only when Sandbox pulls the image; "
                    "configure the live sandbox handle instead"
                )
        elif build is not None and image is not None:
            raise ValueError("Pass either image= or dockerfile=/build=, not both")

        provision = provisioning or Provisioning()
        host = None if path is None else Path(path).expanduser().resolve()
        if host is not None and not host.is_dir():
            raise ValueError(f"Sandbox workspace path is not a directory: {host}")
        self._host = str(host) if host is not None else None
        self._workspace = _normalized_guest(workspace)
        self._mounts = _resolve_mounts(mounts, self._workspace)
        self._readonly = bool(readonly)
        self._network = network
        self._network_isolated = network is False
        self._secrets = _secret_specs(secrets)
        if secret_violation_action is not None and not self._secrets:
            raise ValueError("secret_violation_action= requires secrets=")
        self._secret_violation_action = secret_violation_action
        self._python_request = provision.python
        self._python = provision.python
        self._allow_python_mismatch = bool(provision.allow_python_mismatch)
        self._packages = _strings(provision.packages)
        self._system_packages = _strings(provision.system_packages)
        self._extras = set(_strings(provision.extras))
        self._families: set[str] = set()
        self._setup = _strings(provision.setup)
        self._install_package = bool(provision.install_package)
        self._install_dependencies = bool(provision.install_dependencies)
        self._install_system_dependencies = bool(provision.install_system_dependencies)
        self._keep_alive = bool(keep_alive)
        if ephemeral is None:
            ephemeral = not self._keep_alive
        elif self._keep_alive and ephemeral:
            raise ValueError("keep_alive=True requires ephemeral=False")
        self._ephemeral = bool(ephemeral)
        self._setup_timeout = provision.timeout
        self._timeout = timeout
        self._rewrite_paths = rewrite_paths
        self._registry = registry or Registry()
        self._options = dict(sandbox_options or {})
        self._build: Build | None = None
        self._dockerfile_path: str | None = None
        if build is not None:
            dockerfile_path = Path(build.dockerfile).expanduser().resolve()
            if not dockerfile_path.is_file():
                raise ValueError(f"Dockerfile does not exist: {dockerfile_path}")
            context = (
                Path(build.context).expanduser().resolve()
                if build.context is not None
                else dockerfile_path.parent
            )
            if not context.is_dir():
                raise ValueError(f"Docker build context is not a directory: {context}")
            build_args = {str(key): str(value) for key, value in build.args.items()}
            digest = hashlib.sha256()
            digest.update(dockerfile_path.read_bytes())
            digest.update(str(context).encode())
            digest.update(json.dumps(build_args, sort_keys=True).encode())
            digest.update((build.target or "").encode())
            digest.update((build.platform or "").encode())
            tag = build.tag or f"dspy-sandbox:{digest.hexdigest()[:12]}"
            self._build = Build(
                dockerfile=dockerfile_path,
                context=context,
                args=build_args,
                target=build.target,
                platform=build.platform,
                tag=tag,
                no_cache=build.no_cache,
            )
            self._dockerfile_path = str(dockerfile_path)
            self._build_context = str(context)
            self._build_args = build_args
            self._build_target = build.target
            self._build_platform = build.platform
            self._build_no_cache = bool(build.no_cache)
            self._build_tag = tag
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
            "secrets",
            "secret_violation_action",
            "registry_auth",
            "registry_insecure",
            "registry_ca_certs",
        ):
            if reserved in self._options:
                raise ValueError(
                    f"Pass {reserved!r} to Sandbox directly, not sandbox_options."
                )
        if self._registry.insecure:
            self._options["registry_insecure"] = True
        if self._registry.ca_certs:
            certs = self._registry.ca_certs
            if isinstance(certs, (bytes, bytearray, str, Path)):
                certs = (certs,)
            self._options["registry_ca_certs"] = list(certs)
        self._options.setdefault("ephemeral", self._ephemeral)
        if self._keep_alive:
            self._options.setdefault("detached", True)
        self._options.setdefault(
            "workdir", "/" if self._host is None else self._workspace
        )

        self._handle: Any = None
        self._owned = False
        self._name = name
        self._name_supplied = name is not None
        token = uuid4().hex
        self._cloudpickle_path = f"/tmp/dspy-agent-tools-cloudpickle-{token}.zip"  # nosec  # guest tmp
        self._package_path = f"/tmp/dspy-agent-tools-package-{token}.zip"  # nosec  # guest tmp
        self._guest_paths: list[str] = []
        self._worker_root = ""
        self._worker_job: Any = None
        self._sent_tools: set[str] = set()
        self._prepared = False
        self._stop_requested = False
        self._close_task: asyncio.Task[None] | None = None
        self._lock: asyncio.Lock | None = None

        if self._build is not None:
            self._image: Any = None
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
            if self._secrets or secret_violation_action is not None:
                raise ValueError(
                    "secrets can only be applied when Sandbox creates the microVM; "
                    "configure them on the live sandbox handle instead"
                )
            self._image = None
            self._handle = sandbox
            self._owned = False
        else:
            self._image = _DEFAULT_IMAGE if image is None else image
            self._handle = None

        if self._build is not None or self._image is not None:
            self._owned = True
            if self._name is None:
                self._name = f"dspy-sandbox-{uuid4().hex[:12]}"

        Tool = load_tool(
            "dspy_agent_tools.Sandbox requires DSPy. "
            "Install it with: uv add 'dspy-agent-tools[sandbox]'"
        )
        entries, sources = _collect_entries(tools, Tool, name_prefix)
        host_names = set(_strings(host_tools))
        for entry in entries:
            module = getattr(entry.tool.func, "__module__", "") or ""
            for prefix, extra in _EXTRA_MODULES:
                if module.startswith(prefix):
                    self._extras.add(extra)
            for prefix, family in _FAMILY_MODULES:
                if module.startswith(prefix):
                    self._families.add(family)
            # LanceDB handles are process-local: keep memory tools on the host
            # so a microVM call never tries to serialize a store connection.
            if module == "dspy_agent_tools.memory" or module.startswith(
                "dspy_agent_tools.memory."
            ):
                host_names.add(entry.name)
            self._extras.update(_sandbox_extras(entry.tool))
        self._host_tools = frozenset(host_names)
        unknown = self._host_tools - {entry.name for entry in entries}
        if unknown:
            raise ValueError(
                "host_tools= names unknown tools: " + ", ".join(sorted(unknown))
            )
        self._originals = {
            entry.name: unwrap_dual(entry.tool.func) for entry in entries
        }
        proxied = [
            _proxied(entry.tool, entry.name, self._call, self._originals[entry.name])
            for entry in entries
        ]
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

    @property
    def host_tools(self) -> frozenset[str]:
        """Names of tools that execute in the host process, not the guest."""
        return self._host_tools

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
                from microsandbox import (
                    Network,
                    NetworkProfile,
                    SandboxNotFoundError,
                    Volume,
                )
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
            name = self._name
            assert name is not None
            if (
                self._name_supplied
                and not self._ephemeral
                and not self._options.get("replace")
            ):
                try:
                    self._handle = await Microsandbox.get_running(name)
                except SandboxNotFoundError:
                    pass
                else:
                    return self._handle
            if self._build is not None:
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
            if "registry_auth" not in options and self._build is None:
                auth = self._image_registry_auth(self._image)
                if auth is not None:
                    options["registry_auth"] = auth
            secret_entries, secret_action = _secrets_option(
                self._secrets, self._secret_violation_action
            )
            if secret_entries is not None:
                options["secrets"] = secret_entries
            if secret_action is not None:
                options["secret_violation_action"] = secret_action
            self._handle = await Microsandbox.create(
                name,
                image=self._image,
                volumes=volumes,
                **options,
            )
            return self._handle

    async def aclose(self) -> None:
        """Release the owned microVM according to its persistence settings."""
        await self._stop_owned()
        super().close()

    def close(self) -> None:
        """Close sources and release the owned microVM.

        Ephemeral sandboxes are destroyed. With ``ephemeral=False`` the VM is
        stopped and its state kept; with ``keep_alive=True`` it is left
        running. Inside a running event loop the release is scheduled as a
        task; use ``await aclose()`` when the caller must observe completion.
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
        if not self._owned or self._handle is None or self._keep_alive:
            return
        handle = self._handle
        self._handle = None
        self._prepared = False
        self._guest_paths = []
        self._worker_root = ""
        self._worker_job = None
        self._sent_tools = set()
        self._python = self._python_request
        if self._ephemeral:
            # destroy() stops and removes this exact run, so it cannot delete
            # a same-name replacement.
            await handle.destroy()
        else:
            await handle.stop()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(self, *exc_info: object) -> None:
        await self.aclose()

    # -- call path ---------------------------------------------------------

    async def _call(self, func: Any, kwargs: dict[str, Any], name: str) -> Any:
        """Run a tool in the guest, or in the host process when it cannot cross."""
        if name in self._host_tools:
            if inspect.iscoroutinefunction(func):
                return await func(**kwargs)
            value = await asyncio.to_thread(func, **kwargs)
            if inspect.isawaitable(value):
                return await value
            return value
        return await self._invoke(func, kwargs, name)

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
    "Build",
    "Mount",
    "Provisioning",
    "Registry",
    "Sandbox",
    "SandboxError",
    "SandboxToolError",
    "Secret",
    "_docker_registry_auth",
    "_exact_pin",
    "_pin_requirement",
    "_registry_host",
]
