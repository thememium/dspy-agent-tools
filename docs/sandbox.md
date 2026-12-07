# Sandbox

`Sandbox` turns any tool catalog into tools that run inside a
[microsandbox](https://docs.microsandbox.dev/getting-started/introduction)
microVM. The host keeps each tool's name, description, and JSON schema, so
DSPy still sees ordinary `dspy.Tool` objects. The body of every call is
serialized with `cloudpickle`, written into the guest, executed by the guest's
Python interpreter, and returned as a pickled result.

```python
import dspy
from dspy_agent_tools import Sandbox, bash_exec, read_file, write_file

tools = Sandbox(
    [bash_exec, read_file, write_file],
    image="python:3.13",
    path="./project",
    mounts=["./data"],
)

agent = dspy.ReActV2("question -> answer", tools=tools)
```

Install the optional extra on the host:

```bash
uv add "dspy-agent-tools[sandbox]"
```

The image only needs a Python interpreter that matches the host. Everything
else is provisioned on the first call: `cloudpickle`, the host's
`dspy_agent_tools` source, the package's dependencies pinned to the versions
installed on the host, and any extra packages or setup commands you supply.

## Python version

`Provisioning(python="auto")` (the default) probes `python{major}.{minor}`,
`python3`, and `python`, and selects the first interpreter whose version
equals the host's (`sys.version_info[:2]`, the version running DSPy). If none
matches, the first tool call raises `SandboxError` before any tool runs:

```text
Sandbox guest needs Python 3.13 to match the host; found python3 (3.12).
```

The default image is derived from the host version
(`mirror.gcr.io/library/python:3.13-slim` on Python 3.13), so the default image
and host always agree. Pass an explicit interpreter with
`Provisioning(python="/usr/bin/python3")` (verified the same way), or set
`Provisioning(allow_python_mismatch=True)` to accept the first interpreter
that responds.

## Provisioning

On the first call the wrapper:

1. runs every `setup` shell command in the workspace — use this for
   `apt-get`/`apk`/`pip` steps, compilers, ripgrep, or even installing Python
   itself;
2. resolves the guest Python as described above;
3. uploads its `cloudpickle` and the exact host `dspy_agent_tools` source as
   zip files and prepends them to `sys.path`;
4. installs system packages for the detected tool families (see below);
5. pip-installs the package's core requirements pinned to the host versions
   (`rgapi==...`, `tree-sitter-language-pack==...`, and so on), plus extras
   inferred from the wrapped tools (`mcp`, `browser`, `dbos`);
6. pip-installs any `packages` you provide.

```python
from dspy_agent_tools import Provisioning, Sandbox

tools = Sandbox(
    [bash_exec, read_file],
    image="ubuntu:24.04",
    path="./project",
    provisioning=Provisioning(
        setup=[
            "apt-get update",
            "apt-get install -y python3.13 python3.13-venv ripgrep",
        ],
        packages=["pandas==2.3.3"],
        extras=["mcp"],
    ),
)
```

Pin guest dependencies to the host with `packages` for anything beyond the
package's own requirements. `Provisioning(install_package=False)` skips the
source upload; `install_dependencies=False` skips the pip install; `extras`
adds an optional extra explicitly. Pinning top-level requirements keeps the guest API
compatible with the host, which matters for packages whose major versions
change behavior (for example `tree-sitter-language-pack`).

Provisioning is idempotent, so a guest that is already provisioned pays almost
nothing: the system-package step first asks the image's package manager
whether every package is installed, and the pip step checks the pinned
distributions with `importlib.metadata` before running pip. This makes
restored snapshots and prebuilt images fast without extra flags. Use
`await tools.prepare()` to run provisioning without invoking a tool, for
example before capturing a snapshot of the installed Chromium and Python
packages:

```python
tools = Sandbox(Browser(), image="python:3.13-slim", path=".")
await tools.prepare()
await tools.sandbox.snapshot("browser-cache", initial_checkpoint="ready")

# Later runs
from microsandbox import Sandbox as MicroVM, Snapshot, Volume

head = await (await Snapshot.get("browser-cache")).head()
vm = await MicroVM.restore(
    head, name="browser", workdir="/workspace", volumes={"/workspace": Volume.bind(".")}
)
tools = Sandbox(Browser(), sandbox=vm, path=".")
```

## MCP and CLI

`MCP(...)` and `CLI(...)` tools cross into the guest like any other tool.

- `MCP(...)`: the host session is used only to discover the tool list and
  schemas. The serialized call carries the transport rather than the live
  session, and the guest opens its own session on first use. With
  `command=...` the server process starts in the guest, so install its
  runtime and dependencies in the image; a host `cwd` is not valid at the
  same path in the guest. With `url=...` the guest connects directly, so
  allow the endpoint with `network=True` or a policy. The transport arguments
  (`env`, stdio argv, headers) are serialized into the guest, so sandboxed
  code can read them; use `secrets=` placeholders for credentials sent to an
  allowed host. Custom `transport=` factories and `http_client_factory=`
  values must be serializable.
- `CLI(...)`: the executable runs in the guest. Install it with `setup` or
  `packages`, and leave `cwd` unset so commands run in the mounted workspace.
  A host path passed to `CLI(cwd=...)` is not valid at the same location in
  the guest.

`MCP(...)` still opens one session on the host to discover its tools. Tool
calls in the sandbox use the guest session instead. Call `MCPTools.close()`
after constructing the sandbox if that discovery session must not stay alive.

Tools that cannot cross at all can be named in `host_tools=`; they keep
running in the host process, outside the microVM and `Sandbox(timeout=...)`.
This is an explicit opt-out, not the default:

```python
tools = Sandbox(
    [bash_exec, live_client],
    image="python:3.13",
    host_tools=["live_client"],
)

assert tools.host_tools == {"live_client"}
```

## Network

Tool calls are network-isolated by default (`network=False`). Provisioning
still uses the microVM's default network, then the worker starts in a private
Linux network namespace with only loopback. `web_search`, `web_news`, browser
navigation, and any other tool that needs the internet fail until you opt in:

```python
from dspy_agent_tools import Sandbox, bash_exec, web_search

tools = Sandbox(
    [bash_exec, web_search],
    image="python:3.13",
    network=True,
)
```

`network=True` allows public internet and DNS. A `microsandbox.Network`
instance, a `NetworkProfile`, a profile name (`"public"`, `"private"`,
`"host"`), or a sequence of profiles configures the VM policy directly.
`"none"` disables the VM network entirely, so the image must already contain
the guest dependencies; `"all"` allows everything.

A mapping accepts the fields of `microsandbox.Network` plus the create-time
network options `proxy` and `intercept_tls`. `dns` and `tls` accept their SDK
config objects or mappings:

```python
tools = Sandbox(
    [web_search],
    network={
        "profile": "public",
        "deny_domains": ["ads.example.com"],
        "dns": {"nameservers": ["1.1.1.1"], "query_timeout_ms": 3000},
        "tls": {"bypass": ["*.example.com"]},
        "proxy": "socks5://127.0.0.1:1080",
        "intercept_tls": True,
    },
)
```

Proxy mappings use `{"protocol": "socks5", "address": "127.0.0.1:1080"}`;
`username` and `password_env` add credentials (the password is read from the
host environment). `policy` accepts a `NetworkPolicy`, profile name, or
profile sequence. Unknown keys raise `ValueError`.

A native policy, mapping, or `"none"` also governs provisioning. Allow the
package installs your image needs, or preinstall the guest dependencies and
disable the automatic installs.

With a live `sandbox=` handle, the handle keeps the network it was created
with; the default worker isolation still applies. Pass `network=None` to keep
the handle's network reachable from tool calls. `network` is a top-level
option, not a `sandbox_options` key.

## Secrets

`secrets=` lets the guest use a credential without receiving its value. The
guest sees a placeholder value for an environment variable; microsandbox
replaces it with the host value only for requests to the allowed hosts, at the
network boundary.

```python
from microsandbox import ViolationAction

from dspy_agent_tools import Sandbox, Secret

tools = Sandbox(
    [bash_exec],
    image="python:3.13",
    network=True,
    secrets=[
        Secret(env="GITHUB_TOKEN", allow=["api.github.com"]),
        Secret(
            env="OPENAI_API_KEY",
            allow=["api.openai.com"],
            substitution={"header_fields": ["authorization"]},
        ),
    ],
    secret_violation_action=ViolationAction.BLOCK_AND_LOG,
)
```

`Secret(env=...)` reads the host variable of the same name on the first tool
call; a missing variable raises `SandboxError` before the microVM starts. Pass
`value=` to inline the value instead. `allow` lists the hosts that may receive
the real value; `allow_placeholder_for` permits the unchanged placeholder on
additional hosts, and `placeholder` overrides the guest variable name.

Mappings accept the same fields, with `env_var`, `allowed_hosts`, and
`passthrough` as aliases:

```python
tools = Sandbox(
    [bash_exec],
    image="python:3.13",
    network=True,
    secrets={"env": "GITHUB_TOKEN", "allow": ["api.github.com"]},
)
```

A native `microsandbox.Secret.env(...)` entry works too. `substitution`
accepts a `microsandbox.SecretSubstitution` or a mapping with `headers`,
`header_fields`, `query`, and `body`. Per-secret `violation_action=` overrides
`secret_violation_action=`. Header substitution is enabled by default; query
and body substitution are off. Prefer `header_fields` over substituting in
every header, since an allowed endpoint could reflect another header back to
the guest.

Tool calls are network-isolated by default, so the allowed hosts must be
reachable as well: pass `network=True` or a policy that permits them. Secret
rules decide where credential substitution happens, not whether the guest can
open the connection.

With `sandbox=` the handle's network and secrets are caller-configured.
`secrets` and `secret_violation_action` are reserved `sandbox_options` keys,
and passing either with a live handle raises `ValueError`.

The SDK stores the resolved value in the host-side sandbox configuration;
stopping the sandbox does not remove it. Keep secrets out of source files and
read them from the host environment.

## System packages

System dependencies are detected from the wrapped tool modules and installed
with the guest's package manager (`apt-get`, `apk`, `dnf`, `microdnf`, or
`yum`):

| Family | Packages |
| --- | --- |
| Bash tools (`dspy_agent_tools.bash`) | `bash`, `curl`, `ca-certificates`, `grep`, `findutils`, `coreutils`, `ripgrep`, `fd` |
| Browser tools (`dspy_agent_tools.browser`) | `chromium`, `ffmpeg`, fonts |

Browser provisioning also:

- pip-installs `pydoll-python`, `dspy`, and `imageio-ffmpeg` (a bundled ffmpeg
  fallback for recording);
- creates `/usr/bin/google-chrome` from the installed Chromium so pydoll's
  hard-coded Linux lookup succeeds;
- falls back to `playwright install --with-deps chromium` when the distro has
  no usable Chromium (for example Ubuntu's snap-only package);
- sets `DSPY_AGENT_TOOLS_SANDBOX=1` for tool calls, which makes the browser
  session add `--no-sandbox` (the microVM is the isolation boundary).

Add your own system packages with
`Provisioning(system_packages=["git", "jq"])` (installed by whichever manager
the image provides). Set `install_system_dependencies=False` in the same
object to skip the automatic family packages while keeping explicit
`system_packages`.

## What gets mounted

`path` is the host folder used as the workspace. It is bind-mounted at the
`workspace=` path (default `/workspace`) and every tool call runs with that
working directory.

`mounts` adds more host folders:

```python
from dspy_agent_tools import Mount, Sandbox

tools = Sandbox(
    [bash_exec],
    image="python:3.13",
    path="./project",
    mounts=[
        "./cache",  # /workspace/cache
        ("./shared", "/shared", True),  # read-only
        Mount("./models", "/models"),
    ],
)
```

Accepted forms are a host path, `(host, guest)`, `(host, guest, readonly)`, or
`Mount(host, guest=None, readonly=False)`. A mount without a guest path goes
under the workspace at `/workspace/<folder name>`. Host paths are resolved and
must be directories; guest paths must be absolute. Duplicate destinations and
collisions with the workspace raise `ValueError`.

`path` defaults to `None`: no host folder is mounted. `/workspace` is still
the working directory, created inside the guest root filesystem and discarded
with the VM; tool writes stay in the sandbox and nothing on the host is
reachable through the workspace. Pass `path="./project"` to bind-mount a host
folder, or extra `mounts` for additional folders.

Absolute string arguments under `path` are rewritten to the guest workspace
(`/Users/me/project/a.py` → `/workspace/a.py`) before serialization.
`rewrite_paths=False` disables that. Relative paths pass through unchanged and
resolve against the workspace.

Tool calls run in a persistent guest worker, not a fresh Python process per
call. Stateful tools therefore keep their state between calls: a `Browser`
session opens Chrome once and reuses the same tabs, cookies, and page across
`browser_open`, `browser`, and `browser_snapshot`. The worker is created after
provisioning and stops with the sandbox. `Sandbox(timeout=...)` caps each call;
an overrun raises `SandboxError`.

## Supplying a sandbox

Use `image=` for an OCI reference, `dockerfile=`/`build=` for a local build, or
`sandbox=` for a live `microsandbox.Sandbox`:

```python
from microsandbox import Sandbox as MicroVM

vm = await MicroVM.create("worker", image="python:3.13")
tools = Sandbox([bash_exec], sandbox=vm, path="./project")
```

With `image=` or a Dockerfile the wrapper creates the VM lazily on the first
tool call and owns its lifecycle. The default image is
`mirror.gcr.io/library/python:{host major}.{host minor}-slim`, which matches
the host Python. `image=` also accepts a `microsandbox.ImageSource` from
`Image.oci(...)`, `Image.bind(...)`, or `Image.disk(...)`.

Owned VMs pass the wrapper's settings directly as `microsandbox.Sandbox.create`
keyword arguments: `ephemeral=True` (the default; `ephemeral=False` keeps
stopped state) and `workdir=workspace`, and `sandbox_options=` forwards the
rest (`cpus`, `memory`, `max_memory`, `ports`, `max_duration`, `idle_timeout`,
`detached`, and so on). Use the top-level `network=` option for network policy.
`image`, `volumes`, `ephemeral`, `network`, `secrets`,
`secret_violation_action`, `registry_auth`, `registry_insecure`, and
`registry_ca_certs` are reserved because the wrapper manages them.

With a live handle, mounts and the image are the caller's responsibility.
Passing `mounts` together with a live handle raises `ValueError`, because
microsandbox fixes mounts at creation time. `sandbox=` accepts only the live
handle; pass `image=` for a reference. `image=` does not accept a live handle:
passing one raises `TypeError` and points at `sandbox=`.

## Dockerfiles

Pass `dockerfile=` instead of `image=` to build an image locally and import it
into microsandbox's cache. For anything beyond the Dockerfile path, pass a
`Build` object:

```python
from dspy_agent_tools import Build, Sandbox

tools = Sandbox(
    [bash_exec, read_file],
    build=Build(
        dockerfile="./docker/Dockerfile",
        context=".",
        args={"UV_VERSION": "0.13"},
        target="runtime",
        platform="linux/arm64",
        no_cache=True,
    ),
    path="./project",
)
```

`dockerfile="..."` is shorthand for `Build(dockerfile="...")` and cannot be
combined with `build=`.

### Bundled default image

`Build.default()` builds a guest image from the recipe shipped with the
package. It selects the host's Python major/minor, installs the bash/search
system tools, and pins the host's installed core dependency versions:

```python
from dspy_agent_tools import Build, Sandbox

tools = Sandbox(
    [bash_exec, bash_ripgrep, bash_find, read_file, write_file],
    build=Build.default(),
    path=".",
    ephemeral=True,
)
```

The first run builds and imports the image; later runs reuse the
content-derived tag and skip `apt`/`pip`, so an ephemeral sandbox prepares in
about a second. Build args are part of the tag: a host package upgrade or a
different host Python builds a fresh image. Import `DEFAULT_DOCKERFILE` to
inspect the recipe or copy it as the starting point for a custom image. The
default covers core requirements; optional extras (for example `browser`) are
still installed by provisioning on first use unless you bake them into a
custom image.

The packaged Dockerfile defaults its `PYTHON_VERSION` arg to `3.13`. Use
`Build.default()` so it fills in the host version and dependency build args;
passing `dockerfile=DEFAULT_DOCKERFILE` directly requires supplying those args
yourself.

On the first call the wrapper:

1. computes a content-derived tag (`dspy-sandbox:<12 hex>`) from the
   Dockerfile, context path, build args, target, and platform;
2. reuses the image when `Image.get(tag)` finds it cached;
3. otherwise runs `docker build`, `docker save`, and `Image.load(..., tag=tag)`;
4. boots the sandbox from that local tag.

`Build(no_cache=True)` skips the microsandbox image cache and Docker's layer
cache. `Build(tag=...)` overrides the derived tag. The tag covers the
Dockerfile bytes, context path, build args, target, and platform; set `tag` or
`no_cache=True` when other context files change. The Docker CLI must be on
`PATH`. A Dockerfile cannot be combined with `image=` or `sandbox=` — the
built image is the sandbox image.

## External registries

Any OCI reference works: Docker Hub, AWS ECR, GCP Artifact Registry, GHCR,
Azure ACR, or a self-hosted registry. Pass `registry=Registry(...)` to set
credentials or TLS. Credentials are resolved in this order:

1. an explicit `Registry(auth=...)`:
   - `(username, password)`
   - `{"username": ..., "password": ...}`
   - a `microsandbox.RegistryAuth`
2. Docker's own configuration when `auth` is `None` (the default):
   - `credHelpers[host]` or `credsStore` (including
     `docker-credential-ecr-login`, `docker-credential-gcloud`, and the Docker
     Desktop/keychain helpers)
   - `auths` entries in `~/.docker/config.json` (honoring `DOCKER_CONFIG`)
3. anonymous access.

```python
from dspy_agent_tools import Registry, Sandbox

# AWS ECR: after `aws ecr get-login-password | docker login ...`
Sandbox([bash_exec], image="123456789.dkr.ecr.us-east-1.amazonaws.com/app:1", path=".")

# GCP Artifact Registry
Sandbox([bash_exec], image="us-docker.pkg.dev/project/repo:1", path=".")

# Explicit credentials
Sandbox(
    [bash_exec],
    image="registry.example.com/app:1",
    registry=Registry(auth=("user", "password")),
    path=".",
)

# Plain-HTTP self-hosted registry
Sandbox(
    [bash_exec],
    image="localhost:5050/app:1",
    registry=Registry(
        insecure=True,
        ca_certs=[b"-----BEGIN CERTIFICATE-----..."],
    ),
    path=".",
)
```

`registry`, `image`, and the reserved `sandbox_options` keys are mutually
exclusive where they overlap: pass pull settings through `Registry(...)`, not
`sandbox_options`. `sandbox_options` carries the remaining
`microsandbox.Sandbox.create` keyword arguments.

## Full SDK access

`await tools.ensure_sandbox()` returns the live
`microsandbox.Sandbox`, creating it if necessary. `tools.sandbox` returns the
same handle once created (and `None` before). The handle exposes the rest of
the Python SDK — commands and execution, SSH, the filesystem API, volumes,
services, networking and proxies, vsock, secrets, snapshots, images, and the
agent client:

```python
vm = await tools.ensure_sandbox()
output = await vm.exec("uname", ["-a"])
raw = await vm.fs.read("/workspace/result.txt")
```

`Sandbox.create` configuration you need beyond `image`, `name`, `mounts`, and
`workspace` goes through `sandbox_options`; everything available on the
returned handle is reachable directly.

## Lifecycle

An owned VM is released by `await tools.aclose()`, `async with`, or
`tools.close()`, according to its persistence settings:

- `ephemeral=True` (the default) destroys the run and its state. Cleanup calls
  `Sandbox.destroy()`, which stops and removes that exact run, so it cannot
  delete a same-name replacement.
- `ephemeral=False` stops the run and keeps its state. Give it a `name`; a
  later `Sandbox` with that name and `ephemeral=False` starts the preserved VM
  and reuses it, skipping provisioning probes that already pass. Use
  `sandbox_options={"replace": True}` to discard the state and create a fresh
  VM.
- `keep_alive=True` leaves the VM running when the wrapper closes. It implies
  `ephemeral=False` and sets `detached=True`, so the VM survives the host
  process. Passing `ephemeral=True` explicitly is rejected.

`close()` releases immediately when no event loop is running; inside a loop it
schedules the release as a task. A supplied handle is never stopped or
destroyed.

```python
tools = Sandbox(
    [bash_exec],
    image="python:3.13",
    path=".",
    name="worker",
    keep_alive=True,
)
...  # use the tools
tools.close()  # the microVM is still running

from microsandbox import Sandbox as MicroVM

vm = await MicroVM.get_running("worker")  # attach, or start if stopped
tools = Sandbox([bash_exec], sandbox=vm, path=".")
```

For stopped-but-preserved state, use `ephemeral=False` without `keep_alive`.
Closing stops the VM; constructing another wrapper with the same name starts
and reuses it:

```python
tools = Sandbox(
    [bash_exec], image="python:3.13", path=".", name="worker", ephemeral=False
)
await tools.prepare()
tools.close()  # stopped, state preserved

# Next process: same configuration, same name
tools = Sandbox(
    [bash_exec], image="python:3.13", path=".", name="worker", ephemeral=False
)
await tools.prepare()  # starts the preserved VM; provisioned packages remain
```

`MicroVM.get_running(name)` and `MicroVM.start(name)` remain useful when you
want to attach a live handle explicitly. Add
`sandbox_options={"replace": True}` to recreate a stale preserved VM instead
of reusing it. `keep_alive` only controls the wrapper's cleanup; it does not
prevent an explicit `await tools.sandbox.stop()` or `destroy()`.

```python
async with Sandbox([bash_exec], image="python:3.13", path=".") as tools:
    ...  # ephemeral microVM stops and is removed on exit
```

## Toolbox integration

`Sandbox` is a `Toolbox` subclass, so it can be passed directly to an agent or
nested in a discovery catalog:

```python
from dspy_agent_tools import Toolbox

# Direct wrapper
catalog = Sandbox([bash_exec, read_file], image="python:3.13", path=".")

# Progressive discovery over the sandboxed tools
catalog = Toolbox(
    [bash_exec, read_file],
    image="python:3.13",
    path=".",
    mode="search",
)

# Equivalent nesting
catalog = Toolbox(Sandbox([bash_exec, read_file], image="python:3.13", path="."))
```

`mode="search"` returns text results; `mode="code"` returns structured results
for `dspy.RLM`. Discovery calls still execute the underlying tool in the
guest.

## Errors

A tool that raises in the guest produces `SandboxToolError` with the remote
traceback in `.remote_traceback` and the exception text in `.error`. Failures
to serialize a call, start the guest bootstrap, or read its result raise
`SandboxError`.

## Integration test

`tests/sandbox/test_integration.py` starts a real microVM, executes wrapped
tools in it, verifies the uploaded `cloudpickle`, and checks remote error
propagation. It is skipped by default:

```bash
uv run poe test-integration
# equivalent:
DSPY_AGENT_TOOLS_SANDBOX_INTEGRATION=1 uv run pytest tests/sandbox/test_integration.py
```

Override the image with `DSPY_AGENT_TOOLS_SANDBOX_IMAGE` (default
`mirror.gcr.io/library/python:3.13-slim`, Google's public pull-through cache).
The test exercises automatic provisioning, package injection, and a real
`read_file` tool call. A separate opt-in test installs Chromium/ffmpeg and
opens a page:

```bash
uv run poe test-integration-browser
```

The first run installs Chromium/ffmpeg and pip dependencies, then captures a
microsandbox snapshot of the provisioned guest. Later runs restore that
snapshot, so only the first run is network-heavy. The cache key includes the
microsandbox version, the image, and the host Python version. The snapshot
reports the full virtual disk size (about 4 GiB for this image). Disable it
with `DSPY_AGENT_TOOLS_SANDBOX_BROWSER_SNAPSHOT=0`; clear it with:

```bash
uv run msb snapshot list
uv run msb snapshot remove dspy-browser-<key>:ready
```

Point `DSPY_AGENT_TOOLS_SANDBOX_IMAGE` at Docker Hub with
`msb registry login` if you prefer the upstream image.

A Dockerfile build is covered by:

```bash
uv run poe test-integration-docker
```
