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
    sandbox="python:3.13",
    path="./project",
    mounts=["./data"],
)

agent = dspy.ReActV2("question -> answer", tools=tools)
```

Install the optional extra on the host:

```bash
uv add "dspy-agent-tools[sandbox]"
```

The guest image needs:

- a Python interpreter (default `python3`),
- every module and dependency used by the wrapped tools (for example
  `dspy-agent-tools` itself).

The wrapper uploads its own pure-Python `cloudpickle` into `/tmp` on the first
call and prepends that zip to the guest's `sys.path`. The image does not need
`cloudpickle`, `pip`, or network access.

## What gets mounted

`path` is the host folder used as the workspace. It is bind-mounted at
`workspace` (default `/workspace`) and every tool call runs with that working
directory.

`mounts` adds more host folders:

```python
from dspy_agent_tools import Mount, Sandbox

tools = Sandbox(
    [bash_exec],
    sandbox="python:3.13",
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

Absolute string arguments under `path` are rewritten to the guest workspace
(`/Users/me/project/a.py` → `/workspace/a.py`) before serialization.
`rewrite_paths=False` disables that. Relative paths pass through unchanged and
resolve against the workspace.

## Supplying a sandbox

`sandbox=` accepts either an OCI image reference or a live
`microsandbox.Sandbox`:

```python
from microsandbox import Sandbox as MicroVM

vm = await MicroVM.create("worker", image="python:3.13")
tools = Sandbox([bash_exec], sandbox=vm, path="./project")
```

With an image reference (`"python:3.13"`, the default), the wrapper creates
the VM lazily on the first tool call and owns its lifecycle. It also accepts
`name=`, `sandbox_options=` (extra fields for `Sandbox.create`, such as
`cpus`, `memory`, `network`, `secrets`, `ports`, or `services`), `python=`, and
`timeout=`.

With a live handle, mounts and the image are the caller's responsibility.
Passing `mounts` together with a live handle raises `ValueError`, because
microsandbox fixes mounts at creation time.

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

An owned VM is stopped and removed by `await tools.aclose()`, `async with`, or
`tools.close()`. `close()` runs the stop immediately when no event loop is
running; inside a loop it schedules the stop as a task. A supplied handle is
never stopped.

```python
async with Sandbox([bash_exec], sandbox="python:3.13", path=".") as tools:
    ...  # microVM stops on exit
```

## Toolbox integration

`Sandbox` is a `Toolbox` subclass, so it can be passed directly to an agent or
nested in a discovery catalog:

```python
from dspy_agent_tools import Toolbox

# Direct wrapper
catalog = Sandbox([bash_exec, read_file], sandbox="python:3.13", path=".")

# Progressive discovery over the sandboxed tools
catalog = Toolbox(
    [bash_exec, read_file],
    sandbox="python:3.13",
    path=".",
    mode="search",
)

# Equivalent nesting
catalog = Toolbox(Sandbox([bash_exec, read_file], sandbox="python:3.13", path="."))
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
Point it at Docker Hub with `msb registry login` if you prefer the upstream
image.
