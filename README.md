<a name="readme-top"></a>

<div align="center">
  <h3 align="center">DSPy Agent Tools</h3>

  <p align="center">
    A ready-made toolbox of Python functions for DSPy agents.
    <br />
    <a href="#table-of-contents"><strong>Explore the Documentation »</strong></a>
    <br />
    <a href="https://github.com/thememium/dspy-agent-tools/issues">Report Bug</a>
    ·
    <a href="https://github.com/thememium/dspy-agent-tools/issues">Request Feature</a>
  </p>
</div>

<!-- TABLE OF CONTENTS -->

<a name="table-of-contents"></a>

<details>
  <summary>Table of Contents</summary>
  <ol>
    <li><a href="#about">About</a></li>
    <li><a href="#quick-start">Quick Start</a></li>
    <li><a href="#durable-execution">Durable Execution</a></li>
    <li><a href="#policy-enforcement">Policy Enforcement</a></li>
    <li><a href="#usage">Usage</a></li>
    <li><a href="#tool-reference">Tool Reference</a></li>
    <li><a href="#development">Development</a></li>
    <li><a href="#contributing">Contributing</a></li>
    <li><a href="#license">License</a></li>
  </ol>
</details>

<!-- ABOUT -->

## About

DSPy Agent Tools is a library of **tool functions** for
[DSPy](https://dspy.ai) agents. Every tool is a plain, type-hinted Python
function with a tool-optimized docstring, so you can hand them straight to
`dspy.ReAct` or `dspy.RLM` — no adapters, no wrappers.

Core tools, optional bridges, and progressive discovery:

- **Bash** — shell execution, file search, directory listing, and URL fetching
- **Files** — read, write, and edit with snapshot guards and tree-sitter addressing
- **Search** — web and news search with engine failover and explicit status
- **CLI** — shell-free typed facade over any executable; discovery or explicit `Command` tools. See [docs/cli.md](docs/cli.md).
- **MCP** (optional) — local stdio or remote HTTP/SSE servers as `dspy.Tool`s. See [docs/mcp.md](docs/mcp.md).
- **Skills** — Agent Skills folders as progressive-disclosure tools. See [docs/skills.md](docs/skills.md).
- **Patch** — add tools to a built agent and inject one guidance section per tool family. See [docs/patch.md](docs/patch.md).
- **Browser** (optional) — headless Chrome as one `dspy.Tool` list, with optional recording and search. See [docs/browser.md](docs/browser.md).
- **Toolbox** — mix MCP servers, tools, and functions; optional progressive discovery.
- **Sandbox** (optional) — run a tool catalog inside a microsandbox microVM, with bind mounts and a workspace. See [docs/sandbox.md](docs/sandbox.md).
- **Durable** (optional) — wrap an agent, tool, or function in a DBOS workflow with checkpointed LLM/tool calls, persisted human approvals, queues, and schedules. See [docs/durable.md](docs/durable.md).
- **Policy** (optional) — load Dogwood policy files and enforce them before tools execute, with trusted sessions, shadow mode, audit events, and a provider-neutral backend protocol. See [docs/policy.md](docs/policy.md).

Tools are just Python functions, exactly as
[DSPy's docs describe](https://dspy.ai/current/getting-started/react-and-tools/#tools-are-just-python-functions):
DSPy reads the name, type-hinted parameters, and docstring of each function to
assemble the instructions it sends to the LM. These docstrings are written for
that purpose — each one tells the model WHAT the tool does, WHEN to use it
instead of a sibling tool, and HOW to pass arguments.

Requires **Python 3.13+**; run agents with **DSPy 3.1+**. The `[browser]` extra
installs DSPy; `[mcp]` requires **DSPy 3.4.1+** for its MCP result conversion API;
`[sandbox]` adds `microsandbox` and `cloudpickle`. `[all]` installs every
optional bridge at once.

<p align="right">(<a href="#readme-top">back to top</a>)</p>

<!-- QUICK START -->

## Quick Start

### Install

Install dspy-agent-tools with uv (recommended):

```bash
uv add dspy-agent-tools
```

Or with pip:

```bash
pip install dspy-agent-tools
```

### Optional Installs

The browser and MCP bridges are optional extras. Importing `Browser` or `MCP`
works without them; calling either raises `ImportError` with the install hint.

```bash
uv add 'dspy-agent-tools[browser]'
# or: pip install 'dspy-agent-tools[browser]'
```

`Browser()` drives an installed Chrome headless through pydoll; no separate
browser download is needed. Recording uses `ffmpeg` from `PATH`; install the
extra to bundle one, otherwise `browser_record_start` returns an error:

```bash
uv add 'dspy-agent-tools[ffmpeg]'
# or: pip install 'dspy-agent-tools[ffmpeg]'
```

The MCP bridge pulls in DSPy, `httpx2`, and MCP SDK 2.x:

```bash
uv add "dspy-agent-tools[mcp]"
```

<a name="durable-execution"></a>

`Durable` turns an existing DSPy agent into a DBOS workflow: predictor and
tool calls become checkpointed steps, so a crashed process resumes from the
last completed operation instead of paying for the same LLM and tool calls
again.

```bash
uv add "dspy-agent-tools[dbos]"
```

See [docs/durable.md](docs/durable.md) for configuration, captured inputs and
outputs, the workflow and step decorators, human approvals, workers, queues,
schedules, run control, and what is and is not checkpointed.

<a name="policy-enforcement"></a>

`Policy` loads Dogwood (`.dw`) policy files and authorizes the exact tool call
before it executes. Wrapping preserves signatures, defaults, docstrings, and
`dspy.Tool` schemas; sync and async tools work unchanged.

```bash
uv add "dspy-agent-tools[policy]"
```

```python
import dspy
from dspy_agent_tools import (
    Policy,
    read_file,
    edit_file,
    delete_file,
)

policy = Policy(
    directory="./policies",
    tools=[read_file, edit_file, delete_file],
)

agent = dspy.RLM("task -> answer", tools=policy)
agent(task="Refactor the authentication service")
```

`Policy` accepts `directory=`, `files=[...]`, or `source=` with `policy_schema=`.
The wrapped tools are available as `policy.tools`, and the policy itself is
iterable, so it can be passed directly as `tools=policy`. `Toolbox(..., policy=policy)`
remains available when you want progressive discovery or `mode="code"`.

Trusted identity can also be supplied directly:

```python
policy = Policy(
    directory="./policies",
    tools=[read_file, edit_file, delete_file],
    session="conversation-1",
    session_principal="developer-42",
    session_resource="workspace-7",
    tenant_id="tenant-a",
)
```

`session=` also accepts a `PolicyScope` or an existing `PolicySession`. A
`PolicySession` is reused directly: its trusted scope and backend state are
shared, and `Policy.close()` does not close it. `session_id=`,
`session_principal=`, `session_resource=`, `tenant_id=`, and `scope=` are the
other constructor forms.

Open a session once and reuse it across policies without a `with` block:

```python
session = policy.open_session(
    "conversation-1",
    principal="developer-42",
    resource="workspace-7",
)
try:
    first = Policy(directory="./policies", tools=[read_file], session=session)
    second = Policy(directory="./policies", tools=[edit_file], session=session)
    first.tools[0]()
    second.tools[0]()
finally:
    session.release()  # or policy.close_session(session)
```

The owner policy keeps the session alive; borrowed policies do not close it.

The constructors install a local single-user scope, so no session block is
needed. For production identity, pass `scope=PolicyScope(...)` (or
`default_scope=...`) or use `policy.session(...)` around calls that need
per-conversation isolation. Pass `default_scope=None` to require an explicit
session and fail closed otherwise.

`on_denied="return"` returns a structured observation instead of raising.
`mode="log_only"` records `would_have_denied` and lets the call proceed while
you review a rollout. The default is `mode="enforce"`. Backend failures fail
closed. Pass `audit="./policy-audit.jsonl"` for policy-grade JSONL events.

Policy integrates with durable execution and human approval:

```python
from dspy_agent_tools import Durable, Policy, Toolbox, delete_file

policy = Policy.from_directory("./policies")
approved = policy.require_human(delete_file, message="Delete the workspace?")
agent = Durable(
    dspy.RLM("task -> answer", tools=Toolbox([approved], policy=policy)),
    name="operator",
    policy=policy,
    policy_principal="developer-42",
    policy_resource="workspace-7",
)
```

The durable session id is the stable workflow id. Policy tool steps checkpoint
their request, decision, and outcome evidence; recovery replays completed
requests into a fresh backend, verifies the recorded decision, and fails closed
on policy, mode, backend, or scope changes. Approval always happens before
authorization. The backend protocol is independent of Dogwood: pass a backend
object or publish a `dspy_agent_tools.policy.backends` entry point to add
another engine without changing tool code. See [docs/policy.md](docs/policy.md)
for sessions, bundle manifests, Durable/Human details, Dogwood caveats, audit
behavior, concurrency, and a provider example.

MCP servers can be protected at connection time or at discovery:

```python
from dspy_agent_tools import MCP, Policy, Toolbox

policy = Policy.from_directory("./policies")
files = MCP(
    command="npx",
    args=["-y", "@modelcontextprotocol/server-filesystem", "/tmp"],
    policy=policy,
)
catalog = Toolbox(MCP(url="https://example.com/mcp"), mode="search", policy=policy)
```

`policy.wrap(MCP(...))` preserves the live session and exact MCP catalog
entries. Newly advertised server tools require a new connection; unknown names
resolved through `Toolbox` are denied.

To install every optional bridge at once, use `all` (browser, durable execution, ffmpeg, MCP, and policy enforcement):

```bash
uv add 'dspy-agent-tools[all]'
# or: pip install 'dspy-agent-tools[all]'
```

Ready to build an agent? [Usage](#usage) shows complete `dspy.ReAct` and
`dspy.RLM` examples.

<!-- USAGE -->

## Usage

### With dspy.ReAct

`dspy.ReAct` runs an agentic reasoning loop over your tools. Pick the tools
the agent should see — a coding agent might get the file and shell tools, a
research agent the search and fetch tools:

```python
import dspy
from dspy_agent_tools import (
    web_search,
    bash_fetch,
    bash_curl,
    web_news,
)

researcher = dspy.ReAct(
    "question -> answer, sources",
    tools=[web_search, web_news, bash_fetch, bash_curl],
    max_iters=8,
)

result = researcher(question="What changed in DSPy 3.1?")
print(result.answer)
```

Each tool is presented to the LM by name, docstring, and parameters. The
docstrings shipped in this package are already tuned for that presentation —
they steer the model toward the right tool (e.g. `bash_fetch` for readable
pages, `bash_curl` for raw API responses).

### With dspy.RLM

`dspy.RLM` executes model-written Python in a sandboxed REPL and hands the
model the same functions to call from inside its code:

```python
import dspy
from dspy_agent_tools import (
    bash_exec,
    bash_ripgrep,
    bash_find,
    read_file,
    write_file,
    delete_file,
    edit_file,
)

coder = dspy.RLM(
    "task -> summary",
    tools=[
        bash_exec,
        bash_ripgrep,
        bash_find,
        read_file,
        write_file,
        delete_file,
        edit_file,
    ],
    max_iters=20,
)

result = coder(task="Rename the class SessionManager to Session across the repo")
```

### With the headless browser

`Browser()` returns the core browser toolset as one list of `dspy.Tool`
objects. Chrome starts on the first browser tool call:

```python
import dspy
from dspy_agent_tools import Browser

browser_tools = Browser()
agent = dspy.ReAct(
    "task -> result",
    tools=browser_tools,
    max_iters=12,
)

result = agent(task="Open https://example.com and summarize the page")
browser_tools.close()
```

For cleanup even if the agent raises an exception, call `browser_tools.close()`
in a `finally` block or use `with Browser() as browser_tools:`. Otherwise, the
session is cleaned up at normal interpreter exit. See
[browser lifecycle](docs/browser.md#browser-lifecycle) for examples.

`Browser(include_search=True)` appends `web_search` for research agents, and
`Browser(include_recording=True)` adds video recording. The individual
functions remain available when you want a hand-picked list.

For a server that needs one browser per user or session, bind the tool list to
a session:

```python
from dspy_agent_tools import Browser, BrowserSession

session = BrowserSession()
tools = Browser(session=session)  # or session.tools()
tools.close()  # stops this session only
```

See [docs/browser.md](docs/browser.md) for actions, snapshots and refs, tabs,
network capture, cookies and profiles, video recording, and URL policy.

### With a coding agent

A full coding-agent toolbox, all in one import:

```python
from dspy_agent_tools import (
    bash_exec,
    bash_curl,
    bash_fetch,
    bash_find,
    bash_find_batch,
    bash_glob,
    bash_glob_batch,
    bash_ls,
    bash_ripgrep,
    bash_ripgrep_batch,
    delete_file,
    edit_file,
    read_file,
    write_file,
    web_news,
    web_search,
)
```

### With MCP servers

`MCP` starts a server, converts every tool it advertises into a `dspy.Tool`,
and returns them as an `MCPTools` list. Use `command=` for a local stdio server
or `url=` for Streamable HTTP; `transport="sse"` selects legacy HTTP+SSE, and
`transport=<factory>` takes any custom async transport.

```python
import dspy
from dspy_agent_tools import MCP, bash_exec

files = MCP(
    command="npx",
    args=["-y", "@modelcontextprotocol/server-filesystem", "/tmp"],
)

agent = dspy.ReAct(
    "question -> answer",
    tools=files + [bash_exec],  # mix MCP tools with regular ones
)

result = agent(question="List the files inside /tmp")
print(result.answer)
```

Remote servers use the same wrapper:

```python
hosted = MCP(
    url="https://example.com/mcp",
    headers={"Authorization": "Bearer <token>"},
)
```

`MCPTools` is a `list` subclass, so it composes with other tools; it is also a
context manager with `.close()`. `agent(...)` works synchronously and
`await agent.acall(...)` runs fully asynchronously. See
[docs/mcp.md](docs/mcp.md) for transport selection, result modes, startup
retries, HTTP options, and lifecycle.

### With any CLI

`CLI` wraps an executable that has no MCP server. By default it exposes a
two-tool discovery facade (`get_command_help`, `run_command`) and reads the
program's own help on demand; `include_search=True` adds `search_commands`,
and `commands=[Command(...)]` defines typed tools explicitly instead.

```python
import dspy
from dspy_agent_tools import CLI, bash_exec

gh = CLI("gh")
agent = dspy.ReAct("question -> answer", tools=gh + [bash_exec])

worker = dspy.RLM("task -> report", tools=CLI("docker", mode="code"))
```

Discovery starts on the first tool call; help pages are cached, and
`tools.refresh()` drops them. Only the configured executable is reachable and
no shell is involved. See [docs/cli.md](docs/cli.md) for the tool set,
discovery budget, help and JSON probing, execution options, and explicit
`Command`/`Argument`/`Option` definitions.

### With Agent Skills

`Skills` loads folders that follow the [Agent Skills
specification](https://agentskills.io/specification) — the same `SKILL.md`
folders Claude Code, Codex, and other clients use. Each immediate subdirectory
with a `SKILL.md` is discovered at startup, so only its name, description, and
declared `allowed-tools` enter the model context; the body loads when the agent
activates the skill.

```python
import dspy
from dspy_agent_tools import Skills, bash_exec

skills = Skills("~/.agents/skills", ".agents/skills")

agent = dspy.ReAct("question -> answer", tools=skills + [bash_exec])
worker = dspy.RLM("task -> report", tools=Skills("./skills", mode="code"))
```

See [docs/skills.md](docs/skills.md) for the skill layout, validation rules,
sandbox for bundled scripts, and every constructor option. See [Patching an
existing agent](#patching-an-existing-agent) to add them to a built agent.

### Patching an existing agent

`Patch(agent, tools=..., guide=None, drop=..., describe=True, policy=None)` extends an agent
that was already built: it adds the tools, removes the ones you revoke, and
rewrites one policy section per tool family in the instructions. It returns the
same agent, so it chains, and it works for `dspy.ReAct`, `dspy.ReActV2`, and
`dspy.RLM`. Settings survive the rebuild — iterations, predictor LMs and
configuration, callbacks, history, the compiled flag, and for `dspy.RLM` its
call budget, sub-LM, and interpreter factory.

Any source works — `Skills(...)`, `MCP(...)`, `CLI(...)`, `Browser()`,
`Toolbox(...)`, `dspy.Tool` objects, or plain functions:

```python
from dspy_agent_tools import CLI, Patch, Skills, bash_exec, read_file

agent = dspy.ReAct("question -> answer", tools=[bash_exec])
Patch(agent, tools=[read_file, Skills("./skills"), CLI("gh")], guide="Never commit.")
```

Guidance goes into the signature docstring (the system message), never into a
new input field: `dspy.ReAct` would turn the field into a required call
argument, and `dspy.RLM` rejects a call that does not supply it. Each section
carries only what a single tool cannot say about itself — which family to reach
for (search, fetch, browser), how it behaves (no shell in a `CLI` command, no
process spawning from the RLM REPL, which gets its own environment section), and
how to load tools on demand (`search_tools` → `call_tool`). Headings list the
tools actually present, under the names they are callable by, so `name_prefix`
shows up as it is. A source can replace its family template by exposing
`family` and `section(tools)` — that is how `Skills` injects the
`<available_skills>` catalog, and why the catalog names the host-command and
URL-reading tools the agent actually has.

| Option | Default | Effect |
| --- | --- | --- |
| `tools` | `()` | Tools to add: `dspy.Tool` objects, plain functions, or lists of either. Adding accumulates across calls. |
| `drop` | `()` | Tools to remove, by name, tool, or function. Unknown names warn and are ignored; a name in both `tools` and `drop`, or an internal tool (ReAct's `finish`, ReActV2's `submit`), raises `ValueError`. Dropping a tool removes its section too. |
| `guide` | `None` | Your own policy, placed before the family sections. Omitted, the agent keeps its last guide; `guide=""` clears it. |
| `describe` | `True` | Inject the family sections. `False` appends tools and `guide` only. |
| `policy` | `None` | Protect every tool the agent holds; later patches reuse it. `policy=False` stops applying it to future additions. |

Everything Patch adds lives in one delimited region and is recomputed on every
call, so repeated patching converges instead of growing the prompt:

```markdown
<!-- dspy-agent-tools:begin -->
Never commit.
## Files — `read_file`
…
<!-- dspy-agent-tools:end -->
```

- Editing `guide` replaces the old copy; it never appends a second one.
- The last guide carries over, so `Patch(agent, tools=read_file, guide="Never
  commit.")` followed by `Patch(agent, tools=bash_exec)` keeps the rule and adds
  the shell section.
- A family you already documented yourself (`## Shell` in your own docstring) is
  skipped, so hand-written policy wins; source sections such as the skill
  catalog are always injected.
- Your own text outside the region is never touched.

`Patch(..., policy=policy)` is runtime enforcement, not guidance: it wraps every
kept tool, remembers the policy for later patches, rebuilds `Toolbox` sources so
leaves are protected, and rejects unsafe combinations such as `Human(tool)`
without a protected leaf or a tool checkpointed before policy wrapping. Use
`policy=False` to stop applying it to future additions. `guide=` remains prompt
text only.

Patching twice with the same arguments changes nothing: the same function is one
tool whether it arrives as a function or a `dspy.Tool`. Two other edges matter:
an agent that already has a *different* tool with an incoming name raises
`ValueError` (pass `name_prefix=...` to the factory that built it), and
`Patch` needs the agent module itself — a `dspy.Predict` or a wrapper such as
`dspy.Retry` raises `TypeError`. Rebuilding replaces the inner predictor, so
few-shot demos from an optimizer are dropped with a warning; patch before
compiling, or recompile afterwards. See [docs/patch.md](docs/patch.md) for the
full family list and how to add a new family.

### Tool discovery with Toolbox

`Toolbox` accepts any mix of MCP servers, `dspy.Tool` objects, and sync or
async Python functions, and flattens nested lists. With no `mode`, it returns
every tool eagerly. With `mode="search"` or `mode="code"`, it keeps the
catalog in-process and exposes three discovery tools instead — useful when
every schema would cost tokens on every turn.

```python
from dspy_agent_tools import MCP, Toolbox, bash_exec, read_file


def lookup_ticket(ticket_id: str) -> dict:
    """Look up one support ticket by its id."""
    ...


catalog = Toolbox(
    [
        MCP(
            url="https://api.githubcopilot.com/mcp/",
            headers={"Authorization": f"Bearer {token}"},
        ),
        bash_exec,
        read_file,
        lookup_ticket,
    ],
    mode="search",
)

agent = dspy.ReActV2("question -> answer", tools=catalog)
```

`mode="search"` returns three tools instead of the whole catalog:

| Tool | Purpose |
| --- | --- |
| `search_tools(query, limit=5)` | BM25 ranking over tool names, descriptions, and parameter names; returns names with their required arguments. |
| `get_tool_details(name)` | Full description and JSON input schema for one tool. |
| `call_tool(name, arguments)` | Runs that tool; MCP calls stay on the live session. |

The catalog stays in the Python process, so only tools the agent searches,
inspects, or calls reach the model. `mode="code"` returns structured results
(`list[dict]` from `search_tools`, `dict` from `get_tool_details`) so
`dspy.RLM` code can compose calls without parsing text:

```python
worker = dspy.RLM(
    "task -> report",
    tools=Toolbox(
        [MCP(url="https://api.githubcopilot.com/mcp/", headers={...}), bash_exec],
        mode="code",
    ),
)
```

#### Search mode vs code mode

Both modes expose the same three discovery tools and the same local BM25
catalog; the difference is who orchestrates the calls and how results move
through the context.

| | `mode="search"` | `mode="code"` |
| --- | --- | --- |
| Agent | `dspy.ReAct` / `dspy.ReActV2` | `dspy.RLM` or another Python-executing agent |
| Return shape | text (`str`) | structured (`list[dict]`, `dict`) |
| Orchestration | One tool per turn | Code can call many tools |
| Intermediate results | Returned as observations | Stay in the REPL unless printed |
| Best for | A few small lookups | Multi-step workflows, loops, large payloads |
| Cost profile | Saves schema tokens; observations still enter context | Saves schema tokens; large results can stay out of context |
| Requirement | None beyond DSPy | A working code interpreter |

Use `mode="search"` when:

- You are building a ReAct-style agent.
- The task needs a few calls with small outputs.
- You want the model to never write or execute code.
- You are unsure which mode to pick — start here.

Use `mode="code"` when:

- You are building an RLM that can write Python.
- The task needs several calls combined with Python logic.
- Results are large and only a summary needs to reach the model.

Skip discovery for small catalogs (roughly fewer than ten tools); the
search/inspect/call round trip can cost more than passing definitions
directly. Omit `mode` for the full load while keeping `Toolbox`'s source
ownership, duplicate-name checks, and `name_prefix` handling.

- Plain functions and `dspy.Tool` instances use DSPy metadata: name,
  docstring, type hints, and defaults.
- Names must be unique case-insensitively; pass `name_prefix="..."` or rename.
  `MCP(..., name_prefix=...)` still works for MCP-side names.
- `Toolbox` owns its sources: `catalog.close()` or `with` stops every MCP
  server; `catalog + [other_tool]` keeps that ownership.
- `MCP` always returns the eager list; pass it to `Toolbox` for discovery.

### Sandbox (`dspy_agent_tools.sandbox`)

| Tool | Use it for |
| --- | --- |
| **`Sandbox`** | Wrap a tool catalog so every call runs inside a microsandbox microVM. Takes `image=` (OCI reference, path, or `ImageSource`), `dockerfile=`/`build=` to build locally, `sandbox=` for a live handle, `path=`/`mounts=` for host folders, `provisioning=` for guest Python/packages/setup, `registry=` for private registries, `secrets=` for credential substitution, plus `network=`, `ephemeral=`, `keep_alive=`, `timeout=`, `host_tools=`, and `sandbox_options=`. |
| **`Build`** | Local Docker build: `Build(dockerfile, context=None, args={}, target=None, platform=None, tag=None, no_cache=False)`. `Build.default()` builds the packaged image recipe for the current host; `DEFAULT_DOCKERFILE` is that recipe. The image tag is content-derived unless supplied. |
| **`Provisioning`** | Guest environment: `Provisioning(python="auto", allow_python_mismatch=False, packages=(), system_packages=(), extras=(), setup=(), install_package=True, install_dependencies=True, install_system_dependencies=True, timeout=600)`. |
| **`Registry`** | Pull credentials and TLS: `Registry(auth=None, insecure=False, ca_certs=())`. `auth=None` reads Docker's config and credential helpers. |
| **`Secret`** | One guest credential: `Secret(env, value=None, allow=(), allow_placeholder_for=(), placeholder=None, require_tls_identity=True, violation_action=None, substitution=None)`. `value=None` reads the host variable of the same name on the first call. |
| **`Mount`** | One bind mount: `Mount(host, guest=None, readonly=False)`. A missing guest path defaults to `/workspace/<folder name>`. |

```python
from dspy_agent_tools import Provisioning, Sandbox

tools = Sandbox(
    [bash_exec, read_file, write_file],
    image="python:3.13",
    path="./project",
    mounts=["./data"],
    provisioning=Provisioning(packages=["pandas"]),
)

# Or let Toolbox add discovery over the same sandboxed tools.
catalog = Toolbox(
    [bash_exec, read_file],
    image="python:3.13",
    path="./project",
    mode="search",
)
```

Tool calls run inside a microVM. The host keeps each tool's schema; the call
is pickled into the guest with `cloudpickle` and executed by the guest's Python.
The first call provisions the guest — an interpreter matching the host, the
`dspy_agent_tools` source, dependencies pinned to the host versions, and
family-specific system packages — so any image with a compatible Python works.
`Build.default()` builds a cached image that skips that first-run install.

`MCP(...)` tools re-open their session inside the guest, so the server and
the calls run in the VM; install the server runtime in the image, and allow
the endpoint with `network=` for remote servers. `CLI(...)` tools execute the
guest's copy of the executable. `host_tools=` is an explicit opt-out for a
tool that cannot cross at all.
Tool calls are network-isolated by default; `network=True` or a policy opts in
for tools such as `web_search` and the browser. `secrets=` passes credentials
as placeholders that microsandbox substitutes at the network boundary. `path`
is mounted at `/workspace` (the `workspace=` option) and is the working
directory. Owned VMs are lazy and ephemeral; `ephemeral=False` with `name=`
preserves state, `keep_alive=True` leaves the VM running, and
`await tools.ensure_sandbox()` exposes the full microsandbox SDK.

See [docs/sandbox.md](docs/sandbox.md) for provisioning order, network
policies, secrets, mounts, lifecycle, registries, Dockerfiles, and errors.

### Batching

`_batch` variants accept `list[dict]` specs with `pattern`, `path`, and
`options`, returning labeled sections with one shared timeout. Use them for
independent lookups to save round trips:

```python
bash_ripgrep_batch(
    [
        {"pattern": r"def main", "path": "src", "options": "-n"},
        {"pattern": "TODO|FIXME", "options": "-n -i"},
    ]
)
```

`bash_find_batch` and `bash_glob_batch` work the same way for path lookups.

### Safety Notes

- `bash_exec` runs arbitrary shell commands with the caller's permissions.
  Sandbox or restrict the agent before giving it that power.
- File tools are guarded by **snapshots**: `read_file` returns a short hash of
  the file's content, and `edit_file`/`write_file`/`delete_file` reject the
  change if the file has changed since it was read, so concurrent edits can't
  be silently overwritten.
- Browser tools drive a real headless Chrome with the caller's network reach,
  and `browser_evaluate` runs arbitrary JavaScript in the page. Treat page
  content as untrusted input, and use one `BrowserSession` per user or session
  on a shared server so cookies and tabs do not leak between callers.
- Non-zero exits, timeouts, and failed transfers are reported inline as
  `"[exit code N]"` / `"[command timed out ...]"` notices rather than raised,
  so an agent can read and recover from failures.
- Skill scripts are sandboxed at the OS level when `bwrap`, `firejail`, or
  `sandbox-exec` is available. Without one they fall back to process
  confinement (allowlisted interpreter, path guard, scrubbed environment,
  timeout), which is not a security boundary — pass `sandbox="required"` when
  skill scripts are untrusted.

<p align="right">(<a href="#readme-top">back to top</a>)</p>

<!-- TOOL REFERENCE -->

## Tool Reference

### Bash (`dspy_agent_tools.bash`)

| Tool | Use it for |
| --- | --- |
| **`bash_exec`** | Run an arbitrary shell command (`command`, `cwd`, `timeout`). The fallback tool for anything without a dedicated tool: builds, tests, git, python snippets. |
| **`bash_ripgrep`** | Search file **contents** with a regex (`pattern`, `path`, `options`). rg-style flags, ripgrep semantics — hidden/gitignored paths skipped by default. |
| **`bash_ripgrep_batch`** | Many content searches in one call. `list[dict]` specs; labeled sections; one shared timeout. |
| **`bash_find`** | Find file/directory **names** with a regex (fd engine). `-e py`, `-t f`, `-d 2`, `-E <glob>`. |
| **`bash_find_batch`** | Many path lookups in one call. |
| **`bash_glob`** | Match paths against a glob — `"*.py"` at any depth, `"src/*.py"` anchored. |
| **`bash_glob_batch`** | Many glob lookups in one call. |
| **`bash_ls`** | List one directory's entries in long format. |
| **`bash_curl`** | Fetch a URL and return the **raw** response body — API JSON, headers, binaries. |
| **`bash_fetch`** | Fetch a web page and return **readable markdown** — nav, ads, cookie banners stripped, title kept. Prefer over `bash_curl` when the goal is reading. |

### Files (`dspy_agent_tools.files`)

| Tool | Use it for |
| --- | --- |
| **`read_file`** | Read a file; returns `(numbered_content, snapshot)`. Quote text WITHOUT the `" N | "` prefixes in later calls. |
| **`write_file`** | Write an entire file; optionally snapshot-guarded. Returns the new snapshot. |
| **`delete_file`** | Delete a file; optionally snapshot-guarded. Refuses directories; a missing path raises `FileNotFoundError`. |
| **`edit_file`** | Edit under snapshot control. Exactly one addressing mode per call: `block="MyClass.method"` (tree-sitter, any language in tree-sitter-language-pack), `start_line`/`end_line` (inclusive 1-based), or `old_text` (exact, must match once; auto-repairs near-misses down to `min_similarity=0.8` and strips pasted line-number prefixes). |

### Search (`dspy_agent_tools.search`)

| Tool | Use it for |
| --- | --- |
| **`web_search`** | Web search across ddgs engines in failover order. Returns `{"query", "results": [{"title", "href", "body"}], "count", "status"}`. `timelimit`: `"d"`, `"w"`, `"m"`, `"y"`, or `None`. |
| **`web_news`** | News search; results add `source` and `date`. Same `timelimit` values and `status` contract. |

`status` is `ok`, `no_results` (engines answered but found nothing), or
`error` (no engine answered; `error` then carries the attempt count). An
engine that returns no results is retried with a fresh client, because ddgs
randomizes its browser profile and a mobile profile can hide results the
parser cannot read. An engine with a transport failure is skipped for the
rest of the search and the next engine is tried. The whole search shares a
45 s budget.

Shared behaviour across the bash tools:

- Output is returned in full (no inline truncation). Redirect to a file, pipe through `head`/`grep`, or slice the returned value when output may be huge.
- Wall time is appended as `(Ns)`.
- Timeouts kill the whole process group and return partial output.
- Bad regexes and unknown flags come back as `[Error]` text instead of raising.

### CLI (`dspy_agent_tools.cli`)

| Tool | Use it for |
| --- | --- |
| **`CLI`** | Return a `CLITools` list for one executable. By default it contains `get_command_help` and `run_command`; `include_search=True` adds `search_commands`; `commands=[...]` returns one typed tool per explicit `Command` and skips discovery. Names are prefixed by `name_prefix` (default: the executable name). |
| **`get_command_help`** | Read one path's usage, subcommands, parsed arguments and flags, JSON help, and fallback raw help. `command=""` returns the root command list. |
| **`search_commands`** | Optional (`include_search=True`): rank command paths by name and description. |
| **`run_command`** | Run one resolved path with raw argv strings. No shell; only the configured executable is reachable. |
| **`Command`** | Define one explicit command: path, tool name, description, `Argument`/`Option` declarations, `fixed` argv, and `ok_codes`. |
| **`Argument`** | Declare a required or optional positional for a `Command`. |
| **`Option`** | Declare a flag or value option for a `Command`, including repeatable flags and choices. |
| **`CLITools`** | `list` subclass with `.refresh()`, which drops cached help pages in discovery mode. |

`mode="search"` returns text for `dspy.ReAct`; `mode="code"` returns
`list[dict]` / `dict` for `dspy.RLM`. The parsed flag table is advisory; the
raw help is authoritative. See [docs/cli.md](docs/cli.md).

### MCP (`dspy_agent_tools.mcp`)

| Tool | Use it for |
| --- | --- |
| **`MCP`** | Connect to an MCP server and return its tools. `command=` runs a local stdio server; `url=` connects over Streamable HTTP; `transport="sse"` selects legacy HTTP+SSE; `transport=<factory>` takes a custom async transport. |
| **`MCPTools`** | `list` subclass of `dspy.Tool` objects backed by one live session; supports `+`, unpacking, `with`, `async with`, and `.close()`. |

`name_prefix`, `result_mode`, `startup_timeout`, and `retry_timeout` tune the
conversion. The server stops when the tools or list are no longer referenced.
See [docs/mcp.md](docs/mcp.md).

### Skills (`dspy_agent_tools.skills`)

| Tool | Use it for |
| --- | --- |
| **`Skills`** | Scan one or more folders for `SKILL.md` skills and return a `SkillTools` list. `mode="search"` returns text; `mode="code"` returns dictionaries for `dspy.RLM`. |
| **`list_skills`** | Names, descriptions, declared `allowed-tools`, and bundled files for every skill. |
| **`activate_skill`** | The full `SKILL.md` body, bundled file list, and declared `allowed-tools` (code mode also returns `license`, `compatibility`, and `metadata`). |
| **`read_skill_resource`** | One file from `references/` or `assets/`, relative to the skill folder; escapes are rejected. |
| **`run_skill_script`** | One file from `scripts/` with an argv list, run in the sandbox; omitted when `scripts=False`. |
| **`SkillTools`** | `list` subclass with `.skills`, `.errors`, `.catalog()`, and `.section(tools=())`. |

`Patch(agent, tools=skills)` appends the catalog and tools to an existing
`dspy.ReAct`, `dspy.ReActV2`, or `dspy.RLM`. See [docs/skills.md](docs/skills.md)
and [Patching an existing agent](#patching-an-existing-agent).

### Patch (`dspy_agent_tools.patch`)

| Tool | Use it for |
| --- | --- |
| **`Patch`** | Add `tools=` to an existing `dspy.ReAct`, `dspy.ReActV2`, or `dspy.RLM`, remove `drop=`, and inject one guidance section per tool family the agent holds. `guide=` adds your own policy before those sections; `describe=False` appends tools without them. |

Tools are accepted as `dspy.Tool` objects, plain functions, or lists of them.
The sections live in `dspy_agent_tools.patch.guide`, one per family. See
[Patching an existing agent](#patching-an-existing-agent) and
[docs/patch.md](docs/patch.md).

### Browser (`dspy_agent_tools.browser`)

| Tool | Use it for |
| --- | --- |
| **`Browser`** | Return the core browser tools as one `BrowserTools` list of `dspy.Tool` objects. `include_recording=True` adds video recording, `include_search=True` adds `web_search`, and `.close()` stops that list's browser session. Pass `session=BrowserSession(...)` for per-user isolation; `session.tools()` is equivalent. |
| **`browser_open`** | Navigate to a URL and return its snapshot in one call. `format="nodes"` is the default; `format="text"` returns the compact tree, and `format="both"` returns both. |
| **`browser`** | Run one action: `navigate`, `click`, `type`, `press`, `hover`, `select`, `scroll`, `back`, `forward`, `reload`, or `wait`. `target` accepts an `@ref`, CSS, XPath, `text=Exact`, or `text*=Partial`; `value` carries the URL, text, key, option value, scroll direction, or seconds. |
| **`browser_snapshot`** | Return `{url, title, node_count, truncated}` plus `nodes`, `text`, or both selected by `format` (default `nodes`). Nodes carry `ref` (`@e1`), `role`, `name`, `tag`, `depth`, and relevant `value`/`href`/`checked`/`disabled`. Every snapshot clears and reassigns refs. |
| **`browser_tabs`** | List, open, switch, and close tabs. `switch` takes an index or a URL/title substring; closing the last tab stops the browser. |
| **`browser_network`** | Inspect recorded requests, return a response body by request id, or clear the record. |
| **`browser_cookies`** | Read, write, clear, save, and load cookies for the current browser context. |
| **`browser_screenshot`** | Save a PNG/JPEG/WebP (temp file by default) and return `path`, `format`, `bytes`; `full_page` captures beyond the viewport, `as_base64` returns the image inline. |
| **`browser_evaluate`** | Run JavaScript with a `return` statement and get the value by value (`return document.title`). `await_promise` waits for promises. |
| **`browser_record_start`** / **`browser_record_stop`** | Optional (`include_recording=True`): start and stop a CDP screencast recording. MP4 (H.264) by default, WebM/VP9 on `.webm`; uses `ffmpeg` from PATH or the optional `[ffmpeg]` extra. |
| **`browser_close`** | Stop this tool list's browser session early; the next call starts a fresh one. An active recording is encoded and returned under `recording`. |
| **`BrowserSession`** | Advanced: one lazily started headless browser per user/session with the same methods, plus `.tools()` for a session-bound `dspy.Tool` list and `allowed_schemes`/`url_policy` for navigation restrictions. |

Chrome runs headless by default. Actions return `{"status": "ok" | "error", ...}`;
on failure `error` carries the reason, and a stale `@ref` asks for a fresh
snapshot. See [docs/browser.md](docs/browser.md).

<p align="right">(<a href="#readme-top">back to top</a>)</p>

<!-- DEVELOPMENT -->

## Development

### Code Quality

This project uses several tools to maintain code quality:

- **Ruff:** Linting and formatting
- **isort:** Import sorting
- **pytest:** Testing framework
- **ty:** Type checking
- **deptry:** Dependency analysis

**Available commands:**

```sh
# Run all quality checks
uv run poe clean-full

# Individual checks
uv run poe lint          # Ruff linting
uv run poe format        # Ruff formatting
uv run poe sort          # Import sorting
uv run poe typecheck     # Type checking
uv run poe deptry        # Dependency analysis
```

### Testing

Run tests using pytest:

```sh
# Run all tests
uv run pytest

# Run with coverage
uv run poe test-cov

# Run specific test
uv run pytest tests/files/test_edit.py::TestEditLines::test_replace_range
```

<p align="right">(<a href="#readme-top">back to top</a>)</p>

<!-- CONTRIBUTING -->

## Contributing

Quick workflow:

1. Fork and branch: `git checkout -b feature/name`
2. Make changes
3. Run checks: `uv run poe clean-full`
4. Commit and push
5. Open a Pull Request

<p align="right">(<a href="#readme-top">back to top</a>)</p>

<!-- LICENSE -->

## License

MIT (as declared in `pyproject.toml`).

---

<div align="center">
  <p>
    <sub>Built by <a href="https://github.com/thememium">thememium</a></sub>
  </p>
</div>
