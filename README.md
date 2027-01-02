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
    <li><a href="#usage">Usage</a></li>
    <li><a href="#speculative-tool-calling">Speculative Tool Calling</a></li>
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
- **MCP** (optional) — local stdio or remote HTTP/SSE servers as `dspy.Tool`s, including prompts and resources. See [docs/mcp.md](docs/mcp.md).
- **Memory** (optional) — persistent agent memory over LanceDB with search, reconciliation, scopes, and version history. See [docs/memory.md](docs/memory.md).
- **Skills** — Agent Skills folders as progressive-disclosure tools. See [docs/skills.md](docs/skills.md).
- **Patch** — add tools to a built agent and inject one guidance section per tool family. See [docs/patch.md](docs/patch.md).
- **Browser** (optional) — headless Chrome as one `dspy.Tool` list, with optional recording and search. See [docs/browser.md](docs/browser.md).
- **Toolbox** — mix MCP servers, tools, and functions; optional progressive discovery.
- **Sandbox** (optional) — run a tool catalog inside a microsandbox microVM, with bind mounts and a workspace. See [docs/sandbox.md](docs/sandbox.md).
- **Durable** (optional, DBOS 3.9+) — wrap an agent, tool, or function in a DBOS workflow with checkpointed LLM/tool calls, persisted human approvals, queues, and schedules. See [docs/durable.md](docs/durable.md).

Tools are just Python functions, exactly as
[DSPy's docs describe](https://dspy.ai/current/getting-started/react-and-tools/#tools-are-just-python-functions):
DSPy reads the name, type-hinted parameters, and docstring of each function to
assemble the instructions it sends to the LM. These docstrings are written for
that purpose — each one tells the model WHAT the tool does, WHEN to use it
instead of a sibling tool, and HOW to pass arguments.

Requires **Python 3.13+**. `dspy-rlm-hooks` is a core dependency, so the base
install includes **DSPy 3.1+** and native RLM lifecycle hooks. Importing
`dspy_agent_tools` makes newly constructed `dspy.RLM` agents inherit hooks and
speculative tool calling automatically, and newly constructed `dspy.ReAct` /
`dspy.ReActV2` agents inherit speculative tool calling automatically. `Patch`
applies the same defaults to existing agents and preserves them across rebuilds. `[browser]`, `[dbos]`, `[mcp]`, `[memory]`, `[otel]`, and `[mlflow]`
require **DSPy 3.5.1+**; `[memory]` adds `dspy-lancedb-memory`; `[sandbox]` adds
`microsandbox` and `cloudpickle`; `[otel]` and `[mlflow]` add the matching
`dspy-rlm-hooks` tracing extra. `[all]` installs every optional bridge at once
except MLflow, which stays opt-in via `[mlflow]`.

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

The memory bridge pulls in DSPy and `dspy-lancedb-memory` (LanceDB, LiteLLM,
and PyArrow). Importing `MemoryStore` works without it; constructing it raises
`ImportError` with the install hint:

```bash
uv add "dspy-agent-tools[memory]"
```

OpenTelemetry tracing adds `dspy-rlm-hooks[otel]` so RLM hooks emit native
spans to any OTLP/HTTP backend, and exposes `otel()` to configure the provider.
Iteration, hook, interpreter, and speculation spans parent to the active
OpenTelemetry context automatically; speculation workers inherit the active
turn context and claim spans link to the execution span. For durable workflows,
call `otel()` before `Durable.configure(...)`: DBOS workflow and step spans turn
on automatically and reuse that provider (or pass `otlp_traces_endpoints=[...]`
without `otel()`); use `Durable.PropagateOtelContext()` to keep one trace across
workflow and step boundaries:

```bash
uv add "dspy-agent-tools[otel]"
```

```python
from dspy_agent_tools import Durable, otel

otel(endpoint="http://localhost:4318/v1/traces", service_name="my-agents")
Durable.configure(name="my-agents")
```

MLflow tracing adds `dspy-rlm-hooks[mlflow]` instead, including MLflow and the
shared OpenTelemetry SDK. Configure it with `mlflow()` from
`dspy_agent_tools`; the package never imports MLflow itself:

```bash
uv add "dspy-agent-tools[mlflow]"
```

`mlflow(...)` hides MLflow's INFO and WARNING log output by default via
`quiet=True`; pass `quiet=False` to keep the default MLflow logging.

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

To install every optional bridge at once except MLflow, use `all` (browser, durable execution, ffmpeg, MCP, memory, sandbox, and OpenTelemetry tracing):

```bash
uv add 'dspy-agent-tools[all]'
# or: pip install 'dspy-agent-tools[all]'
```

Ready to build an agent? [Usage](#usage) shows complete `dspy.ReAct` and
`dspy.RLM` examples.

<!-- USAGE -->

## Usage

### Sync and async calls

Every tool works from synchronous and asynchronous code. A normal call returns
the value; the same call from a running event loop returns an awaitable that
runs blocking work in a worker thread, so awaited tools do not stall the loop.
Both `agent(...)` and `await agent.acall(...)` work with the same tool list:

```python
import dspy
from dspy_agent_tools import bash_exec, bash_fetch, web_search

output = bash_exec("git status --short")

agent = dspy.ReAct(
    "question -> answer",
    tools=[web_search, bash_fetch, bash_exec],
)
result = agent(question="What changed in DSPy 3.1?")


async def ask():
    output = await bash_exec("git status --short")
    return await agent.acall(question="What changed in DSPy 3.1?")
```

This applies to the plain tool functions and to tools from `Browser()`,
`CLI()`, `Skills()`, and `Toolbox(...)`. MCP, sandbox, and durable tools
already bridge async and sync internally.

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
    web_search,
)
```

### With MCP servers

`MCP` starts a server, converts every tool it advertises into a `dspy.Tool`,
and returns them as an `MCPTools` list. Static resources, resource templates,
and prompts are exposed as read-only tools too, with their metadata and
`read_resource()` / `get_prompt()` methods available on the list. Use
`command=` for a local stdio server or `url=` for Streamable HTTP;
`transport="sse"` selects legacy HTTP+SSE, and `transport=<factory>` takes any
custom async transport.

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

Prompt and resource metadata is available directly, alongside the generated
tools:

```python
tools = MCP(url="http://127.0.0.1:8000/mcp")

print([prompt.name for prompt in tools.prompts])
print([resource.uri for resource in tools.resources])
print([template.uri_template for template in tools.resource_templates])

inventory = tools.read_resource("stock://inventory")
print(inventory.contents[0].text)

prompt = tools.get_prompt("analyze_stock", {"item": "plumbus"})
print(prompt.messages[0].content)
```

For servers that use OAuth, `auth="oauth"` runs the browser login and caches
the token. Pass `MCPOAuth` to customize the app name shown on the consent page,
token storage, scopes, or redirect address:

```python
from dspy_agent_tools import MCP, MCPOAuth

hosted = MCP(
    url="https://eapi.sweet.security/mcp",
    auth=MCPOAuth(client_name="my-agent"),
    startup_timeout=300,
)
```

`MCPOAuth` options:

| Option | Default | Effect |
| --- | --- | --- |
| `token_path` | per-server file under `$XDG_CONFIG_HOME/dspy-agent-tools/oauth/` | JSON file for tokens and client registration. |
| `storage` | file storage | Custom async token storage (`get_tokens`, `set_tokens`, `get_client_info`, `set_client_info`). Cannot be combined with `token_path`. |
| `client_name` | `"dspy-agent-tools"` | Display name shown on the authorization page. Changing it re-registers the client on the next authorization. |
| `scope` | server-advertised scopes | Space-separated scopes to request. |
| `open_browser` | `True` | Open the authorization URL with `webbrowser`; `False` only prints it. |
| `redirect_host` | `"127.0.0.1"` | Loopback host for the callback listener. |
| `redirect_port` | `0` | Fixed callback port; `0` picks a free port (or reuses the stored one). |
| `redirect_path` | `"/callback"` | Callback URI path; must start with `/`. |
| `client_metadata_url` | `None` | URL-based client ID (CIMD) used when the server supports it instead of dynamic registration. |

Interactive login happens during `MCP()` startup, so raise `startup_timeout`
(default 60 s) if the browser flow needs longer.

`MCPTools` is a `list` subclass, so it composes with other tools; it is also a
context manager with `.close()`. `agent(...)` works synchronously and
`await agent.acall(...)` runs fully asynchronously. See
[docs/mcp.md](docs/mcp.md) for transport selection, OAuth, result modes,
prompts and resources, startup retries, HTTP options, and lifecycle.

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

### With persistent memory

`MemoryStore` wraps `dspy-lancedb-memory` as one list of `dspy.Tool` objects.
Storage, models, ownership, and scope are bound at construction, so tools never
ask the agent for a user ID or database path. `user_id` is optional: omit it for
one shared global scope, or pass it to isolate memories per user:

```python
import dspy
from dspy_agent_tools import MemoryStore

memory = MemoryStore(
    user_id="edward",
    # Embeddings are required for search and save.
    embedding_lm="openrouter/openai/text-embedding-3-small",
)

agent = dspy.ReAct("question -> answer", tools=memory)
worker = dspy.RLM(
    "task -> report",
    tools=MemoryStore(
        user_id="edward",
        embedding_lm="openrouter/openai/text-embedding-3-small",
        mode="structured",
    ),
)
```

Model strings and `dspy.LM` objects both work for `extraction_lm` and
`embedding_lm`. `embedding_lm` is required; `MemoryStore` raises `ValueError`
when it is omitted. `extraction_lm` uses the active DSPy LM (at construction,
or the active LM on the next extract call or opt-in reconciled save if
configured later), and reranking is enabled only when `reranker_lm` is
configured.

Default tools are `memory_search`, `memory_get`, `memory_list`, `memory_save`,
`memory_update`, and `memory_history`; `allow_extract=True` adds
`memory_extract`, `allow_delete=True` adds `memory_delete`, and `read_only=True`
omits every write tool. `mode="string"` returns text for ReAct; `mode="structured"`
returns JSON-safe dictionaries for RLM.

Multiple stores can share one LanceDB table while isolating layers with scopes
and `name_prefix`:

```python
user_memory = MemoryStore(
    user_id="edward",
    embedding_lm="openrouter/openai/text-embedding-3-small",
    name_prefix="user_memory",
    mode="structured",
)
project_memory = MemoryStore(
    user_id="edward",
    embedding_lm="openrouter/openai/text-embedding-3-small",
    scope={"project": "dspy-agent-tools"},
    name_prefix="project_memory",
    mode="structured",
)
agent = dspy.RLM("task -> report", tools=[*user_memory, *project_memory])
```

For application-directed extraction after a run, `remember_run` infers the
user/assistant turns from the program's signature and the result. Inputs are
recovered from `dspy.settings.trace` when available, or can be passed
explicitly:

```python
result = agent(question="How should I design my memory system?")
memory.remember_run(agent, result)

# Deterministic alternative:
memory.remember_run(
    agent,
    result,
    question="How should I design my memory system?",
)
```

See [docs/memory.md](docs/memory.md) for modes, every constructor option, the
memory taxonomy, scopes, read-only knowledge bases, `remember_run` and `.store`
for application-directed extraction, and Patch/Sandbox integration.

### Patching an existing agent

`Patch(agent, tools=..., guide=None, drop=..., describe=True)` extends an agent
that was already built: it adds the tools, removes the ones you revoke, and
rewrites one policy section per tool family in the instructions. It returns the
same agent, so it chains, and it works for `dspy.ReAct`, `dspy.ReActV2`, and
`dspy.RLM`. Settings survive the rebuild — iterations, predictor LMs and
configuration, callbacks, history, the compiled flag, and for `dspy.RLM` its
call budget, sub-LM, interpreter factory, and hooks. New `dspy.RLM` agents
already get native `dspy-rlm-hooks` instrumentation and speculative tool
calling automatically on construction; `Patch` preserves and reapplies them
on existing/rebuilt agents and accepts hook and speculation options directly.
For `dspy.ReAct` / `dspy.ReActV2`, imported construction and `Patch` enable
speculative tool calling by default (hooks remain RLM-only).

Any source works — `Skills(...)`, `MemoryStore(...)`, `MCP(...)`, `CLI(...)`,
`Browser()`, `Toolbox(...)`, `dspy.Tool` objects, or plain functions:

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
| `hooks` | `None` | RLM only. Fresh agents enable `dspy-rlm-hooks` by default; omitted later preserves the current setting, `False` removes hook wrappers, `True` re-enables them. |
| `pre_iteration_hook` / `pre_execution_hook` / `post_execution_hook` / `post_iteration_hook` | omitted | RLM lifecycle callbacks, using `PreIterationOutput`, `PreExecutionOutput`, `PostExecutionOutput`, and `PostIterationOutput`. Omitted keeps the current callback; `None` clears it. |
| `otel` | omitted | An `OtelConfig` for hook tracing capture policy. Omitted keeps the current config; `None` resets to the hooks default. |
| `speculation` | omitted | Fresh `dspy.RLM` / ReAct agents enable speculation with the `SpeculationConfig` defaults; omitted later preserves the current setting and config, `False`/`None` disables it, `True` enables it, and a `SpeculationConfig` applies those settings. |

Customize an RLM agent without touching `dspy-rlm-hooks` directly:

```python
import dspy
from dspy_agent_tools import Patch, PreIterationOutput, read_file


def load_context(iteration, variables, history, input_args):
    return PreIterationOutput(prompt_context="Repository root: ./repo")


agent = dspy.RLM("question -> answer", tools=[])
Patch(agent, tools=read_file, pre_iteration_hook=load_context)
```

Hooks and speculation stay attached across later `Patch` calls and rebuilds.
Direct `enable_rlm_hooks(...)` customization made after `Patch` is also
preserved. The `dspy-rlm-hooks` public API is re-exported from
`dspy_agent_tools`: output models, hook protocols,
`enable_rlm_hooks`/`disable_rlm_hooks`, `OtelConfig`, `otel()`, `mlflow()`,
and the speculation helpers. See [Speculative Tool Calling](#speculative-tool-calling).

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

<!-- SPECULATIVE TOOL CALLING -->

<a name="speculative-tool-calling"></a>

## Speculative Tool Calling

See [docs/speculation.md](docs/speculation.md) for setup examples covering
ReAct, ReActV2, and RLM.

Speculative tool calling works automatically with `dspy.RLM` and
`dspy.ReAct` / `dspy.ReActV2` agents. Importing `dspy_agent_tools` patches
`dspy.RLM`, `dspy.ReAct`, and `dspy.ReActV2` construction, so newly created
agents get `dspy-rlm-hooks` speculative execution with the hooks package's
`SpeculationConfig` defaults already applied; `Patch(agent, ...)` applies the
same defaults to agents constructed before import and preserves them across
rebuilds. No separate `enable_rlm_speculation(...)` call or config is needed
for the built-in `llm_query`/`llm_query_batched` tools or for custom tools you
mark speculative.

For RLM, speculation runs a shadow pre-pass over the model's generated code and
pre-dispatches pure tool calls, so the real run claims their results instead
of calling twice. For ReAct/ReActV2, completed tool calls are dispatched as
they stream out of the model — both native provider tool-call deltas and
text/JSON `tool_calls` output (plus legacy `next_tool_name`/`next_tool_args`) —
so pure tools overlap with the rest of generation and with parallel tool
calls. Real execution uses the same claiming hooks, so a hit returns the
prefetched result and a miss runs the normal tool; unclaimed calls are evicted
at turn end. If streaming is unavailable, ReAct falls back to dispatching the
completed prediction's tool calls before real execution.

### Defaults applied to RLM and ReAct

| Option | Default | Effect |
| --- | --- | --- |
| `max_inflight` | `8` | Maximum speculative executions in flight at once. |
| `max_dispatches_per_turn` | `2048` | Hard cap on speculative dispatches per RLM turn. |
| `speculate_llm_query` | `True` | Speculate the built-in `llm_query` tool. |
| `speculate_llm_query_batched` | `True` | Speculate the built-in `llm_query_batched` tool. |
| `speculate_user_tools` | `False` | Speculate every RLM tool by name; tools marked `speculative=True` are always speculated. |
| `timeout_s` | `5.0` | How long to wait on the shadow pre-pass before falling back to real execution. |
| `streaming` | `True` | Feed streamed `code` deltas into the shadow during generation. |
| `persistent_shadow` | `True` | Keep one warm shadow subprocess across iterations instead of spawning each time. |
| `latency_aware` | `True` | Let claims hedge with a real call when waiting would cost more than duplicating. |

### Marking custom tools speculative

Not all tools can be speculative: speculated calls run early during the shadow
pre-pass and may run more than once, so only pure tools with no observable
side effects belong here. Read-only alone is not sufficient — network, MCP, or
external reads can change or cost money. Built-in `llm_query`/`llm_query_batched`
are speculative by default, and the built-in local read-only tools are
pre-marked speculative: `read_file`, `bash_ls`, `bash_ripgrep` and
`bash_ripgrep_batch`, `bash_find` and `bash_find_batch`, `bash_glob` and
`bash_glob_batch`, the read-only Skills tools (`list_skills`, `activate_skill`,
`read_skill_resource`), CLI discovery (`search_commands`, `get_command_help`),
and read-only memory tools (`search`, `get`, `list`, `history`). Network tools
(`web_search`, `web_news`), MCP read-only primitives, browser tools, and
network shell fetches stay non-speculative.

Making a custom tool speculative takes one decorator option. Add
`speculative=True` to `@tool(...)`; it implies `read_only=True` because
speculative calls must be side-effect free. `Patch` classifies the tool for the
RLM automatically, with no extra config or enable call:

```python
import dspy
from dspy_agent_tools import read_file, tool


@tool(speculative=True, deterministic=True, latency_hint_ms=200)
def lookup_ticket(ticket_id: str) -> dict:
    """Look up one support ticket by id."""
    ...


agent = dspy.RLM("question -> answer", tools=[read_file, lookup_ticket])
# lookup_ticket is speculative automatically; read_file stays normal
```

`deterministic=True` marks stable results for reuse and `latency_hint_ms`
gives the latency-aware scheduler an expected cost; both are optional tuning
hints. Timeouts, retries, and approvals still apply to speculative calls.

To speculate every user tool by name instead, or customize any default:

```python
from dspy_agent_tools import Patch, SpeculationConfig

Patch(
    agent,
    tools=[read_file, lookup_ticket],
    speculation=SpeculationConfig(
        max_inflight=4,
        max_dispatches_per_turn=30,
        streaming=True,
    ),
)

Patch(agent, speculation=False)  # disable speculation on this agent
```

Keep writes, shell commands, browser actions, and mutating MCP or memory tools
out of speculation; read-only is necessary but not sufficient for purity.

Speculation settings survive later `Patch` calls and rebuilds. When `Patch`
applies both hooks and speculation, it preserves the required order: hooks
first, then speculation. Use `speculation=False` to disable it, and
`hooks=False` independently to disable lifecycle hooks.

### Speculation with ReAct agents

Imported construction enables ReAct speculation automatically; `Patch(agent)`
does the same for existing agents and rebuilds. Tools marked `@tool(speculative=True)` (and any tool opted in with
`speculate_user_tools=True`) are dispatched through the shared speculation
store as soon as a native or text tool call is complete; `submit`/`finish`
internal tools are never speculated. Passing `speculation=False` disables it,
and settings survive later `Patch` calls and rebuilds:

```python
import dspy
from dspy_agent_tools import Patch, SpeculationConfig, tool


@tool(speculative=True)
def lookup_ticket(ticket_id: str) -> dict: ...


agent = dspy.ReActV2("question -> answer", tools=[lookup_ticket])
Patch(agent, speculation=SpeculationConfig(max_inflight=4))
```

### Speculation with durable RLM agents

Durable RLM agents support both durability and speculative read-only tools.
Explicitly marked `@tool(speculative=True)` tools are prefetched by the shadow
pass outside DBOS; when the real call reaches them, the claim or raw result is
recorded inside a normal DBOS step at that exact workflow point. Recovery and
replay therefore keep the recorded tool result, retries, events, and step
ordering. Durable agents use the lazy shadow pass (`streaming=False`) so the
original predictor remains the durable checkpointed predictor.

Only explicitly marked read-only tools are speculative in a durable RLM.
`llm_query`/`llm_query_batched` stay on their durable checkpoint path, and
tools with approvals, `Human` gates, workflow tools, toolbox dispatch, or
durable-object calls are never speculated. All other tools keep their normal
durable wrappers.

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
| **`web_search`** | Web search across ddgs engines in failover order. Returns `{"query", "results": [{"title", "href", "body"}], "count", "status"}`. `timelimit`: `"d"`, `"w"`, `"m"`, `"y"`, or `None`; `safesearch`: `"on"`, `"moderate"`, or `"off"`. |
| **`web_news`** | News search; results add `source` and `date`. Same `region`, `safesearch`, `timelimit`, and `status` contract. |

`status` is `ok`, `no_results` (engines answered but found nothing), or
`error` (no engine answered; `error` then carries the attempt count and
unreachable engines). An engine that returns no results is retried with a
fresh client, because ddgs randomizes its browser profile and a mobile
profile can hide results the parser cannot read. An engine with a transport
failure is skipped for the rest of the search and the next engine is tried.
`web_search` falls back to the news engines when every web engine failed or
was unreachable. The whole search shares a 45 s budget (the news fallback
uses part of the same budget).

Engine names are intersected with the engines the installed ddgs enables, so
disabled or removed engines are skipped before ddgs sees them.

Search settings can be changed per call (`region`, `timelimit`, `safesearch`,
`max_results`) or through environment variables read on each call:

| Variable | Default | Effect |
| --- | --- | --- |
| `DSPY_AGENT_TOOLS_SEARCH_BACKENDS` | `yahoo,duckduckgo,startpage,wikipedia,grokipedia` | Preferred `web_search` failover order; the remaining enabled engines follow in sorted order. |
| `DSPY_AGENT_TOOLS_NEWS_BACKENDS` | `yahoo,duckduckgo,bing` | Preferred `web_news` failover order; the remaining enabled engines follow in sorted order. |
| `DSPY_AGENT_TOOLS_SEARCH_TIMEOUT` | `8.0` | Per-attempt HTTP timeout in seconds. |
| `DSPY_AGENT_TOOLS_SEARCH_ATTEMPTS` | `4` | Fresh-client retries per engine after empty answers. |
| `DSPY_AGENT_TOOLS_SEARCH_PASSES` | `2` | Passes over reachable engines when another engine was unreachable. |
| `DSPY_AGENT_TOOLS_SEARCH_BUDGET` | `45.0` | Total search budget in seconds. |
| `DSPY_AGENT_TOOLS_SEARCH_BACKOFF` | `0.5` | Pause between empty-answer retries in seconds. |

Invalid numeric settings return `status="error"` naming the offending variable.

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
| **`MCP`** | Connect to an MCP server and return its tools, including tools generated for prompts, resources, and resource templates. `command=` runs a local stdio server; `url=` connects over Streamable HTTP; `transport="sse"` selects legacy HTTP+SSE; `transport=<factory>` takes a custom async transport. |
| **`MCPTools`** | `list` subclass of `dspy.Tool` objects backed by one live session; supports `+`, unpacking, `with`, `async with`, `.close()`, and exposes `.prompts`, `.resources`, `.resource_templates`, `.get_prompt()`, and `.read_resource()`. |
| **`MCPOAuth`** | OAuth 2.1 configuration for remote servers (`auth="oauth"` is shorthand). Options: `client_name` (name shown on the authorization page), `token_path`, `storage`, `scope`, `open_browser`, `redirect_host`, `redirect_port`, `redirect_path`, and `client_metadata_url`. Tokens are persisted under `$XDG_CONFIG_HOME/dspy-agent-tools/oauth/`. |

`name_prefix`, `result_mode`, `startup_timeout`, and `retry_timeout` tune the
conversion. Remote transports accept `headers`, `auth`, `timeout`,
`sse_read_timeout`, and `http_client_factory`. The server stops when the tools
or list are no longer referenced. See [docs/mcp.md](docs/mcp.md).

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

### Memory (`dspy_agent_tools.memory`)

| Tool | Use it for |
| --- | --- |
| **`MemoryStore`** | Return a `list` subclass of `dspy.Tool` objects backed by one scoped `dspy-lancedb-memory` store. Accepts storage, models, optional `user_id` ownership, search, reconciliation, `mode`, `name_prefix`, `read_only`, and `allow_delete`. `.store` exposes the bound SDK for application-directed extraction. |
| **`memory_search`** | Search memories by natural language; optional `memory_type`, `limit`, and structured `metadata_filter`. |
| **`memory_get`** | Retrieve one memory by ID within the bound ownership and scope. |
| **`memory_list`** | List memories without a semantic query. |
| **`memory_save`** | Upsert one durable memory with semantic deduplication and optional LLM reconciliation. The agent supplies the extracted fact; no LLM call is made by default. |
| **`memory_extract`** | Optional (`allow_extract=True`): extract and reconcile multiple memories from text via an extraction LM. |
| **`memory_update`** | Correct a memory's content while preserving its version history. |
| **`memory_history`** | Return the version chain for a memory ID. |
| **`memory_delete`** | Optional (`allow_delete=True`): deactivate a memory; omitted in read-only stores. |

`mode="string"` returns text; `mode="structured"` returns JSON-safe dictionaries.
`Patch` injects a `## Persistent Memory` section for the family, and `Sandbox`
keeps memory tools on the host by default. See [docs/memory.md](docs/memory.md).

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
