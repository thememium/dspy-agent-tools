# MCP servers

`dspy_agent_tools.mcp` connects to an MCP server, converts every tool it
advertises into a `dspy.Tool`, and returns them as an `MCPTools` list. Static
resources, resource templates, and prompts are listed and converted into tools
too, and their metadata and fetch methods stay available on the list. The
session stays live on a background event loop while the tools or the list are
referenced, so repeated calls reuse one connection.

## Install

```bash
uv add "dspy-agent-tools[mcp]"
# or: pip install "dspy-agent-tools[mcp]"
```

The extra installs DSPy 3.4.1+, `httpx2`, and MCP SDK 2.x. Importing `MCP` works
without it; calling `MCP()` raises `ImportError` with the install hint.

## Quick start

A local stdio server:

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

A remote server:

```python
tools = MCP(
    url="https://example.com/mcp",
    headers={"Authorization": "Bearer <token>"},
)
```

A remote server that requires OAuth:

```python
tools = MCP(
    url="https://eapi.sweet.security/mcp",
    auth="oauth",
    startup_timeout=300,
)
```

`auth="oauth"` is shorthand for `auth=MCPOAuth()`; see
[`MCPOAuth`](#mcpoauth) to control the app name shown on the authorization
page, token storage, scopes, redirect address, and browser behavior.

A custom async transport:

```python
def transport_factory():
    # Return an async context manager yielding (read, write).
    ...


tools = MCP(transport=transport_factory)
```

`MCP()` starts the server and lists its tools immediately, following every
pagination cursor. Initialization and all listing pages share the
`startup_timeout` deadline.

Optional arguments remain optional in DSPy's schema. Explicit `None` is
preserved when the argument schema allows JSON null; for a non-nullable
argument it is treated as omitted. JSON Schema type unions such as
`{"type": ["string", "null"]}` are supported.

## Transports

| Call | Transport | Use it for |
| --- | --- | --- |
| `MCP(command=..., args=[...])` | stdio | A local MCP server process such as `npx`. |
| `MCP(url=...)` | Streamable HTTP | Hosted MCP servers; the MCP default. |
| `MCP(url=..., transport="sse")` | legacy HTTP+SSE | Older remote servers. |
| `MCP(transport=factory)` | custom | Any async transport yielding a read/write pair. |

`transport="auto"` is the default and infers the transport from `command=` vs
`url=`. The explicit string forms are `"stdio"`, `"http"`, and `"sse"`.

Validation is strict:

- Pass either `command=` or `url=`, not both.
- A transport factory cannot be combined with `command=` or `url=`.
- `transport="stdio"` requires `command=` and rejects `url=`.
- `transport="http"` and `transport="sse"` require `url=` and reject
  `command=`.

## Options

### All transports

| Option | Default | Effect |
| --- | --- | --- |
| `command` | `None` | Executable for a local stdio server. |
| `args` | `()` | Arguments passed to the stdio command. |
| `env` | `None` | Environment for the stdio server; `None` inherits the current environment. |
| `cwd` | `None` | Working directory for the stdio server. |
| `url` | `None` | Remote MCP endpoint. |
| `transport` | `"auto"` | `"auto"`, `"stdio"`, `"http"`, `"sse"`, or a custom factory. |
| `startup_timeout` | `60` | Shared deadline in seconds for initialization and all tool, prompt, and resource listing pages. |
| `name_prefix` | `""` | Prepended to every tool name, including tools generated for resources and prompts. |
| `result_mode` | `"text"` | `"text"` flattens MCP text content to strings; `"structured"` returns the server's `structuredContent` when it provides it. |
| `retry_timeout` | `30` | Seconds to replay a read-only tool, resource read, or prompt fetch while it answers with an error payload; `0` disables the replay. |

### Remote transports

`url=`, `transport="http"`, and `transport="sse"` additionally accept:

| Option | Default | Effect |
| --- | --- | --- |
| `headers` | `None` | Extra HTTP headers, such as an `Authorization` bearer token. |
| `timeout` | `30` HTTP / `5` SSE | HTTP timeout in seconds. |
| `sse_read_timeout` | `300` | How long to wait on the server stream. |
| `auth` | `None` | `"oauth"` for the built-in browser OAuth flow, a `MCPOAuth(...)` configuration, or an `httpx`/`httpx2` auth handler. |
| `http_client_factory` | `None` | Zero-argument callable returning an async HTTP client. |
| `terminate_on_close` | `True` | Ask the server to terminate the HTTP session on close (Streamable HTTP only). |

`http_client_factory` is created and closed on the connection's event loop, so
it is safe for clients with loop affinity. For Streamable HTTP it replaces the
default client, which means `headers`, `timeout`, and `auth` are ignored. For
legacy SSE it is passed to the SDK as `httpx_client_factory` alongside the
other options.

For legacy SSE, `headers`, `timeout`, `sse_read_timeout`, and `auth` are only
forwarded when the installed MCP SDK's `sse_client` accepts them.

## OAuth

`auth="oauth"` enables an interactive OAuth 2.1 flow for remote servers that
challenge with `401` and `WWW-Authenticate: Bearer resource_metadata=...`:

1. The MCP SDK discovers the protected-resource and authorization-server
   metadata, registers a client dynamically, and builds a PKCE authorization
   URL.
2. The library opens the URL in the default browser (and prints it to stderr)
   and listens on `http://127.0.0.1:<port>/callback` for the redirect.
3. The SDK exchanges the authorization code for tokens, refreshes them when
   they expire, and the library persists the client registration and tokens.

The token file is written with mode `0600` under
`$XDG_CONFIG_HOME/dspy-agent-tools/oauth/` (default
`~/.config/dspy-agent-tools/oauth/`), one file per server URL. Later runs reuse
the stored token without opening a browser. The stored redirect port is reused
when available, so refreshing or re-authorizing keeps the registered client
valid; if the port is busy or the redirect path changed, a fresh registration
is created.

### `MCPOAuth`

`MCPOAuth` is exported from `dspy_agent_tools` and configures the interactive
OAuth flow. `auth="oauth"` is equivalent to `auth=MCPOAuth()`.

```python
from dspy_agent_tools import MCP, MCPOAuth

tools = MCP(
    url="https://eapi.sweet.security/mcp",
    auth=MCPOAuth(
        token_path="~/.config/sweet/oauth.json",
        client_name="my-agent",  # shown on the authorization page
        scope="openid profile email",
        open_browser=False,  # only print the URL, for headless hosts
        redirect_port=8765,
    ),
    startup_timeout=300,
)
```

| `MCPOAuth` option | Default | Effect |
| --- | --- | --- |
| `token_path` | per-server file in the config dir | JSON file for tokens and client registration. |
| `storage` | file storage | Custom async token storage (`get_tokens`, `set_tokens`, `get_client_info`, `set_client_info`). Cannot be combined with `token_path`. |
| `client_name` | `"dspy-agent-tools"` | Display name shown on the authorization page. Changing it re-registers the client on the next authorization. |
| `scope` | server-advertised scopes | Space-separated scopes to request. |
| `open_browser` | `True` | Open the authorization URL with `webbrowser`; `False` only prints it. |
| `redirect_host` | `"127.0.0.1"` | Loopback host for the callback listener. |
| `redirect_port` | `0` | Fixed callback port; `0` picks a free port (or reuses the stored one). |
| `redirect_path` | `"/callback"` | Callback URI path; must start with `/`. |
| `client_metadata_url` | `None` | URL-based client ID (CIMD) used when the server supports it instead of dynamic registration. |

Interactive login happens while `MCP()` is starting, so `startup_timeout`
(default 60 s) must cover the time a person needs to finish the browser flow;
raise it (for example to `300`) for the first connection.

`auth` also still accepts any `httpx`/`httpx2` auth handler, such as an
`OAuthClientProvider` configured elsewhere. OAuth cannot be combined with
`http_client_factory` for HTTP/SSE transports because the factory replaces the
HTTP client that carries the auth handler.

## Tools and result modes

Every advertised tool becomes its own `dspy.Tool`. The tool's real signature
is rebuilt from its MCP input schema, so `dspy.RLM` sees the actual parameter
names instead of a generic `(*args, **kwargs)` wrapper. Advertised resources,
resource templates, and prompts also become tools; see
[Prompts and resources](#prompts-and-resources).

`result_mode` controls the value the tool returns:

- `"text"` (default) flattens MCP text content to a string or list of strings.
- `"structured"` returns the server's `structuredContent` when it provides it.

`name_prefix` is prepended to every tool name. Use it when two servers expose
identically named tools:

```python
files = MCP(
    command="npx",
    args=["-y", "@modelcontextprotocol/server-filesystem", "/tmp"],
)
github = MCP(url="https://api.githubcopilot.com/mcp/", name_prefix="gh_")
```

`MCP` returns every advertised primitive eagerly. For progressive discovery,
wrap the result in `Toolbox`:

```python
from dspy_agent_tools import MCP, Toolbox

catalog = Toolbox(MCP(url="https://example.com/mcp"), mode="search")
```

`MCPTools.entries` keeps the exact `CatalogEntry` metadata, including the
server's JSON input schema, for `Toolbox`.

## Prompts and resources

`MCP()` checks the server's advertised capabilities at startup. When it
advertises prompts or resources, every page of `prompts/list`, `resources/list`,
and `resources/templates/list` is collected under the same `startup_timeout`
deadline as tool listing. Servers without those capabilities are left alone.

Every advertised primitive becomes an agent-facing `dspy.Tool` in the returned
list:

- A static resource becomes a no-argument tool that reads its URI.
- A resource template becomes a tool with one string argument per template
  variable, expanded with RFC 6570 (`{item}`, `{+path}`, `{/seg}`, `{?limit}`,
  and the other operators). Query variables (`{?limit}`, `{&x}`) are optional.
- A prompt becomes a tool with arguments taken from the prompt definition.
  Omitted optional arguments are not sent to the server. The tool returns the
  rendered text for a single text message, or a list of
  `{"role": ..., "content": ...}` messages when the prompt returns several
  messages or non-text content.

Generated tools are read-only, follow `name_prefix`, and get the same retry,
sandbox, and durable-recovery wiring as server tools. If a generated name
collides with an existing tool, it gets a `_resource` or `_prompt` suffix (and a
numeric suffix if needed).

The server metadata and direct fetch methods stay on the `MCPTools` list:

```python
from dspy_agent_tools import MCP

tools = MCP(url="http://127.0.0.1:8000/mcp")

print(tools.prompts)  # tuple[MCPPrompt, ...]
print(tools.resources)  # tuple[MCPResource, ...]
print(tools.resource_templates)  # tuple[MCPResourceTemplate, ...]

result = tools.read_resource("stock://inventory")
print(result.contents[0].text)

prompt = tools.get_prompt("analyze_stock", {"item": "plumbus"})
print(prompt.messages[0].content)
```

`read_resource(uri)` accepts static URIs and URIs matching a resource template.
`get_prompt(name, arguments)` takes string argument values. Both methods work
synchronously and, when called inside a running event loop, return an awaitable
(`await tools.read_resource(...)`). They return normalized dataclasses
(`MCPResourceResult` and `MCPPromptResult`) defined in
`dspy_agent_tools.mcp`:

- `MCPResourceResult.contents` holds `MCPResourceContent` items with `uri`,
  `mime_type`, `text`, or decoded `blob` bytes; `.text` returns the single text
  content when there is exactly one.
- `MCPPromptResult.messages` holds `MCPPromptMessage` items with `role` and
  `content` (a string for text blocks, a JSON-compatible mapping for other
  content); `.text` returns the single text message when there is exactly one.

Unknown prompt names and unmatched resource URIs raise `ValueError`. When lists
from several servers are concatenated (`first + second`), calls route by prompt
name or resource URI/template; ambiguous matches raise `ValueError`.

## Startup retries

MCP servers often finish startup work after the handshake — an index
reconcile, a cache warm-up — advertising their tools immediately and answering
calls with an error payload (`{"error": ...}` or `{"ok": false}`) until it
ends.

A tool annotated `readOnlyHint` is replayed while it answers with such a
payload; resource reads and prompt fetches are always read-only and use the
same replay. `retry_timeout` (default 30 s) bounds the replay and `0` disables
it. The retry backs off from 0.5 s to 2 s. The last payload is returned
unchanged when the budget runs out.

Tools without the annotation are never replayed, so a side effect cannot be
duplicated.

## Lifecycle and cleanup

`MCP()` starts the server immediately on a background event-loop thread. The
session keeps running while the returned tools or the `MCPTools` list are
referenced.

No cleanup is required:

- When neither the list nor any of its tools is referenced, the connection is
  garbage-collected and the transport closes.
- An interpreter-exit fallback closes any remaining connections.
- Call `tools.close()` only to stop the server earlier. It is safe to call
  repeatedly.
- `MCPTools` is also a context manager; the sync and async forms both close
  the server on exit.

```python
with MCP(
    command="npx",
    args=["-y", "@modelcontextprotocol/server-filesystem", "/tmp"],
) as tools:
    agent = dspy.ReAct("question -> answer", tools=tools)
    result = agent(question="List the files inside /tmp")
# server stopped
```

`MCPTools` is a `list` subclass:

- Passing it as `tools=`, concatenating with `+` on either side, and unpacking
  all work.
- Addition keeps the MCP connections attached.
- `tools.close()` stops every server owned by that list.

Call `MCP` once per server and concatenate the results for several servers.
Use `name_prefix` when servers expose identically named tools.

## Sync and async

Both DSPy call paths work without extra configuration:

- `agent(...)` synchronously converts the async MCP calls, scoped to those
  tools. No global DSPy setting is changed.
- `await agent.acall(...)` runs fully asynchronously in async applications.

MCP tool calls are forwarded to the server's own event loop, so they work from
any caller loop.

## Errors

- Calling `MCP()` without the `[mcp]` extra raises `ImportError` with the
  install hint.
- `MCP()` raises `ValueError` for invalid transport combinations and
  `TimeoutError` when initialization or tool, prompt, or resource discovery
  does not finish within `startup_timeout`.
- Direct `read_resource()` and `get_prompt()` calls raise `ValueError` for an
  unmatched URI or unknown prompt, and `RuntimeError` after `close()`.
- Remote HTTP failures report the server's HTTP status and a short hint in the
  raised error.

## Safety

- A stdio MCP server is an arbitrary program launched with the caller's
  permissions. A remote server receives the arguments and data the tools send
  it. Treat both as trusted code or isolate them.
- `readOnlyHint` is trusted for retry decisions. It is an annotation from the
  server, not a security boundary.
- Use `name_prefix` when combining servers, and keep `Toolbox` ownership in
  mind: closing a catalog closes the MCP servers it owns.
