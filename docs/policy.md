# Policy Enforcement

`Policy` loads a native policy bundle and enforces it immediately before a
tool executes. Tool functions stay ordinary Python functions; the wrapper
preserves their signature, defaults, docstrings, and `dspy.Tool` schema.

```bash
uv add 'dspy-agent-tools[policy]'
# or: pip install 'dspy-agent-tools[policy]'
```

The optional extra installs `dogwood-py`. Importing `dspy_agent_tools` does not
load the native extension; the first `Policy(...)` construction names the
missing extra if it is absent. Enforcement never silently downgrades: missing
dependencies, invalid schemas, and backend failures fail closed.

## Wrap a tool

```python
from dspy_agent_tools import Policy, read_file

policy = Policy.from_directory("./policies")
safe_read = policy.wrap(read_file)

with policy.session("conversation-1", principal="developer-42", resource="repo"):
    safe_read(path="README.md")
```

A call binds arguments exactly as the tool will receive them (including
defaults), authorizes that payload, executes the original tool once if
allowed, and records the outcome. A denied call raises `PolicyDenied` before
execution. `on_denied="return"` returns a stable observation instead:

```python
{
    "error": "policy_denied",
    "tool": "delete_file",
    "allowed": False,
    "decision": "Deny",
    "mode": "enforce",
    "policy_hash": "sha256:...",
    "reasons": [...],
    "diagnostics": [...],
}
```

## Sessions and trusted identity

Identity, resource, and tenant come from application code, never from model
output. Re-entering an identical scope reuses the same backend session and its
temporal history; leaving the last reference closes it.

```python
with policy.session(
    "conversation-1",
    principal='Agent::OAuthUser::"developer-42"',
    resource='Agent::Gateway::"repo"',
    tenant_id="tenant-a",
):
    ...
```

`Policy.from_directory`, `Policy.from_files`, and `Policy.from_source` install a
local single-user scope (`PolicyScope("default", "local", "local")`) unless you
pass `scope=` or `default_scope=`. The direct `Policy(...)` constructor uses the
same default. That keeps the minimal setup free of a `with` block:

```python
policy = Policy.from_directory("./policies")
agent = dspy.RLM("task -> answer", tools=Toolbox([read_file], policy=policy))
agent(task="...")
```

The local scope is intended for single-user development. Production
integrations can pass identity directly to the constructor:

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

`session=` also accepts a `PolicyScope` or a `PolicySession`. A passed
`PolicySession` is pinned: calls reuse its trusted scope and backend state, and
`Policy.close()` does not close it; the session's owner remains responsible for
closing it. `session_id=`, `session_principal=`, `session_resource=`,
`tenant_id=`, `scope=`, and `default_scope=` are the other constructor forms.
`policy.session(...)` remains available for per-conversation or per-run
isolation.

To reuse one session across several policies without a `with` block:

```python
session = policy.open_session(
    "conversation-1", principal="developer-42", resource="workspace-7"
)
try:
    first = Policy(directory="./policies", tools=[read_file], session=session)
    second = Policy(directory="./policies", tools=[edit_file], session=session)
    ...
finally:
    session.release()  # or policy.close_session(session)
```

`open_session` opens the backend immediately. The owner policy keeps it alive;
borrowed policies do not close it. `close_session`/`release` decrements the
owner's reference count and closes the backend when the last reference is
released. Pass `default_scope=None` to require an explicit session and fail
closed otherwise. `tenant_id` is available to input/principal/resource
resolvers and backends; a policy language sees it only if the input mapper
includes it in the authorized payload.

`.status()` reports open sessions, reference counts, and health. `.describe()`
reports the actual loaded files, hash, policy ids, backend capabilities, and
warnings. `Policy.close()` closes sessions; wrapped tools then fail closed.

## Bundles and multiple policies

```python
policy = Policy.from_files(
    "policies/organization.dw",
    "policies/filesystem.dw",
    policy_schema="policies/actions.cedarschema",
    event_schema="policies/events.dwschema",
)
```

`from_directory()` loads `*.dw` files directly under one directory in sorted
order, requires one `*.cedarschema`, accepts at most one `*.dwschema`, and
never recurses into drafts or archives. Duplicate `@id` values, ambiguous
schemas, symlinked files, and invalid UTF-8 are rejected. The bundle hash covers
every loaded file, so identical bytes produce the same `policy_hash`.

An optional `manifest.json` can pin sha256 digests:

```json
{"files": {"filesystem.dw": "64-char-hex", "actions.cedarschema": "..."}}
```

If present, the manifest must cover exactly the files in the directory; a
mismatch or extra file is an error. `require_manifest=True` makes it mandatory.
Protect the bundle and manifest from agent write access.

## Wrap tools directly

The policy owns its tools, so no separate `Toolbox` is required:

```python
from dspy_agent_tools import Policy, read_file, edit_file, delete_file

policy = Policy(
    directory="./policies",
    tools=[read_file, edit_file, delete_file],
)
agent = dspy.RLM("task -> answer", tools=policy)
result = agent(task="Refactor the service")
```

`Policy` accepts `directory=`, `files=[...]`, or `source=` with
`policy_schema=`. The wrapped tools are available as `policy.tools`; iteration
makes `tools=policy` work directly. A single tool, list, callable, or `Toolbox`
can be passed as `tools=`.

## Toolbox

Pass `policy=` to `Toolbox`; the resolved leaf is authorized in eager,
`mode="search"`, and `mode="code"` views. The discovery facade itself is not the
security boundary.

```python
from dspy_agent_tools import CLI, Policy, Toolbox, read_file

policy = Policy.from_directory("./policies")
tools = Toolbox([read_file, CLI("git")], mode="code", policy=policy)
agent = dspy.RLM("task -> answer", tools=tools)
result = agent(task="Summarize the diff")
```

Pass `scope=PolicyScope(...)` to the factory, or use `policy.session(...)` when
one process must serve several identities or runs.

`policy.wrap(toolbox)` returns an equivalent policy-aware `Toolbox`, preserving
its mode. Wrapping the same tool twice with the same policy is idempotent; a
second, different policy is rejected rather than silently stacking boundaries.

## MCP

Pass `policy=` to `MCP` to protect every tool the server advertises at
connection time:

```python
from dspy_agent_tools import MCP, Policy, Toolbox

policy = Policy.from_directory("./policies")
tools = MCP(command="npx", args=["server"], policy=policy)

# Or protect leaves reached through progressive discovery.
catalog = Toolbox(MCP(url="https://example.com/mcp"), mode="search", policy=policy)
```

`policy.wrap(MCP(...))` returns an `MCPTools` list backed by the same live
server session and preserves the exact catalog entries, so wrapping never
detaches the connection. MCP tools are async; the wrapper preserves both
`agent(...)` and `await tool.acall(...)` paths. Policy authorizes once before a
tool executes; the MCP read-only startup retry may replay that call, but tools
without `readOnlyHint` are never replayed.

An MCP catalog is fixed at connection time. If a server later adds tools,
create a new `MCP` connection (and policy wrapper) rather than assuming the old
tools are exhaustive. `Toolbox` resolves only known catalog names and rejects
unknown names; tools absent from the catalog cannot be called through the
facade.

## Modes

- `mode="enforce"` (default): denials block execution.
- `mode="log_only"`: the tool executes; the decision record says
  `would_have_denied`. Backend errors still fail closed.

Use log-only for rollout, then switch explicitly to enforce.

## Dogwood specifics

The built-in backend validates and runs bundles through `dogwood-py`'s native
Rust binding. It is experimental and not a production security guarantee.

- Runtime actions use `Agent::Action::<Name>` (unquoted). The backend supplies
  that default naming; override it per policy with `action=`, a
  `"{tool}"` template, or an `actions={...}` mapping.
- Plain scope identifiers are formatted as typed entity UIDs. Configure the
  types your schema declares:

```python
policy = Policy.from_directory(
    "./policies",
    backend_options={
        "principal_type": "Agent::OAuthUser",
        "resource_type": "Agent::Gateway",
    },
)
```

- The native authorizer is stateful and request-only in this version: it
  decides request events and records them for temporal policies, but cannot
  submit response or error events. Policies that depend on completion must
  encode that state in the request payload (for example a `status` field), or
  use a backend that supports `observe()`.
- `dogwood-py` places request input under the context group `input`, so native
  policies address `context.input.<field>`. Generic Dogwood policies use flat
  `context.<field>` attributes. The backend projects a flat schema and policy
  set into `context.input` before validation and authorization
  (`context_group="auto"` by default); a schema that already declares an
  `input` record is left unchanged. Pass
  `backend_options={"context_group": "name"}` to force a group or
  `context_group=""` to disable projection.
- Native diagnostics are not fully exposed; `reasons`/`diagnostics` may be
  empty while `decision` is still authoritative.
- The Python fallback interpreter is not used for enforcement. A schema-less
  fallback is never selected.
- No DBOS/durable replay, human approval, Patch, or whole-agent convenience is
  included yet. Add those only after their recovery and approval semantics are
  designed.

## Patching an existing agent

`Patch(..., policy=policy)` protects the tools a built agent holds, and the
policy is remembered for later patches:

```python
from dspy_agent_tools import Patch, Policy, bash_exec, read_file, write_file

policy = Policy.from_directory("./policies")
agent = dspy.ReAct("question -> answer", tools=[])
Patch(agent, tools=read_file, policy=policy)
Patch(agent, tools=write_file)  # read_file's policy is reused

with policy.session("run-1", principal="dev-42", resource="workspace-7"):
    agent(question="Summarize README.md")
```

Every kept tool is wrapped, so a tool that was already on the agent becomes
protected too. A later patch with a *different* policy, a `Human(tool)` without
a policy-protected leaf, or a tool checkpointed before policy wrapping fails
closed. Use `policy.require_human(tool)` for approval before authorization.
`Toolbox` sources are rebuilt so discovery resolves to protected leaves, not a
protected facade. `policy=False` clears the remembered policy for future
additions; already-wrapped tools remain protected. `guide=` is prompt text and
is never enforcement.

Patching a `Durable` wrapper re-instruments the rebuilt module; pass the same
`Policy` to `Durable(policy=...)` so the workflow body still supplies the
trusted session.

## Durable execution

Install both optional bridges:

```bash
uv add 'dspy-agent-tools[policy,dbos]'
```

Pass the policy to `Durable` so every workflow run gets one trusted session for
its whole body. The session id is the stable workflow id, so recovery re-enters
the same identity; `tenant` comes from `Durable(tenant=...)`.

```python
from dspy_agent_tools import Durable, Policy, Toolbox, read_file

policy = Policy.from_directory("./policies")
agent = Durable(
    dspy.RLM("task -> answer", tools=Toolbox([read_file], policy=policy)),
    name="coder",
    policy=policy,
    policy_principal="developer-42",
    policy_resource="workspace-7",
    tenant="tenant-a",
)
```

Trusted identity is required: supply `policy_principal=` and `policy_resource=`,
`policy_scope=callable(run_id, inputs)`, or a `Policy(default_scope=...)`.
`DurableFunction` accepts the same options.

`Durable(policy=...)` also protects plain tools added to the agent. Unsafe
ordering fails closed at construction:

- `Human(tool)` without a policy-protected leaf → use
  `policy.require_human(tool)`.
- A tool already wrapped by `Durable.tool(...)` → wrap with `Policy` first or
  let `Durable(policy=...)` wrap the unwrapped tool.
- Workflow-level tools are rejected because they cross the checkpoint boundary.

Policy tool steps checkpoint their canonical request, decision, and observed
outcome events. On replay, the wrapper re-submits the recorded request into the
fresh backend session **without re-running the tool body**, verifies that the
backend still reaches the recorded decision, and fails closed if the backend,
policy hash, mode, or scope changed. This reconstructs request-only history
(Dogwood's native authorizer) across a process crash.

The backend must advertise `capabilities.replayable = True`. A remote or
non-replayable backend causes recovery to fail closed instead of silently
losing temporal history. DBOS replays a step that was not checkpointed, so
side effects still need idempotency keys or reconciliation; a policy decision
does not make an external operation exactly-once.

One checkpointed tool step carries one policy operation. If a tool internally
calls another policy-protected tool, put the durable boundary around each leaf
instead of nesting both inside a single checkpointed composite, or the inner
request will not be reconstructed on replay. `DurableFunction` binds the
session for its body; it does not automatically wrap arbitrary tools called
from the function—wrap those explicitly with `Policy`.

## Human approvals

Approval must happen before authorization so the policy sees the final call:

```python
from dspy_agent_tools import Durable, Policy, delete_file

policy = Policy.from_directory("./policies")
approved_delete = policy.require_human(
    delete_file,
    message="Delete the production workspace?",
)
agent = Durable(
    dspy.RLM("task -> answer", tools=[approved_delete]),
    name="operator",
    policy=policy,
    policy_principal="developer-42",
    policy_resource="workspace-7",
)
```

`policy.require_human(tool)` is exactly `Human(policy.wrap(tool))`. The
`Human` marker keeps the approval wait at the durable workflow body; the
policy-authorized tool call is then checkpointed as one step. A human approval
does not override a policy denial: the policy decides whether the approved
operation is permitted.

For backends that model approval evidence, submit it from trusted application
code before the call:

```python
policy.observe_event(
    "approval.resolved",
    tool="delete_file",
    approved=True,
    approval_id="approval-123",
)
```

`observe_event` is host-only (never exposed as an agent tool) and requires
`capabilities.observes_events`. Dogwood's native binding accepts only request
events, so it raises with an actionable error instead of dropping the evidence.
For non-durable use, `Human(policy.wrap(tool))` already gives the correct
approval-then-authorization order.

`observe_event` is not part of a tool-step checkpoint. If approval evidence
must survive a process crash, use a backend that persists events, or submit it
from a durable step with its own checkpoint. Otherwise recovery re-authorizes
without the evidence and fails closed if the decision diverges.

## Audit

Pass a path or an object with `emit(event)`:

```python
policy = Policy.from_directory("./policies", audit="./policy-audit.jsonl")
```

JSONL records include `session.open`, `tool.request`, `policy.decision`,
`tool.response`/`tool.error`, and `session.close`, with stable ids, sequence,
policy hash, mode, scope, action, and effective outcome. Raw argument values are
not written; only input keys are recorded. A required audit failure before a
tool executes raises `PolicyAuditError` and blocks the call. A failure after
execution marks the session unhealthy so later calls fail closed instead of
re-running the side effect.

## Backends and future providers

`Policy` is provider-neutral. A backend owns policy parsing, validation, native
decision semantics, and identity formatting. The wrapper owns bound arguments,
trusted scope, mode, denial behavior, serialization, and audit.

```python
from dspy_agent_tools.policy import (
    BackendCapabilities,
    BackendDecision,
    Policy,
    PolicyBundle,
)


class MySession:
    def authorize(self, request):
        return BackendDecision(allowed=..., decision="Allow", reasons=())

    def observe(self, event):  # optional
        ...

    def close(self): ...


class MyBackend:
    name = "my-engine"
    capabilities = BackendCapabilities(
        observes_outcomes=True, temporal=True, replayable=True
    )

    def validate(self, bundle: PolicyBundle):
        ...  # raise PolicySchemaError / PolicyConfigurationError
        return ()

    def open(self, bundle, scope):
        return MySession()


policy = Policy(bundle, backend=MyBackend())
```

A backend may also implement `default_action(tool)` to supply its language's
default action naming. If a backend performs remote I/O, implement
`authorize_async(request)` on its session so an event loop is not blocked.

Third-party backends can be discovered without imports in core:

```toml
[project.entry-points."dspy_agent_tools.policy.backends"]
my-engine = "my_package.policy:MyBackend"
```

Then use `Policy(..., backend="my-engine", backend_options={...})`. A
`"module:attribute"` factory path and a backend object are also accepted.

## Concurrency

A session serializes authorize → execute → observe per tool call. Nested calls
in the same execution context are re-entrant. Concurrent sync and async use of
one session is rejected rather than risking a deadlock. Different sessions and
tenants are independent; use a separate backend session or authoritative
cross-process store for multi-process coordination.

## Security boundaries

Authorization checks the tool call the wrapper sees. It does not prove what
arbitrary shell, interpreter, browser, or network code does after execution.
Sandbox broad capabilities independently, prefer typed least-privilege tools,
and keep policy bundles, audit logs, and trusted identity outside agent-writable
locations. Callbacks, prompt instructions, and traces are observability, not
enforcement.
