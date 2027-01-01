# Patching an existing agent

`Patch` adds tools to a DSPy agent that was already built and tells the model
how the new tool families relate to the ones it already had.

```python
import dspy
from dspy_agent_tools import CLI, Patch, Skills, bash_exec, read_file

agent = dspy.ReAct("question -> answer", tools=[bash_exec], max_iters=8)

Patch(agent, tools=[read_file, Skills("./skills"), CLI("gh")], guide="Never commit.")
```

It works for `dspy.ReAct`, `dspy.ReActV2`, and `dspy.RLM`, returns the same
agent, and keeps its settings (iterations, predictor LMs and configuration,
callbacks, history, the compiled
flag, and for `dspy.RLM` its call budget, sub-LM, interpreter factory, and
hooks).

## RLM hooks

`dspy-rlm-hooks` is a core dependency. Importing `dspy_agent_tools` makes newly
constructed `dspy.RLM` agents inherit its hooks automatically; `Patch` applies
the same defaults to existing agents and preserves them across rebuilds.
Iterations, hook calls, and REPL execution are instrumented without extra
setup. Customize them with the same lifecycle callbacks the hooks package uses:

```python
import dspy
from dspy_agent_tools import Patch, PreIterationOutput, PostIterationOutput, read_file


def load_context(iteration, variables, history, input_args):
    return PreIterationOutput(prompt_context="Repository root: ./repo")


def save_context(iteration, pred, code, result, history):
    return PostIterationOutput(history=history)


agent = dspy.RLM("question -> answer", tools=[])
Patch(
    agent,
    tools=read_file,
    pre_iteration_hook=load_context,
    post_iteration_hook=save_context,
)
```

Hook settings survive later `Patch` calls and rebuilds. Omitted hook arguments
keep the current callback (including a direct `enable_rlm_hooks(...)` call made
after `Patch`); passing `None` clears one callback. `hooks=False` removes the
hooks and their wrappers, `hooks=True` re-enables them, and `otel=OtelConfig(...)`
controls tracing capture policy. The full hook API — output models, protocols,
`enable_rlm_hooks`/`disable_rlm_hooks`, `OtelConfig`, `otel()`, `mlflow()`, and
the speculation helpers — is re-exported from `dspy_agent_tools`.

Passing hook arguments to a ReAct agent raises `TypeError`; hooks are an RLM
feature.

## Speculative tool calling

Speculative tool calling works automatically on `dspy.RLM`, `dspy.ReAct`, and
`dspy.ReActV2` agents: importing `dspy_agent_tools` applies it on construction,
and `Patch` applies it to existing agents and preserves it across rebuilds.
All use the `dspy-rlm-hooks`
`SpeculationConfig` defaults: latency-aware claims, `max_inflight=8`,
`max_dispatches_per_turn=2048`, `timeout_s=5.0`, and
`speculate_user_tools=False`. RLM also uses streaming shadow passes, a
persistent warm shadow subprocess, and speculative
`llm_query`/`llm_query_batched`.

Custom tools opt in with `@tool(speculative=True)`; it implies `read_only=True`
and `Patch`/RLM construction classifies the tool automatically — no extra
config or enable call, for RLM and ReAct alike. Only pure, side-effect-free
tools belong here because
speculative calls run early and may run more than once; read-only alone is not
enough (mutable workspace, network, MCP, or memory reads may not be safe):

```python
import dspy
from dspy_agent_tools import read_file, tool


@tool(speculative=True, deterministic=True, latency_hint_ms=200)
def lookup_ticket(ticket_id: str) -> dict:
    """Look up one support ticket by id."""
    ...


agent = dspy.RLM("question -> answer", tools=[read_file, lookup_ticket])
```

Built-in `llm_query`/`llm_query_batched` and the local read-only built-ins
(`read_file`, `bash_ls`, `bash_ripgrep`/`bash_find`/`bash_glob` including
batch variants, read-only Skills tools, CLI discovery, and read-only memory
tools) are pre-marked speculative. Network tools (`web_search`, `web_news`,
network shell fetches), MCP read-only primitives, and browser tools remain
non-speculative. `deterministic=True` and `latency_hint_ms` are optional
scheduler hints. Keep writes, shell commands, browser actions, and mutating
MCP or memory tools out of speculation; unmarked tools stay out unless
`SpeculationConfig(speculate_user_tools=True)` is set. Customize or disable
with `speculation=SpeculationConfig(...)` or `speculation=False`; settings
persist across later `Patch` calls and rebuilds. When both are active, `Patch`
applies hooks first and speculation second so both wrappers stay composed.

For ReAct/ReActV2, each completed tool call streams into the shared
speculation store as native provider tool-call deltas or text/JSON
`tool_calls` (legacy ReAct uses `next_tool_name`/`next_tool_args`). Real
execution claims the prefetched result or runs the normal tool; internal
`submit`/`finish` tools are never speculated and unclaimed calls are evicted at
turn end. With streaming unavailable, completed prediction tool calls are
dispatched before execution. Durable RLM agents keep both properties: explicitly marked
`@tool(speculative=True)` read-only tools are prefetched outside DBOS, then the
chosen result is checkpointed inside a normal DBOS step at the real call point,
so replay retains the result and step ordering. Durable agents use the lazy
shadow (`streaming=False`) to keep the original predictor as the durable
checkpoint. `llm_query`/`llm_query_batched`, approvals/`Human` gates, workflow
tools, toolbox dispatch, durable-object calls, and all unmarked tools stay on
their normal durable paths.

## Why instructions, not input fields

A DSPy signature has three places a prompt can grow: **input fields**, the
**docstring** (`signature.instructions`, which every adapter sends as the
system message), and the **tool descriptions** the adapter renders. Guidance
belongs in the docstring; input fields are the wrong tool for it:

- `dspy.ReAct` copies the signature's input fields into the predictor it
  builds and `forward(**input_args)` needs them, so a new field becomes a new
  required keyword argument on every call.
- `dspy.RLM` is stricter: it rejects a call whose inputs were not supplied
  (`Missing required inputs: ['tool_guide']`) before defaults are considered,
  and binds each input as a REPL variable, so the field shows up in
  `variables_info` too.
- The field's text lands in the **user** message, wrapped in the adapter's
  field scaffolding (`[[ ## tool_guide ## ]]`), not in the system message. Only
  the field's description reaches the system prompt, as a mention of an input
  the caller never fills in.
- Eight fields (`skills`, `cli`, `mcp`, `browser`, `bash`, `web`, `files`,
  `commands`) would reserve those names on every signature, break on the
  first duplicate with a user input, and force every caller to pass text the
  agent already knows.

`tool.desc` stays the right home for per-tool wording: every adapter shows it
next to the tool, and `dspy.ReAct` already lists tool names, descriptions, and
argument schemas in its instructions. Repeating schemas would pay for the same
tokens twice, so the injected sections carry only what a single tool cannot
say about itself.

## What gets injected

One section per tool family the agent holds, in a fixed order, appended to the
existing instructions:

```markdown
Answer the question from the repository and the web.

The repository is checked out at ./repo. Never commit.

## Agent Skills

…guidance, execution rules, and the <available_skills> catalog…

## Shell — `bash_exec`, `bash_ripgrep`

These run host commands with the permissions of the agent process: one
command for installs, git, and tests, and the search tools to locate files or
text without building a pipeline. Read the output before reporting it; never
state a result you did not see and never invent command output.

## Files — `read_file`

Read a file before changing it: `read_file` returns its content and a snapshot
token, and passing that token makes a write made against a stale file fail
instead of overwriting a newer change. Never claim a file change you did not
make.
```

Families come from `dspy_agent_tools.patch.guide`, and a tool joins a family by its
module (`dspy_agent_tools.bash`, `.files`, `.search`, `.browser`, `.cli`,
`.mcp`, `.skills`, `.memory`, `.toolbox`) or by a name a foreign tool is likely
to use, such as `shell`, `run_command`, or `web_search`. The headings list the tools
that are actually on the agent, so a prefixed name (`name_prefix="skill_"`)
shows up as it is callable.

`dspy.RLM` additionally gets one environment section: its code runs in a REPL
that cannot spawn processes or open network connections, so an install or a
`curl` written in Python fails while the same work as a tool call succeeds.

## Options

```python
Patch(
    agent,
    tools=[read_file, bash_exec, Skills("./skills")],  # add
    drop="browser_open",  # revoke
    guide="Never edit vendor/.",  # your own policy, placed first
    describe=False,  # tools only, no family sections
)
```

| Option | Default | Effect |
| --- | --- | --- |
| `tools` | `()` | Tools to add: `dspy.Tool` objects, plain functions, or lists of either — the same keyword `dspy.ReAct` and `Toolbox` take. Adding accumulates, so two call sites can both extend one agent. |
| `drop` | `()` | Tools to remove, by name, tool, or function. Unknown names warn and are ignored, so a conditional drop stays idempotent; a name in both `tools` and `drop`, or an internal tool such as ReAct's `finish`, raises `ValueError`. |
| `guide` | `None` | Your text, placed before the family sections. Use it for project rules no tool family knows. Omitted, the agent keeps its last guide; `guide=""` clears it. |
| `describe` | `True` | Inject the family sections. `False` appends tools (and `guide`) only. |
| `hooks` | `None` | RLM only. Fresh agents enable hooks by default; omitted later preserves the current setting, `False` removes the wrappers, `True` re-enables them. |
| `pre_iteration_hook` / `pre_execution_hook` / `post_execution_hook` / `post_iteration_hook` | omitted | RLM lifecycle callbacks. Omitted keeps the current callback; `None` clears it. |
| `otel` | omitted | An `OtelConfig` for hook tracing capture policy. Omitted keeps the current config; `None` resets to the hooks default. |
| `speculation` | omitted | Fresh RLM and ReAct agents enable speculation with `SpeculationConfig` defaults; omitted later preserves the current setting and config, `False`/`None` disables it, `True` enables it, and a `SpeculationConfig` applies those settings. |

Removing a tool removes its section too, since the region is recomputed from
the tools that remain:

```python
Patch(agent, drop="bash_exec")  # the ## Shell section goes with it
```

## The managed region

Everything `Patch` adds lives between two markers and is recomputed on every
call, so patching repeatedly converges instead of growing the system prompt:

```markdown
<!-- dspy-agent-tools:begin -->
Never commit.
## Files — `read_file`
…
<!-- dspy-agent-tools:end -->
```

- Editing `guide` replaces the old copy; it does not append a second one.
- The last guide carries over to later calls. `Patch(agent, tools=read_file,
  guide="Never commit.")` then `Patch(agent, tools=bash_exec)` keeps the rule
  and adds the shell section.
- A family you already documented — `## Shell` in your own docstring — is
  skipped, so hand-written policy wins. Source sections such as the skill
  catalog are always injected.
- Your own text outside the region is never touched.

## Rules

- The same function patched twice is one tool: `Patch` compares the tool
  object, or the function behind it, so `Patch(agent, tools=read_file)` is
  idempotent.
- Patching a second family adds its section and leaves the first alone; the
  region holds one copy of each.
- Patching after an optimizer has run warns and drops the few-shot demos on
  the inner predictor it rebuilds (the instructions survive). Patch before
  compiling, or recompile afterwards.
- An agent that already has a *different* tool with an incoming name raises
  `ValueError`; pass `name_prefix=...` to the factory that built that tool
  (`Skills(..., name_prefix="skill_")`, `CLI(..., name_prefix="gh_")`).
- `Patch` does not accept a `dspy.Predict` or a wrapper such as `dspy.Retry`
  around an agent; it needs the agent module itself (`TypeError`).

## Adding a family

Add a `Family` to `src/dspy_agent_tools/patch/guide.py` with its heading, modules, and
names, plus the policy text. A source can replace its family template by
exposing `family` and `section(tools)`, which receives the agent's full tool
list — that is how `Skills` injects the `<available_skills>` catalog and names
the host-command and URL-reading tools it actually has.
