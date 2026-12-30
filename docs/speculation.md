# Speculative Tool Calling

Speculative tool calling pre-runs pure, read-only tool calls before the agent's
normal execution path reaches them. A claimed call returns the prefetched
result; a miss runs the normal tool. Unused calls are evicted at the end of the
turn.

Both **`dspy.RLM`** and **`dspy.ReAct` / `dspy.ReActV2`** support it. Importing
`dspy_agent_tools` enables the defaults automatically for newly constructed
agents, so the common setup is just:

```python
import dspy
from dspy_agent_tools import tool

@tool(speculative=True)
def lookup_ticket(ticket_id: str) -> dict:
    """Look up one support ticket by id."""
    ...

# Created after importing dspy_agent_tools:
agent = dspy.ReAct("question -> answer", tools=[lookup_ticket])
result = agent(question="What happened in ticket 42?")
```

The same automatic setup applies to `dspy.RLM` and `dspy.ReActV2`. Agents
created **before** importing `dspy_agent_tools` are opted in with `Patch`:

```python
from dspy_agent_tools import Patch

Patch(agent)
```

`Patch(agent, speculation=False)` disables it; `Patch(agent, speculation=True)`
or a `SpeculationConfig(...)` re-enables/customizes it.

## Marking tools speculative

Only explicitly marked tools are pre-executed, plus built-in tools that ship
marked speculative. Marking a tool implies `read_only=True` because speculative
calls run early and may run more than once. Only pure, side-effect-free tools
belong here — read-only is necessary but not sufficient for network, MCP,
external, or mutable-state reads.

```python
import dspy
from dspy_agent_tools import read_file, tool

@tool(speculative=True, deterministic=True, latency_hint_ms=200)
def lookup_ticket(ticket_id: str) -> dict:
    """Look up one support ticket by id."""
    ...

agent = dspy.RLM("question -> answer", tools=[read_file, lookup_ticket])
```

- `deterministic=True` marks identical calls as reusable across repeated claims.
- `latency_hint_ms` helps the latency-aware scheduler estimate whether waiting
  for a prefetched result is cheaper than running the real tool.
- Unmarked tools stay on their normal path unless
  `SpeculationConfig(speculate_user_tools=True)` opts in every user tool.

Built-in `read_file`, read-only shell search/list tools, read-only Skills
tools, CLI discovery tools, and read-only memory tools are already marked
speculative. Writes, shell commands, browser actions, network tools, MCP reads,
and mutating memory tools stay non-speculative.

## `dspy.RLM`

New `dspy.RLM` agents get `dspy-rlm-hooks` lifecycle hooks and speculative
execution automatically. Built-in `llm_query` and `llm_query_batched` are
speculative by default, alongside any tools you mark.

In streaming mode (default), the shadow pass consumes the model's streamed
`code` output while `generate_action` is still running, overlapping tool work
with main-context generation. When streaming is unavailable it falls back to a
one-shot pass over the assembled code.

```python
import dspy
from dspy_agent_tools import Patch, SpeculationConfig, read_file, tool

@tool(speculative=True, latency_hint_ms=100)
def lookup_ticket(ticket_id: str) -> dict:
    ...

agent = dspy.RLM("question -> answer", tools=[read_file, lookup_ticket])
agent = Patch(agent, speculation=SpeculationConfig(max_inflight=4))
result = agent(question="Summarize ticket 42 and the local README.")
```

Common RLM knobs:

| Option | Default | Effect |
| --- | --- | --- |
| `max_inflight` | `8` | Maximum speculative executions in flight. |
| `max_dispatches_per_turn` | `2048` | Hard cap on speculative dispatches per turn. |
| `speculate_llm_query` | `True` | Speculate built-in `llm_query`. |
| `speculate_llm_query_batched` | `True` | Speculate built-in `llm_query_batched`. |
| `speculate_user_tools` | `False` | Opt in every user tool by name; marked tools are always speculative. |
| `streaming` | `True` | Feed streamed model code into the shadow during generation. |
| `persistent_shadow` | `True` | Keep one warm shadow subprocess across iterations. |
| `timeout_s` | `5.0` | Shadow pre-pass wait budget before falling back. |
| `latency_aware` | `True` | Hedge with a real call when waiting would cost more. |

### Durable RLM

Durable-wrapped RLM agents keep both durability and speculative read-only
tools. Explicitly marked tools are prefetched outside DBOS, then the claimed
or raw result is checkpointed inside the normal DBOS step at the real call
point. Durable RLM uses the lazy shadow (`streaming=False`) so predictor
checkpoint names and replay stay stable. Approvals, `Human` gates, workflow
tools, toolbox dispatch, durable-object calls, and unmarked tools stay on their
normal durable paths.

## `dspy.ReAct` and `dspy.ReActV2`

New `dspy.ReAct` and `dspy.ReActV2` agents get speculative tool calling
automatically on import. `Patch` does the same for existing agents and preserves
the configuration across rebuilds. Both sync and async agents work without
extra setup.

ReAct speculation supports both tool-calling styles:

- **Native function calling**: completed provider tool-call deltas are
  dispatched as soon as their arguments are valid, while later tool calls are
  still streaming.
- **Text/JSON tool calling**: ReActV2 / DSPy 3.5+ `tool_calls` output is
  parsed incrementally and completed calls are dispatched before the rest of
  the array finishes. Legacy ReAct uses `next_tool_name` and `next_tool_args`.

If streaming is unavailable, cached, or raises a transport error, ReAct falls
back to dispatching the completed prediction's speculatable tool calls before
normal execution. Model parse errors still propagate. Internal `finish` /
`submit` tools are never speculated, and unclaimed calls are evicted at turn
end.

```python
import dspy
from dspy_agent_tools import Patch, SpeculationConfig, tool

@tool(speculative=True)
def lookup_ticket(ticket_id: str) -> dict:
    ...

# Automatic after import:
agent = dspy.ReActV2("question -> answer", tools=[lookup_ticket])

# Or enable/tune an existing agent:
Patch(
    agent,
    tools=[lookup_ticket],
    speculation=SpeculationConfig(
        max_inflight=4,
        max_dispatches_per_turn=32,
        streaming=True,
    ),
)
```

ReAct uses the shared `SpeculationConfig` options (`max_inflight`,
`max_dispatches_per_turn`, `speculate_user_tools`, `streaming`,
`latency_aware`). The `llm_query` flags, `persistent_shadow`, and `timeout_s`
tune the RLM shadow path and do not apply to ReAct. To opt in every ReAct tool
by name:

```python
Patch(
    agent,
    speculation=SpeculationConfig(speculate_user_tools=True),
)
```

## Customizing and disabling

`SpeculationConfig` works the same way for either agent family:

```python
from dspy_agent_tools import Patch, SpeculationConfig

Patch(
    agent,
    tools=[lookup_ticket],
    speculation=SpeculationConfig(
        max_inflight=4,
        max_dispatches_per_turn=30,
        speculate_user_tools=False,
    ),
)

Patch(agent, speculation=False)   # disable on this agent
```

Settings survive later `Patch` calls and rebuilds. `Patch(agent, tools=...)`
classifies newly added tools automatically. For RLM, when both hooks and
speculation are active, `Patch` applies hooks first and speculation second so
both wrappers stay composed. For ReAct, hooks remain RLM-only; only speculation
is installed.

## Tracing

With the optional OpenTelemetry extra (`dspy-agent-tools[otel]`), speculation
spans for both RLM and ReAct inherit the active OpenTelemetry context,
including speculative worker spans (RLM hook spans do too). Configure tracing
with `dspy_agent_tools.otel(...)` before running agents; no
speculation-specific tracing setup is required.

```python
from dspy_agent_tools import otel

otel(endpoint="http://localhost:4318")
```

## Safety checklist

- Keep writes, shell commands, browser actions, and mutating MCP or memory
  tools non-speculative.
- Mark only pure functions with `@tool(speculative=True)`.
- Use `speculation=False` when a tool's early execution is not acceptable.
- Remember that speculative calls may run even if the model's final
  prediction does not use them; unclaimed results are discarded.
