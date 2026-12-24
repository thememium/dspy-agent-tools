# Working with Toolbox

[Quick start](../README.md) · [Built-in tools](../README.md#tool-reference) · [Evaluation](#evaluate-tools) · [Plugins](#publish-a-plugin)

Pass functions straight to your DSPy agent. With your LM configured, a tool list is enough.

```python
import dspy
from dspy_agent_tools import bash_ripgrep, read_file

agent = dspy.ReAct("task -> answer", tools=[bash_ripgrep, read_file])
```

Use `Toolbox` when you want discovery, execution policies or plugins.

## Define and discover tools

A plain function with type hints and a docstring works on its own. The optional decorator attaches a frozen `ToolSpec`. Direct calls keep the original function's signature and return value.

```python
from dspy_agent_tools import Toolbox, tool


@tool(
    name="lookup_ticket",
    family="support",
    summary="Look up a ticket by ID.",
    aliases=["case status", "issue state"],
    examples=["Is case T-1 closed?"],
    effects=["read"],
    read_only=True,
    timeout=5,
    cache_ttl=15,
)
def lookup(ticket_id: str) -> dict:
    """Return the current status of a support ticket. Pass an ID like T-1."""
    return {"id": ticket_id, "status": "open"}


with Toolbox([lookup], mode="code") as tools:
    entry = tools.search("case status")[0]
    print(entry.name, entry.spec, entry.schema)
    print(tools.call(entry.name, ticket_id="T-1").data)
```

Use aliases for words people actually search for. BM25 gives names and aliases more weight than the summary, examples and parameter names. With no summary, discovery indexes the docstring. Full details always include the execution docstring. `family` selects an existing [Patch](patch.md) guidance section when the key matches. Other family keys remain available to consumers. Effects are descriptive labels. A read-only declaration enables optional retries and caching, so only set it when repeating a call is safe.

For optional semantic search, pass `embedder=your_batch_function` to `Toolbox`. It receives a list of strings and returns one finite, nonzero vector per input, all of equal dimension. The first search embeds the catalog. Subsequent searches reuse those vectors until the catalog is rebuilt. Retrieval combines positive cosine matches and BM25 by reciprocal rank. The embedder receives descriptions and queries, so choose a provider appropriate for your data. The default search runs locally without an embedding model.

## Manage execution

Configure a toolbox before handing it to an agent. The fluent methods update the same toolbox and rebuild its agent-facing list. An agent that has already copied that list may retain the old tools.

```python
from dspy_agent_tools import Toolbox, bash_exec, read_file


def review(name, arguments):
    return input(f"Allow {name} {arguments!r}? [y/N] ").lower() == "y"


with (
    Toolbox([read_file, bash_exec])
    .with_timeout(30)
    .with_output_limit(chars=4000)
    .with_approval(["bash_exec"], review)
    .with_tracing()
) as tools:
    result = tools.call("read_file", path="README.md")
    if result.error:
        print(result.error.code, result.error.message, result.error.suggestion)
    elif result.truncated:
        page = tools.read_artifact(
            result.metadata["handle"], result.metadata["next_offset"]
        )
        print(page["text"])
    else:
        print(result.data)
    print(tools.traces)
```

- `tools.call(name, **args)` and `await tools.acall(name, **args)` return a `ToolResult` in any discovery mode. Pass the name positionally so a tool can accept an argument named `name`. Inside an event loop use `acall`.
- Direct function calls bypass toolbox policies. An unconfigured toolbox preserves the original DSPy return and exception behavior. Managed tools return normal successful values to the agent, with dictionaries for errors and truncated output. Custom tools can return a `ToolResult` to declare their own error codes.
- `with_approval(names, callback)` checks each invocation, including cache hits. The callback gets the catalog name and a copy of the arguments. It may be sync or async. Only an explicit `True` allows execution. Omitting the callback blocks the selected calls. Use [Durable](durable.md) for persisted human decisions.
- `with_timeout(seconds)` sets a per-attempt deadline. A shorter tool deadline wins. A timed-out blocking Python call can continue running in a worker thread. Use the tool's native timeout for process termination and isolation for untrusted code.
- `with_retries(2)` allows two additional attempts on retryable failures of read-only tools, with bounded exponential backoff. `with_cache(ttl=30)` caches successful read-only results for 30 seconds by name and JSON arguments. A per-tool TTL takes precedence. Each toolbox retains at most 128 cache entries. Avoid caching changing files or sharing a toolbox across users.
- `with_output_limit(chars=4000)` pages strings and JSON-rendered values. `tokens=1000` estimates the same budget at four characters per token. The budget applies to data after execution. Use `read_artifact` with the handle and successive character offsets until `next_offset` is null. The last 32 full outputs live in memory until eviction or close. Discovery agents can search for `read_artifact`.
- `with_tracing()` records up to 1,000 calls with name, duration in milliseconds, attempts, cache status, truncation and error code. Arguments and outputs are excluded.

For microVM execution use the `[sandbox]` extra. Use `Toolbox([read_file]).with_sandbox(path=".")` to mount the current directory. Guest tools start in the guest workspace, with no host directory mounted unless you pass one. `workspace` is a guest path. See [Sandbox](sandbox.md) for mounts, network policy and lifecycle.

## Evaluate tools

```sh
uv run dat eval core
uv run dat eval paraphrases
```

These commands run retrieval only. The 15 core queries are regression examples used to tune aliases. The eight paraphrases are a separate diagnostic set. Scores are fractions of queries with an acceptable result in the top 1, 3 or 5.

For an agent evaluation, supply your own cases with a grading function. This executes real tools and uses your configured LM. Give the agent a disposable workspace and suitable permissions. Even a short evaluation can spend provider credits or change files.

```python
import dspy
from dspy_agent_tools import read_file
from dspy_agent_tools.eval import Case, ToolEval

cases = [
    Case(
        "Which license is declared in LICENSE?",
        ("read_file",),
        lambda prediction: "MIT" in prediction.answer,
    )
]
tools = [read_file]
agent = dspy.ReAct("task -> answer", tools=tools)
with dspy.context(track_usage=True):
    report = ToolEval(tools, cases).run(agent)
print(report)
```

The evaluator reads DSPy 3.4 ReAct trajectories and 3.5 ReAct history. Selection scores the first underlying tool. Argument validity checks the tool schema. Calls count discovery round trips and exclude finish or submit. Completion uses graded cases. Recovery measures completion on graded cases that encountered a tool failure. Token counts use reported LM usage. Metrics without observations are `None`. Use `input_field="question"` for a different agent signature.

Try `uv run python examples/tune_discovery.py` for a [working BestOfN example](../examples/tune_discovery.py). It uses scripted candidate descriptions, ranks them with the discovery benchmark and scores the winner on two separate prompts. Pass `--model provider/model` to generate candidates with a configured provider. That option sends the example tool description to the provider and can incur charges. The script prints suggestions without editing source files.

For DSPy optimization, keep training examples separate from evaluation prompts. Use a grader as the optimizer metric, then compare the original and compiled agents on the same held-out cases. Check both completion and call counts before adopting a change.

## Publish a plugin

Start with an installable package and a compatibility test. These commands create local files and install the package in the current environment.

```sh
uv run dat init plugin my-tools
uv pip install -e ./my-tools
uv run --no-sync pytest my-tools/test_plugin.py
uv run --no-sync dat --plugin example check
uv run --no-sync dat --plugin example run greet --name Ada
uv run --no-sync dat --plugin example docs > tools.md
```

Rename the example distribution, module and entry point before publishing with your preferred Python packaging workflow. The entry point maps a plugin name to a zero-argument factory returning a supported Toolbox source.

```toml
[project.entry-points.dspy_agent_tools]
example = "example_tools:tools"
```

```python
from dspy_agent_tools import Toolbox

with Toolbox.from_plugins("example", mode="search") as tools:
    print(tools.call("greet", name="Ada").data)
```

List installed names with `dat doctor`. The CLI loads only the plugins explicitly selected with `--plugin`. Repeat the flag to combine plugins. Loading a plugin runs Python code with your process's permissions. Verify its source first. Ambiguous names and duplicate tool names fail at construction.

## Export over MCP

Install `[mcp]` and call `tools.as_mcp_server()` on a curated catalog. This exposes the underlying tools and their schemas, including when the agent view uses discovery. The transport remains under your control. Use the [tested stdio example](../tests/fixtures/export_server.py) as a starting point. Keep the toolbox open while serving. The server returns a structured result and a JSON text representation, and marks failed calls as MCP errors.
