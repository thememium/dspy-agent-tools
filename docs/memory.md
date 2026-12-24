# Persistent Memory

`dspy_agent_tools.memory` exposes a persistent
[`dspy-lancedb-memory`](https://github.com/thememium/dspy-lancedb-memory) store
as a list of `dspy.Tool` objects. `MemoryStore` is a thin adapter: embeddings,
extraction, deduplication, reconciliation, reranking, scopes, and version
history stay in the SDK; the adapter owns tool schemas, agent-facing
configuration, scope enforcement, and result formatting.

## Install

```bash
uv add 'dspy-agent-tools[memory]'
# or: pip install 'dspy-agent-tools[memory]'
```

The extra installs DSPy 3.4.1+ and `dspy-lancedb-memory` (which brings LanceDB,
LiteLLM, and PyArrow). Importing `MemoryStore` works without the extra;
constructing it raises `ImportError` with the install hint.

## Quick start

```python
import dspy
from dspy_agent_tools import MemoryStore

memory = MemoryStore(
    user_id="edward",
    # Embeddings are required for every search and save.
    embedding_lm="openrouter/openai/text-embedding-3-small",
)

agent = dspy.ReAct("question -> answer", tools=memory)
```

`user_id` is optional. Omitting it creates a globally scoped store that shares
one memory namespace; pass `user_id="edward"` to isolate memories per user.

For `dspy.RLM`, use structured mode to get JSON-serializable records:

```python
worker = dspy.RLM(
    "task -> report",
    tools=MemoryStore(
        user_id="edward",
        embedding_lm="openrouter/openai/text-embedding-3-small",
        mode="structured",
    ),
)
```

`MemoryStore` is a `list` subclass, so it composes with every other tool
collection:

```python
from dspy_agent_tools import CLI, MemoryStore, Skills, bash_exec, web_search

memory = MemoryStore(
    user_id="edward",
    embedding_lm="openrouter/openai/text-embedding-3-small",
    scope={"agent": "coding-agent", "project": "dspy-agent-tools"},
    mode="structured",
)

agent = dspy.RLM(
    "task -> answer",
    tools=[
        *memory,
        *Skills("./skills", mode="code"),
        *CLI("gh", mode="code"),
        bash_exec,
        web_search,
    ],
)
```

No context manager, global SDK configuration, or extra DSPy module is needed.

## Tools

| Tool | Purpose | Underlying SDK method |
| --- | --- | --- |
| `memory_search` | Find relevant memories using natural language | `search_memories` |
| `memory_get` | Retrieve one memory by ID | `get_memory` |
| `memory_list` | List memories without semantic search | `list_memories` |
| `memory_save` | Remember a fact, preference, lesson, or event | `upsert_memory` |
| `memory_extract` | Extract and reconcile multiple memories from text; opt-in with `allow_extract=True` | `upsert_memories` |
| `memory_update` | Correct an existing memory | `update_memory` |
| `memory_history` | Retrieve previous versions of a memory | `get_memory_history` |
| `memory_delete` | Deactivate a memory; opt-in with `allow_delete=True` | `delete_memory` |

Default tool signatures:

```python
def memory_search(
    query: str,
    memory_type: str | None = None,
    limit: int | None = None,
    metadata_filter: dict | None = None,
) -> list[dict] | str: ...


def memory_get(memory_id: str) -> dict | None | str: ...


def memory_list(
    memory_type: str | None = None,
    limit: int = 20,
    metadata_filter: dict | None = None,
) -> list[dict] | str: ...


def memory_save(
    content: str,
    memory_type: str = "semantic",
    metadata: dict | None = None,
) -> dict | str: ...


def memory_extract(
    text: str,
    memory_type: str | None = None,
    metadata: dict | None = None,
) -> list[dict] | str: ...


def memory_update(memory_id: str, content: str) -> dict | str: ...


def memory_history(memory_id: str) -> list[dict] | str: ...


def memory_delete(memory_id: str) -> dict | str: ...
```

Ownership, models, paths, thresholds, and scope are bound to the `MemoryStore`
instance; the agent never supplies a user ID, session, model, or database path.

The default surface has six tools. Server-side LLM extraction and deletion
are opt-in:

```python
MemoryStore(
    user_id="edward",
    embedding_lm="openrouter/openai/text-embedding-3-small",
    allow_extract=True,
    allow_delete=True,
)
```

By default the agent extracts the facts itself and passes them to
`memory_save`; `memory_extract` is omitted unless `allow_extract=True`.

`name_prefix` renames every tool, defaulting to `"memory"`:

```python
MemoryStore(
    user_id="edward",
    embedding_lm="openrouter/openai/text-embedding-3-small",
    name_prefix="user_memory",
)
# user_memory_search, user_memory_get, ...
```

## Modes

`mode="structured"` (default) returns JSON-safe dictionaries via
`Memory.model_dump(mode="json")`:

```python
[
    {
        "id": "a39d...",
        "memory_type": "procedural",
        "content": "Use DBOS durable workflows for long-running agents.",
        "relevance_score": 0.94,
        "metadata": {},
        "scope": {"project": "flock"},
        # ... user_id, session_id, conversation_id, replaces_id,
        # is_active, created_at, updated_at
    },
]
```

`mode="string"` returns readable text for `dspy.ReAct` and `dspy.ReActV2`:

```plaintext
Found 2 memories

[1] procedural | relevance: 0.94
ID: a39d...
Use DBOS durable workflows for long-running agents.

[2] preference | relevance: 0.89
ID: b671...
Prefer lightweight wrappers and minimal dependencies.
```

Lists, saves, updates, history, deletion, and errors follow the same split:
maps in structured mode, text in string mode. Missing `get` returns `None` in
structured mode and a not-found message in string mode. Write tools return an `{"error":
...}` map (or `Error`-style text) when an ID is missing or outside the bound
scope.

## Models

Models are configured **per `MemoryStore` instance** through its constructor,
not through a global `memory.configure()` call. Each role has its own parameter:

| Constructor argument | Used for | Default |
| --- | --- | --- |
| `extraction_lm` | `memory_extract` and optional LLM reconciliation in `memory_save` | Active `dspy.settings.lm` at `MemoryStore(...)` construction |
| `embedding_lm` | Embedding every memory and every search query; required for all reads and writes | Required; no default |
| `embedding_dim` | Vector column dimension; must match `embedding_lm` | Inferred from an existing table or an embedding probe |
| `reranker_lm` | Cross-encoder reranking for search | `None` (disabled) |

Pass model strings or `dspy.LM` objects for extraction and embeddings, and a
model string, `dspy.LM`, or LanceDB `Reranker` for reranking:

```python
import dspy
from dspy_agent_tools import MemoryStore

memory = MemoryStore(
    user_id="edward",
    extraction_lm="openrouter/openai/gpt-oss-120b",
    embedding_lm="openrouter/openai/text-embedding-3-small",
    embedding_dim=1536,  # optional; inferred when omitted
    reranker_lm="cohere/rerank-4-fast",  # optional; omit to disable reranking
)
```

`use_reranker` defaults to enabled when `reranker_lm` is configured and
disabled when it is `None`; pass `use_reranker=False` to keep the model
configured but bypass reranking for searches.

If you omit `extraction_lm`, construct `MemoryStore` **after** configuring DSPy
so it captures the active LM:

```python
import dspy
from dspy_agent_tools import MemoryStore

dspy.configure(lm=dspy.LM("openrouter/openai/gpt-oss-120b"))
memory = MemoryStore(
    user_id="edward",
    embedding_lm="openrouter/openai/text-embedding-3-small",
)
```

If no DSPy LM is active at construction, the default is resolved lazily on the
next `memory_extract` call (or `memory_save` with `use_reconciler=True`), so
configuring DSPy after constructing the store also works. `memory_save` does
not use an LM by default: it deduplicates with semantic thresholds, and the
agent extracts facts itself. Opt into `allow_extract=True` when the agent
should have the LLM-backed `memory_extract` tool.

`embedding_lm` is the one model every store needs: saving, duplicate
detection, and searching all embed content. It has no default; omitting it
raises `ValueError`. OpenRouter model strings use OpenRouter's
OpenAI-compatible endpoint (set `OPENROUTER_API_KEY`). Other providers need an
explicit `dspy.LM` with `api_base` or an OpenAI-compatible `openai/<model>`
endpoint.

The embedding model defines the table schema. Opening an existing table with a
different `embedding_dim` raises `ValueError`; the adapter never drops and
recreates stored memories. Use the same embedding model and dimension when
multiple `MemoryStore` instances share one table.

## Configuration

```python
import dspy
from dspy_agent_tools import MemoryStore

memory = MemoryStore(
    # Storage
    uri="./data/memory",
    table_name="agent_memories",
    # Models
    extraction_lm="openrouter/openai/gpt-oss-120b",
    embedding_lm="openrouter/openai/text-embedding-3-small",
    embedding_dim=1536,
    reranker_lm="cohere/rerank-4-fast",
    # Ownership
    user_id="edward",
    session_id=None,
    conversation_id=None,
    scope={"agent": "coding-agent", "project": "dspy-agent-tools"},
    # Search
    query_type="hybrid",
    limit=10,
    use_reranker=True,
    rerank_limit_multiplier=10,
    min_relevance_score=None,
    refine_factor=None,
    # Reconciliation
    similarity_threshold=0.85,
    skip_threshold=0.85,
    use_reconciler=False,
    # Tools
    mode="structured",
    name_prefix="memory",
    read_only=False,
    allow_extract=False,
    allow_delete=False,
)
```

| Parameter | Default | Notes |
| --- | --- | --- |
| `uri` | `".lancedb"` | LanceDB directory or URI. |
| `table_name` | `"memories"` | LanceDB table name. |
| `user_id` | `None` | Owner of every read and write. Omit for one shared global scope. |
| `session_id` | `None` | Optional session filter and ownership dimension. |
| `conversation_id` | `None` | Optional conversation filter and ownership dimension. |
| `scope` | `{}` | Custom hierarchical ownership/query dimensions. |
| `extraction_lm` | active DSPy LM | Used by extraction and reconciliation. |
| `embedding_lm` | required | Model string or `dspy.LM`; omitting it raises `ValueError`. |
| `embedding_dim` | inferred | From an existing table or an embedding probe. |
| `reranker_lm` | `None` | Model string, `dspy.LM`, or LanceDB `Reranker`. |
| `query_type` | `"hybrid"` | `"hybrid"` or `"vector"`. |
| `limit` | `5` | Default search limit. |
| `use_reranker` | configured reranker | `None` enables only if `reranker_lm` is set. |
| `rerank_limit_multiplier` | `10` | Extra candidates fetched before reranking. |
| `min_relevance_score` | `None` | SDK default for the query type. |
| `refine_factor` | `None` | Optional LanceDB vector refine factor. |
| `similarity_threshold` | `0.85` | Similarity needed to reconcile as an update. |
| `skip_threshold` | `0.85` | Similarity treated as an already-known duplicate. |
| `use_reconciler` | `False` | LLM reconciliation during semantic upserts; opt in when an extraction LM is configured. |
| `mode` | `"structured"` | `"structured"` (JSON-safe dicts) or `"string"` (readable text). |
| `name_prefix` | `"memory"` | Must produce valid Python identifiers. |
| `read_only` | `False` | Omit write tools. |
| `allow_extract` | `False` | Add `memory_extract`; enables server-side LLM extraction. |
| `allow_delete` | `False` | Add `memory_delete`. |

Configuration is per instance; the adapter instantiates the backend directly
and never calls the SDK's global `configure()`, so two agents in one process can
use different extraction LMs, embedding models, rerankers, and tables.

## Memory taxonomy

The SDK taxonomy is preserved and custom strings pass through unchanged:

- `preference` — user choices, styles, and preferences.
- `semantic` — facts and persistent knowledge.
- `episodic` — past events, decisions, and outcomes.
- `procedural` — learned workflows and reusable lessons.
- `summary` — compressed task or conversation context.
- `artifact` — references to files, URLs, or resources.

Coding agents can also use custom values such as `lesson`, `failure`,
`architecture`, `decision`, `code_pattern`, or `repository_knowledge` without
changing the adapter.

## Multiple stores and scopes

```python
from dspy_agent_tools import MemoryStore

user_memory = MemoryStore(
    user_id="edward",
    embedding_lm="openrouter/openai/text-embedding-3-small",
    name_prefix="user_memory",
    mode="structured",
)
agent_memory = MemoryStore(
    user_id="edward",
    embedding_lm="openrouter/openai/text-embedding-3-small",
    scope={"agent": "coding-agent"},
    name_prefix="agent_memory",
    mode="structured",
)
project_memory = MemoryStore(
    user_id="edward",
    embedding_lm="openrouter/openai/text-embedding-3-small",
    scope={"agent": "coding-agent", "repository": "dspy-agent-tools"},
    name_prefix="project_memory",
    mode="structured",
)

agent = dspy.RLM(
    "task -> report",
    tools=[*user_memory, *agent_memory, *project_memory],
)
```

Scopes are hierarchical filters, not mutually exclusive partitions: a store
with no scope can retrieve memories with any scope for that user, while a store
bound to `{"project": "alpha"}` only sees records whose stored scope includes
that key and value. Add an explicit `{"layer": "user"}` or
`{"layer": "project"}` dimension for exclusive layers.

All stores can share one physical LanceDB table when their embedding
configuration matches. Omitting `user_id` binds a store to the shared global
namespace; those records are isolated from stores bound to explicit user IDs.
ID-based operations (`get`, `update`, `history`, `delete`) validate the resolved
user scope, the bound session/conversation, and scope before touching a record,
and history filters out records outside the bound ownership.

## Read-only knowledge bases

`read_only=True` omits `save`, `extract`, `update`, and `delete` entirely rather
than exposing tools that fail:

```python
knowledge = MemoryStore(
    uri="./data/knowledge",
    table_name="documentation",
    user_id="engineering",
    embedding_lm="openrouter/openai/text-embedding-3-small",
    name_prefix="knowledge",
    read_only=True,
    mode="structured",
)

memory = MemoryStore(
    uri="./data/memory",
    user_id="edward",
    embedding_lm="openrouter/openai/text-embedding-3-small",
    mode="structured",
)

agent = dspy.RLM(
    "question -> answer",
    tools=knowledge + memory,
)
```

The same adapter can therefore serve both persistent agent memory and a
pre-populated knowledge base with a compatible memory schema.

## Application-directed memory

Agent-directed memory is the default: the agent decides what to remember and
when to recall it. For application-directed extraction after a run, call
`remember_run` with the program that ran, its inputs, and the result. It reads
the program's DSPy signature to label and order the user and assistant turns,
then runs the same `upsert_memories(extract=True)` path as `memory_extract`:

```python
memory = MemoryStore(
    user_id="edward",
    embedding_lm="openrouter/openai/text-embedding-3-small",
)
agent = dspy.ReAct("question -> answer", tools=memory)

result = agent(question="How should I design my memory system?")

# Inputs are recovered from DSPy's call trace when available.
memory.remember_run(agent, result)
```

DSPy records each predictor call in `dspy.settings.trace` as
`(predictor, inputs, prediction)`. When inputs are omitted, `remember_run`
scans the trace newest-first for an entry whose output values match `result`
and whose inputs cover the program signature, then uses those matching values.
Explicit arguments always take precedence over trace-inferred values, and
missing fields still raise `ValueError` when the trace is unavailable or stale.
For deterministic use or when traces are disabled, pass inputs explicitly as
keyword arguments or an `inputs` mapping:

```python
memory.remember_run(
    agent,
    result,
    question="How should I design my memory system?",
)
```

The signature comes from `program.signature` for a DSPy module or predictor;
for a composite module without a single `.signature`, pass a signature class
directly:

```python
memory.remember_run(
    QA,  # dspy.Signature subclass
    result,
    inputs={"question": "How should I design my memory system?"},
    memory_type="episodic",
    metadata={"source": "agent-run"},
)
```

The result may be a `dspy.Prediction`, a mapping, an object exposing the
signature's output fields, or a scalar for a single-output signature. The
inferred messages look like:

```python
[
    {"role": "user", "content": "question: How should I design my memory system?"},
    {"role": "assistant", "content": "answer: ..."},
]
```

DSPy predictions do not retain call inputs themselves; `remember_run` recovers
them from the matching `dspy.settings.trace` entry when possible, or accepts
them explicitly. It returns the same rendered records as `memory_extract` and
raises `PermissionError` on a read-only store.

For arbitrary custom message payloads, use the bound SDK directly:

```python
memory.store.upsert_memories(
    contents=[
        {"role": "user", "content": "How should I design my memory system?"},
        {"role": "assistant", "content": result.answer},
    ],
    extract=True,
)
```

`.store` is the SDK's `BoundMemoryStore`, with the same ownership and scope
already applied. The wrapper never intercepts DSPy forwards or adds hidden
extraction calls.

## Toolbox, Patch, Sandbox, and Durable

`Toolbox` accepts `MemoryStore` like any other tool source:

```python
from dspy_agent_tools import MCP, MemoryStore, Skills, Toolbox, bash_exec

agent = dspy.RLM(
    "task -> report",
    tools=Toolbox(
        [
            MemoryStore(
                user_id="edward",
                embedding_lm="openrouter/openai/text-embedding-3-small",
                mode="structured",
            ),
            Skills("./skills", mode="code"),
            MCP(command="my-mcp-server"),
            bash_exec,
        ],
        mode="structured",
    ),
)
```

`Patch` recognizes memory as its own family and injects persistent-memory
guidance alongside the other families:

```python
from dspy_agent_tools import MemoryStore, Patch

agent = dspy.ReAct("question -> answer")
Patch(
    agent,
    tools=MemoryStore(
        user_id="edward",
        embedding_lm="openrouter/openai/text-embedding-3-small",
    ),
)
```

When `MemoryStore` tools are wrapped in `Sandbox`, they stay in the host process
by default because LanceDB connections are process-local and cannot be
serialized across microVM boundaries. Code executing in the VM can still call
the host-side tools through the normal proxy.

The wrapper is independent of DBOS. `Durable` can run memory tools as ordinary
checkpointed tool steps; semantic upserts are not exactly-once by themselves,
so retry-sensitive write paths should account for repeated calls.

## Safety notes

- **Embedding dimension mismatches never drop data.** The SDK raises
  `ValueError` when an existing table's vector dimension differs from
  `embedding_dim`; it does not drop and recreate the table.
- **Deletion is opt-in and soft.** `memory_delete` sets `is_active=False` and
  preserves history; it is only exposed with `allow_delete=True` on a writable
  store.
- **Scopes cannot be overridden by the agent.** Tool arguments never include
  ownership fields, and ID-based operations check ownership before reading,
  updating, or deactivating a record.
- **No raw SQL filters.** `metadata_filter` is a structured dictionary passed
  to the SDK's JSON filter matcher.
- **Recall can be stale.** Guidance injected by `Patch` tells the agent to
  verify recalled information and correct existing memories instead of creating
  contradictory duplicates, and never to store credentials or temporary output.
- **Errors are in-band.** Missing records and out-of-scope IDs behave like
  not-found results; validation and construction errors raise.
