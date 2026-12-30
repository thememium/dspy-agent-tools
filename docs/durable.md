# Durable execution (DBOS 3.6–3.8)

`Durable` turns an existing DSPy agent into a DBOS workflow. Predictor calls
and tool calls become checkpointed steps; a crashed process resumes from the
last completed operation instead of paying for the same LLM and tool calls
again.

## Install

```bash
uv add "dspy-agent-tools[dbos]"
```

Local development needs no configuration: DBOS defaults to a SQLite system
database in the working directory. Production should point at PostgreSQL:

```python
from dspy_agent_tools import Durable

Durable.configure(
    name="my-agents",
    database_url=os.environ["DATABASE_URL"],
)

Durable.dbos_version()  # e.g. "3.8.0"; None when DBOS is not installed
```

Logging is quiet by default: DBOS INFO output and DSPy's direct-`forward`
warning are hidden. Pass `verbose=True` to see them:

```python
Durable.configure(name="my-agents", verbose=True)

# or per agent
agent = Durable(agent_module, name="researcher", verbose=True)
```

An explicit `log_level=` passed to `Durable.configure` takes precedence over
the quiet default.

## Captured inputs and outputs

Tool and predictor steps checkpoint what went in and what came out.
`run.steps()` loads the outputs by default:

```python
for step in run.steps():
    print(step["function_name"], step["output"])
```

A tool step's output contains diagnostic representations of the positional and
keyword arguments plus the returned value:

```python
{
    "__durable_tool_checkpoint__": True,
    "tool": "get_weather",
    "input": {"args": (), "kwargs": {"city": "Paris"}},
    "output": "sunny",
}
```

A predictor step contains its inputs, the parsed prediction fields, and the raw
LM responses captured while the prediction ran:

```python
{
    "__durable_llm_checkpoint__": True,
    "predictor": "react",
    "input": {"args": (), "kwargs": {"question": "...", "trajectory": ""}},
    "output": {"next_thought": "...", "next_tool_name": "..."},
    "output_type": "prediction",
    "usage": None,
    "llm": [["[[ ## next_thought ## ]] ..."]],
}
```

A predictor checkpoint includes plain prediction fields for the DBOS viewer
and the original prediction for lossless replay, including its completions.

The run itself is tracked as well: `run.started` carries the workflow input and
`run.completed` carries the final result. Events are written directly to the
DBOS stream with deterministic event IDs, so the DBOS step list contains only
actual agent work (predictor and tool steps) and no empty `DBOS.writeStream`
bookkeeping rows.

DBOS Argus does not render top-level workflow arguments on its own. The durable
layer also publishes `agent.input`, `agent.output`, and `agent.error` as
workflow events (and `function.*` for `DurableFunction`). They show up in
Argus's Events panel as decoded JSON, without adding a step to the timeline.

Checkpointed results must be serializable. An unserializable result raises a
clear error; it is never replaced with a summary for replay. Diagnostic inputs
and event payloads are rendered separately and may be summarized. The persisted
event stream carries inputs and outputs in summarized form (`tool.started`, `tool.completed`, `llm.started`,
`llm.completed`), so a live UI can render progress without loading step rows.

## Two-line wrapping

```python
import dspy
from dspy_agent_tools import Durable, bash_fetch, web_search

Durable.configure(name="my-agents")  # once at startup
agent = Durable(
    dspy.ReAct("question -> answer", tools=[web_search, bash_fetch]),
    name="researcher",  # stable: recovery looks this workflow up by name
)

result = agent(question="Research the latest advances in RLMs")
print(result.answer)
```

`name=` must remain stable across deployments: it identifies the workflow
function that DBOS replays after a restart. Wrap each module once.

Start in the background and reconnect from any process:

```python
run = agent.start(question="What is new in DBOS?")
print(run.id, run.status())

# later, possibly another process
from dspy_agent_tools import Run

Run.get(run.id).result()
for event in Run.get(run.id).events():
    print(event)
```

Workflow arguments and results are serialized with cloudpickle, so
`dspy.Prediction` round-trips with its attributes intact.

The public surface is typed for type checkers: `Durable(module)` returns
`DurableAgent`, `Durable(fn)` and `@Durable.workflow` return
`DurableFunction`, `Durable.tool(fn)`, `Durable.step(fn)`, and
`@Durable.workflow_tool` preserve the callable's signature, `Durable.durable_object(name)`
registers a `DurableObjectModule` subclass without importing DBOS directly,
`Human(fn)` preserves its name/signature, and `Worker(...)` returns a
`WorkerHandle` with `start`/`enqueue`/`result`. `DurableObjectModule` (DBOS 3.8+)
and `DurableClassModule` are exported when the `[dbos]` extra is installed.

## Workflows and steps

`Durable.workflow` and `Durable.step` are the decorator spelling of
`Durable(fn)` and `Durable.tool(fn)`, mirroring `@DBOS.workflow` and
`@DBOS.step`:

```python
from dspy_agent_tools import Durable

Durable.configure(name="pipeline")


@Durable.step()
def fetch(url: str) -> str:
    return httpx.get(url).text


@Durable.workflow(name="pipeline")
def main(*, url: str) -> str:
    return summarize(fetch(url=url))


main(url="https://example.com")  # run and wait
run = main.start(url="https://example.com")  # background, returns Run
```

`Durable.workflow(...)` returns a `DurableFunction`, so `start`, `enqueue`,
and `schedule` work as they do for `Durable(fn)`. `Durable.step` checkpoints
the call's inputs and output when it runs inside a durable workflow; outside
one it calls the function normally. It also works inside a workflow owned by
another DBOS application, including an async one. Workflow bodies take keyword
arguments only. Both decorators accept the same options as their call-form
equivalents (`name`, `retries`, `queue`, ...).

## Sync and async

Sync callers use everything as written above. Async callers get matching
methods:

- `await agent.acall(...)`, `agent.astart(...)`, `await agent.aenqueue(...)`
  (the same on `DurableFunction`).
- `await run.aresult(...)` and `async for event in run.aevents()`.
- `await Durable.asleep(seconds)` inside async workflows. `Durable.sleep()`
  raises on a running event loop instead of blocking it.
- `await Durable.pause_point_async()`; `Durable.pause_point()` raises on a
  running event loop.
- `await Human.ask(...)`, `await Human.approve(...)`, and
  `await Human(tool)(...)` inside async workflows. The pending request is
  persisted with DBOS's async event API.

`Durable.tool` and `Durable.step` wrappers are context-adaptive: a normal call
returns the value, as before, while a call from a running event loop returns an
awaitable. Inside an async workflow they checkpoint through DBOS async steps;
inside a sync workflow the same wrapper blocks and checkpoints through a sync
step. That keeps one decorated function usable from both styles:

```python
@Durable.step
def sync_lookup(key: str) -> str:
    return cache[key]


@Durable.step
async def async_lookup(key: str) -> str:
    return await client.get(key)


@Durable.workflow(name="lookup")
async def main(*, key: str) -> str:
    return await sync_lookup(key) or await async_lookup(key)
```

Starting a run still performs DBOS's short registration write synchronously;
`aenqueue`, `aresult`, `aevents`, and the async Human paths move blocking
database work off the event loop.

## Human approvals and questions

`Human(tool)` preserves the tool's name, signature, and docstring. The agent
pauses *before* the checkpointed tool step and waits for a persisted message:

```python
from dspy_agent_tools import Durable, Human, bash_exec, read_file

agent = Durable(
    dspy.RLM("task -> summary", tools=[read_file, Human(bash_exec), Human.ask]),
    name="coder",
)

run = agent.start(task="Improve the codebase")
for event in run.events():
    if isinstance(event, ApprovalRequest):
        event.approve()  # or event.reject(reason="...")
    elif isinstance(event, QuestionRequest):
        event.respond(input(event.question))
```

Out-of-band control does not need the agent object:

```python
pending = run.pending()
run.approve(pending[0].id)
run.reject(pending[0].id, reason="create a local commit instead")
run.respond(pending[0].id, answer="develop")

# global inbox across every waiting run
Human.pending()
```

Rejection is returned to the agent as an observation
(`{"status": "rejected", "reason": ...}`), so ReAct/RLM can choose another
action instead of failing the workflow.

Conditional approval:

```python
shell = Durable.tool(
    bash_exec,
    approval=lambda command, **_: command.startswith("git push"),
)
```

`Human.approve("Deploy?")` and `Human.ask("Which branch?")` also work as plain
Python calls: inside a workflow they persist; outside one they prompt the
terminal when it is interactive, and raise `HumanInputRequired` otherwise.

## Durable object workflow tools

Ordinary tools remain steps by default: `Durable` wraps each call in
`DBOS.run_step`, so it gets one checkpointed input/output row inside the agent
workflow. That is the right shape for bounded operations such as bash, file
access, HTTP calls, or a single database query.

DBOS durable objects (DBOS 3.8+) are different. An object such as
`Document.ref("doc-42")` is a long-lived, addressable entity whose state lives
outside any one run, and its `@DBOS.workflow` methods are themselves durable
workflows. DBOS does not allow a workflow to start inside a step, so calling a
durable-object workflow method from inside an ordinary tool fails with an
`AssertionError` (`# Not in a step`). Durable instead detects a bound
`@DBOS.workflow` method and runs it in the agent's workflow body; the call is
recorded as a child workflow (`DBOS.getResult` in the parent) while the object
workflow's own state reads/writes and other steps are checkpointed separately.

```python
from dbos import DBOS, DurableObject


@DBOS.durable_object("Counter")
class Counter(DurableObject):
    @DBOS.workflow()
    def bump(self, by: int = 1) -> int:
        count = self.state.get("count", 0) + by
        self.state.set("count", count)
        return count


counter = Counter.ref("main")
agent = Durable(
    dspy.ReAct("question -> answer", tools=[counter.bump]),
    name="counter-agent",
)
```

The same detection works for `dspy.RLM` and for `dspy.Tool(counter.bump)`
wrappers, and for the Toolbox dispatcher.

Use a workflow tool when:

- The tool calls a durable-object workflow method, or starts/enqueues another
  DBOS workflow.
- The operation belongs to a persistent entity shared across agent runs or
  callers, e.g. a document, chat session, account, or cart.
- The operation needs its own workflow identity: status, cancellation,
  recovery, timeouts, queueing, or Argus visibility independent of the parent
  agent run. A workflow tool can wait for the child or start it in the
  background and return its run ID.
- You need per-entity ordering via a partitioned queue/mailbox, where the
  object ID is the partition key and `partition_concurrency=1`.
- The object operation is itself multi-step (state reads/writes plus external
  work) and benefits from checkpointing each state transition.

Do not turn every tool into a workflow:

- Simple side effects (bash, file read/write, single API/DB call) belong in an
  ordinary checkpointed tool step; a child workflow adds rows and overhead
  without adding useful boundaries.
- Reading or writing durable-object state from an ordinary tool works and runs
  as part of that tool's step, not as separate checkpoints. Use that for simple
  state-only operations.
- Use `Durable.tool(retries=...)` / `Durable.step(retries=...)` when you only
  need retries for one call.

If a regular Python function wraps a durable-object workflow call, mark it so
Durable runs it at workflow level instead of inside a step:

```python
@Durable.workflow_tool
def bump() -> int:
    return counter.bump()
```

`Durable.workflow_tool` works as a decorator with or without parentheses and
accepts plain functions, bound methods, and `dspy.Tool` instances. Workflow
tools are not wrapped in `DBOS.run_step`; they are not checkpointed as a tool
step — the child workflow is the durable unit. `Durable.tool` and
`Durable.tools` leave workflow tools unchanged. Durable-object workflow tools
require DBOS 3.8+; on DBOS 3.6.x there are no durable objects.

## Durable DSPy modules

Two public base classes are available when the `[dbos]` extra is installed (and
lazily exported only then):

- `DurableObjectModule` combines `dbos.DurableObject` with `dspy.Module` for
  DBOS durable objects. It requires DBOS 3.8+.
- `DurableClassModule` combines `dbos.DBOSConfiguredInstance` with `dspy.Module`
  for DBOS class workflows (`@DBOS.dbos_class()`).

### Durable objects

```python
from dspy_agent_tools import DurableObjectModule
# or: from dspy_agent_tools.durable import DurableObjectModule
```

`DurableObjectModule` combines `dbos.DurableObject` with `dspy.Module`, so one
addressable object is both a durable entity and a DSPy module. Decorate the
subclass with `@Durable.durable_object(name)` (the `Durable` spelling of
`@DBOS.durable_object(name)`), build the DSPy program in `__init__` after
`super().__init__()`, and implement `forward` as a `@DBOS.workflow()` method.
Put LM/tool work in `@DBOS.step()` methods so each step is checkpointed.

```python
import dspy
from dbos import DBOS
from dspy_agent_tools import DurableObjectModule, web_search


class QuestionAnswer(dspy.Signature):
    question: str = dspy.InputField()
    chat_history: dspy.History = dspy.InputField()
    answer: str = dspy.OutputField()


@DBOS.durable_object("QuestionAgent")
class QuestionAgent(DurableObjectModule):
    def __init__(self) -> None:
        super().__init__()
        self.program = dspy.ReAct(QuestionAnswer, tools=[web_search])

    @DBOS.workflow()
    def forward(self, question: str) -> dspy.Prediction:
        history = self.state.get("history", default=dspy.History(messages=[]))
        prediction = self.generate_answer(question, history)
        history.messages.append({"question": question, "answer": prediction.answer})
        self.state.set("history", history)
        return prediction

    @DBOS.step()
    def generate_answer(self, question: str, history: dspy.History) -> dspy.Prediction:
        return self.program(question=question, chat_history=history)


DBOS(config={"name": "question-agent"})
DBOS.launch()

agent = QuestionAgent.ref("user-42")
prediction = agent(question="What changed today?")
```

- The object ID (`"user-42"`) addresses persistent state across calls and
  processes; `self.state` is the durable object's key/value store.
- Calling `agent(question=...)` goes through `dspy.Module.__call__` into the
  `@DBOS.workflow()` `forward`, so the call is a durable workflow. Methods
  decorated with `@DBOS.step()` are checkpointed individually; without a step
  boundary, the surrounding workflow is the durable unit.
- Importing `DurableObjectModule` registers a `copyreg` reducer for DSPy
  `SignatureMeta` classes so DBOS's pickle serializer can checkpoint
  `Prediction` values whose completions embed dynamically generated signatures.
  Importable signature classes round-trip by reference; dynamic ones are
  rebuilt from their fields and instructions.
- Requires DBOS 3.8+ because durable objects were added there. Calling it
  without the `dbos`/`dspy` extra raises an `ImportError` with the install hint.

Constructor arguments can be passed through `ref`:

```python
@DBOS.durable_object("QuestionAgent")
class QuestionAgent(DurableObjectModule):
    def __init__(self, model: str) -> None:
        super().__init__()
        self.model = model


agent = QuestionAgent.ref("user-42", model="openrouter/openai/gpt-oss-20b")
```

DBOS itself reconstructs objects with `ref(object_id)` and no constructor
arguments. `DurableObjectModule` caches arguments supplied to `ref` per class and
object ID and replays them when DBOS rebuilds that object in the same process.
The cache is process-local: if a new process may recover or dequeue the object,
supply the same arguments again during startup before DBOS launches, or make
constructor parameters optional from process-wide configuration.

### Combining with `Durable`

A `DurableObjectModule` can also be wrapped with `Durable(...)` so durable-object
identity and state combine with Durable's automatic predictor and tool
checkpointing. For one combined workflow, leave `forward` as a plain method (do
not decorate it with `@DBOS.workflow()`), obtain the object with `.ref(id)`,
and wrap it:

```python
import dspy
from dspy_agent_tools import Durable, DurableObjectModule, web_search


@Durable.durable_object("QuestionAgent")
class QuestionAgent(DurableObjectModule):
    def __init__(self) -> None:
        super().__init__()
        self.program = dspy.ReAct("question -> answer", tools=[web_search])

    def forward(self, question: str) -> dspy.Prediction:
        history = self.state.get("history", default=[])
        prediction = self.program(question=question)
        history.append({"question": question, "answer": prediction.answer})
        self.state.set("history", history)
        return prediction


agent = Durable(QuestionAgent.ref("user-42"), name="question-agent")
run = agent.start(question="What changed today?")
```

In this combined mode:

- The Durable workflow is the run workflow. Predictor calls, ReAct/RLM tool
  calls (including tools nested inside submodules such as `self.program`), and
  durable-object `self.state` operations are checkpointed as steps in that same
  workflow.
- `run.steps()` and `run.events()` include the predictor, tool, and state
  steps; `Run` control, pause/resume, and human approvals apply to the run
  normally.
- Durable instruments submodules recursively, so `ReAct`/`RLM` programs stored
  as child modules expose their tools to checkpointing. Both ReAct and RLM
  (including RLM sandbox host tools and predictions) work in combined mode.

If `forward` or `aforward` is decorated with `@Durable.workflow()` or
`@DBOS.workflow()` (the standalone durable-object mode above), wrapping the
instance with `Durable(...)` still works transparently: Durable unwraps the
outer workflow and runs the method body inside the Durable workflow, so there
is still one run with predictor, tool, and state steps in `run.steps()`. Inside
an async `aforward`, both async calls (`await self.state.get_async(...)`,
`await self.program.acall(...)`) and sync-looking calls (`self.state.get(...)`,
`self.program(...)`, tools) work; sync state operations are routed through the
async state API when an event loop is active. This includes RLM sandbox host
tools and predictors in both sync and awaited async calls.

### DBOS class workflows

`DurableClassModule` fits DBOS's configured-instance class workflow model. It
combines `dbos.DBOSConfiguredInstance` with `dspy.Module`, so instance methods of
a `@DBOS.dbos_class()` subclass can be `@DBOS.workflow()` and `@DBOS.step()`
methods while the class is still a DSPy module.

```python
import dspy
from dbos import DBOS
from dspy_agent_tools import DurableClassModule


@DBOS.dbos_class()
class QuestionModule(DurableClassModule):
    def __init__(self, config_name: str = "QuestionModule") -> None:
        super().__init__(config_name=config_name)
        self.program = dspy.ChainOfThought("question -> answer")

    @DBOS.workflow()
    async def aforward(self, question: str) -> dspy.Prediction:
        return await self.generate_answer(question)

    @DBOS.step()
    async def generate_answer(self, question: str) -> dspy.Prediction:
        return await self.program.acall(question=question)


# Create every configured instance before DBOS.launch().
question_module = QuestionModule(config_name="QuestionModule")
```

- Each instance needs a unique `config_name`. DBOS records it so workflow
  recovery finds the right instance.
- Construct all instances before `DBOS.launch()`. Configured instance state is
  ordinary Python state, not the durable-object key/value store; methods on
  configured instances cannot be scheduled.
- Importing `DurableClassModule` registers the same `SignatureMeta` pickle
  reducer as `DurableObjectModule`, so `dspy.Prediction` values can be
  checkpointed.
- DBOS does not allow mixing configured instances with durable objects:
  `DurableClassModule` subclasses cannot be decorated with
  `@DBOS.durable_object`/`@Durable.durable_object`.

## Workers, queues, and schedules

```python
from dspy_agent_tools import Durable

Durable.queue("research", concurrency=10)

researcher = Durable(
    dspy.ReAct("question -> report", tools=[web_search]),
    name="researcher",
    queue="research",
)
run = researcher.enqueue(question="Compare vector databases")
run.result()

researcher.schedule(
    cron="0 8 * * *",
    inputs={"question": "What is new in AI research?"},
    name="daily-ai-research",
    # schedule="0 8 * * *",  # DBOS-style aliases are accepted too
    # schedule_name="daily-ai-research",
    # context={"question": "What is new in AI research?"},
    # cron_timezone="America/New_York",
    # queue_name="research",
    # queue_partition_key="customer-42",  # requires a queue
    # shard_key="tenant-a",
    # on_conflict="if-changed",  # error | ignore | if-changed | replace
    # automatic_backfill=True,
    # application_name="researcher-worker",  # owner; defaults to this app
)
```

Schedules are safe to declare on every startup. `on_conflict="if-changed"`
(the default) leaves an identical registration untouched, including its
`PAUSED` status and last-fired time, and updates the definition when the cron
expression, context, timezone, queue, backfill setting, shard, or partition key
changes. `on_conflict="error"` restores strict duplicate errors, `"ignore"`
leaves an existing row alone, and `"replace"` always updates the definition. A
schedule name is unique across applications sharing a system database; a
conflicting owner raises instead of silently taking the name over.

The DBOS schedule APIs pass through directly:

```python
from dspy_agent_tools import Durable

# Atomic create/replace using DBOS-style entries, including Durable targets.
Durable.apply_schedules(
    [
        {
            "schedule_name": "daily-ai-research",
            "workflow_fn": researcher,
            "schedule": "0 8 * * *",
            "context": {"question": "What is new in AI research?"},
        }
    ]
)

# Strict create: fails if the schedule already exists.
Durable.create_schedule(
    schedule_name="nightly-cleanup",
    workflow_fn=cleanup_worker,
    schedule="0 0 2 * * *",
    context={"dry_run": False},
)

schedule = Durable.get_schedule("daily-ai-research")
schedule.info()  # DBOS schedule row
schedule.pause()  # also Durable.pause_schedule(name)
schedule.resume()  # also Durable.resume_schedule(name)
run = schedule.trigger()  # also Durable.trigger_schedule(name)
runs = schedule.backfill(start, end)  # also Durable.backfill_schedule(name, start, end)
schedule.delete()  # also Durable.delete_schedule(name)
runs = schedule.runs()  # runs tagged with this schedule_name
runs = Durable.list_runs(schedule_name="daily-ai-research")
```

`Durable.apply_schedules` delegates to `DBOS.apply_schedules`, so validation of
cron expressions, timezones, queues, and registered workflows is DBOS's. It
accepts Durable agents/functions, plain or class `@DBOS.workflow` functions, and
bound durable-object methods:

```python
from dbos import DBOS, DurableObject
from dspy_agent_tools import Durable


@Durable.durable_object("Agent")
class Agent(DurableObject):
    @DBOS.workflow()
    def on_tick(self, scheduled_at, context): ...


agent = Agent.ref("user-42")
Durable.create_schedule(
    schedule_name="agent-user-42-tick",
    workflow_fn=agent.on_tick,
    schedule="*/5 * * * *",
    context={"channel": "email"},
    queue_name="agent_mailbox",
    queue_partition_key=agent.object_id,
)
```

A scheduled `@Durable.workflow` function receives a mapping as keyword inputs by
default; a non-mapping `context=` uses DBOS's two-argument
`fn(scheduled_time, context)` form. If the function declares `scheduled_time`,
`scheduled_at`, or `context` parameters and the mapping does not already supply
them, Durable injects them for the scheduled invocation.

To manage schedules from another application, `Durable.client()` returns the
underlying `DBOSClient` configured with the Durable system database and
application name; its schedule methods take workflow names as strings, exactly
as in DBOS.

Plain functions become queued workers:

```python
@Durable.worker(queue="indexing", concurrency=5)
def index_repository(repo: str) -> dict:
    return {"repo": repo}


index_repository(repo="thememium/dspy-agent-tools")  # run and wait
run = index_repository.enqueue(repo="thememium/dspy-agent-tools")
```

Worker bodies execute at the workflow level. Workflow-level `retries` are not
supported; wrap retryable operations in `Durable.step(retries=...)`. A failed
operation may already have performed an external side effect.

Worker bodies can call `Human.ask`,
start other runs, or schedule work. Wrap individual side effects with
`Durable.tool` when they need their own checkpoint.

The remaining helpers are small on purpose:

```python
Durable.tools([read_file, bash_exec])  # checkpoint a collection
Durable.schedule(agent, cron="0 8 * * *", question="...")
Durable.sleep(3600)  # persisted inside a workflow
Durable.operation_id()  # stable idempotency key in a step
```

Queues and schedules are declared before the first run in a server.
`Durable.launch()` and `Durable.shutdown()` make the lifecycle explicit;
standalone scripts launch automatically on first use.

## DBOS API pass-through

Everything on the public `DBOS` class and the public `dbos` module is also
available on `Durable`. Methods that Durable does not wrap explicitly are
forwarded to `DBOS` with the Durable runtime launched first, so application
code never needs to mix `Durable` and `DBOS` imports. The forwarded APIs carry
the same static types as DBOS, so `ty` understands their arguments and return
types; `Durable.start_workflow` and `Durable.enqueue_workflow` also accept
Durable agents/functions and bind positional arguments for them.

```python
from dspy_agent_tools import Durable

Durable.list_workflows(status="SUCCESS", limit=20)
Durable.get_workflow_status(run.id)
Durable.cancel_workflows([run.id])
Durable.delete_workflows([old.id])
Durable.resume_workflow(run.id)
Durable.fork_workflow(run.id, start_step=2)
Durable.list_queues()
Durable.retrieve_queue("indexing")
Durable.register_queue("indexing", worker_concurrency=4)
Durable.delete_queue("indexing")
Durable.list_workflow_steps(run.id)
Durable.get_all_events(run.id)
Durable.set_latest_application_version("v2")
```

Every item in the DBOS contexts reference is forwarded with matching types:
`start_workflow`, `wait_first`, `send`/`send_bulk`, `recv`, events
(`set_event`/`get_event`/`get_all_events`), `sleep`, `asyncio_wait`,
`run_step`/`reserve_step`, `get_result`, `get_workflow_status`,
`retrieve_workflow`, streams (`write_stream`/`close_stream`/`read_stream`/
`read_stream_offset`), `store_external_object`/`load_external_object`,
`patch`/`deprecate_patch`, and their `_async` forms. The context variables
`logger`, `workflow_id`, `shard_key`, `step_id`, `step_status`, `span`,
`executor_id`, `application_version`, `authenticated_user`,
`authenticated_roles`, and `assumed_role` are exposed as well. Context
managers and types come straight from `dbos`: `SetWorkflowID`, `SetShardKey`,
`SetWorkflowTimeout`, `SetWorkflowAttributes`, `PropagateOtelContext`,
`DBOSContextEnsure`, `DBOSContextSetAuth`, `SetEnqueueOptions`, `Debouncer`,
`ExternalObjectRef`, `ExternalStore`, `SendMessage`, `StepReservation`,
`StepStatus`, `WorkflowStatus`, and `WorkflowSerializationFormat`.
`Durable.Debouncer.create(...)` and `create_async(...)` accept Durable
workflows and preserve debounce argument binding. Scheduling has
explicit async wrappers that also accept Durable targets:
`create_schedule_async`, `apply_schedules_async`, `pause_schedule_async`,
`resume_schedule_async`, `delete_schedule_async`, `get_schedule_async`, and
`list_schedules_async`. `await Durable.sleep_async(...)` mirrors
`Durable.asleep(...)`.

Lifecycle methods map onto Durable's runtime:

- `Durable.destroy(...)` tears down DBOS and resets Durable's runtime state.
- `Durable.reset_system_database(...)` and `Durable.migrate(...)` pass
  directly to DBOS.
- `Durable.client()` returns the underlying `DBOSClient` for its other
  control-plane methods.

## Sharing a DBOS runtime

DBOS is a process-wide singleton. If the application already constructed
`DBOS`, Durable adopts that instance instead of creating one: the live
application name, system database, serializer, and launched state win, and
Durable never launches or destroys it. Do not pass `database_url=` in that
case; a conflicting value raises rather than silently pointing the control
plane at another database. Queues declared with `Durable.queue(...)` and
schedules created with `.schedule(...)` are registered on the live instance
and owned by its application name.

```python
DBOS(config={...})
DBOS.launch()

Durable.configure()  # adopt the live runtime; no name= or database_url=
```

`Durable.configure(manage_runtime=False)` additionally asserts that the
existing instance is already launched; otherwise Durable raises instead of
silently skipping queue registration. `Durable.shutdown()` leaves an adopted
runtime running. Durable also leaves the host's DBOS log level alone unless
you pass `verbose=True` or an explicit `log_level=`.

If the host application must round-trip DSPy predictions, give its `DBOS`
configuration the same serializer Durable uses:

```python
from dspy_agent_tools import CloudpickleSerializer

DBOS(config={..., "serializer": CloudpickleSerializer()})
```

Queue and schedule names are unique across applications sharing one system
database, not just within an application. Use distinct names in a multi-app
deployment, and note that the DBOS scheduler only fires schedules owned by the
application name of the running executor.

## OpenTelemetry tracing

DBOS emits workflow and step spans through the process-wide OpenTelemetry
`TracerProvider`. Install the tracing extra and configure the provider with
`otel()` before the runtime launches; DBOS tracing turns on automatically and
reuses that provider's exporter:

```bash
uv add "dspy-agent-tools[otel]"
```

```python
from dspy_agent_tools import Durable, otel

otel(
    endpoint="http://localhost:4318/v1/traces",
    service_name="my-agents",
)
Durable.configure(name="my-agents")
```

Without `otel()`, pass `otlp_traces_endpoints=["http://localhost:4318/v1/traces"]`
so DBOS builds its own provider and OTLP/HTTP exporter. Pass `enable_otlp=False`
to keep DBOS spans off even when a provider is configured, or
`enable_otlp=True` to force them on. Wrap durable workflow launches in
`Durable.PropagateOtelContext()` to keep one trace across workflow and step
boundaries.

When tracing is active, durable workflow spans carry `input` and `output`
attributes, predictor steps add their parsed output and raw `llm` responses, and
tool steps include their arguments and result. Structured payloads are
JSON-encoded; strings and scalars are stored verbatim.

## Exposing workers to an LLM

`Durable.worker_tools([...])` returns an allowlisted tool set:
`list_workers`, `start_worker`, `worker_status`, `worker_result`,
`cancel_worker`, `wait_for_workers`, `schedule_worker`, and `list_schedules`.
The model can only start pre-registered workers; it cannot register arbitrary
code or unbounded schedules.

```python
agent = Durable(
    dspy.RLM(
        "task -> result",
        tools=[*Durable.worker_tools([researcher, index_repository])],
    ),
    name="orchestrator",
)
```

## Versioning, factories, and run control

Use `version=` to pin the workflow name, and `@Durable.agent` to build a fresh
module per run (important for agents that own browser or MCP sessions):

```python
@Durable.agent(name="coder", version="v3")
def make_coder():
    session = BrowserSession(state_path="./coder-state.json")
    return dspy.RLM("task -> summary", tools=[*Browser(session=session)])


# pin a workflow ID or deadline
run = make_coder.start(task="Review the PR", workflow_id="pr-42", timeout=900)

# queue controls
run = make_coder.enqueue(
    task="Review the PR", delay=60, priority=5, deduplication_id="pr-42"
)
```

Factory parameters are filled from run inputs and consumed before the module
is called; remaining inputs go to the module. Factory parameter names are
reserved, so avoid reusing them for module inputs:

```python
@Durable.agent(name="question-agent")
def question_agent(ref: str):
    return QuestionAgent.ref(ref)


prediction = question_agent(ref="default", question="What is new in DBOS?")
```

`Run` exposes `result(timeout=...)`, `pause()`, `resume()`, `fork(...)`,
`retry()`, `steps()`, and `events()`. Pauses happen before the next predictor
or tool step; call `Durable.pause_point()` inside a plain workflow for an
explicit boundary. `Durable.list_runs(...)` and `Durable.list_schedules(...)`
cover the control plane. An optional authorizer can gate human decisions:

```python
Durable.configure(authorizer=my_application_authorizer)
```

The authorizer receives the tenant recorded on the pending request, not an
authenticated caller identity. The application must authenticate callers and
perform its own access checks for runs, events, results, and control operations;
the authorizer alone is not a multi-tenant security boundary.

Run workers with:

```bash
dspy-durable worker app:durable --queue research --processes 4
```

RLM sandbox sub-agent calls and each `llm_query_batched` prompt are
checkpointed individually. Toolbox discovery checkpoints the resolved catalog
tool, not the generic `call_tool` dispatcher. Give a tool a recovery hook with
`Durable.tool(..., recover=...)` or `Durable(..., recover=...)`; Browser and MCP
tools register their session reconnects automatically.

## What is durable, and what is not

- **LLM predictions** and **ordinary tool calls** are steps. `Durable.tool`
  can wrap a single function; agent instrumentation wraps every predictor and
  tool automatically. Bound durable-object `@DBOS.workflow` methods and tools
  marked with `@Durable.workflow_tool` run at workflow level as child workflows
  instead (see [Durable object workflow tools](#durable-object-workflow-tools)).
- **ReAct, ReActV2, RLM**: the loop itself is deterministic replay. RLM
  regenerates the code from recorded predictions, re-executes it, and reuses
  recorded host tool and `llm_query` results. Sandbox sub-agent predictors and
  tools are instrumented individually, and each `llm_query_batched` prompt is
  its own step. Interpreter state is *not* snapshotted; replay requires the
  generated code to be deterministic.
- **Stateful tools**: Browser and MCP tools expose recovery hooks. Use
  `BrowserSession(state_path=...)` to checkpoint tab URLs, cookies, and
  local/session storage; DOM mutations and in-memory JavaScript state are not
  captured. MCP restarts a closed transport, but any state held privately by
  the server still has to be reconstructed by that server.
- **Side effects are not exactly-once.** DBOS records a completed step, but a
  crash between the external effect and the checkpoint can repeat it. Mark
  non-idempotent tools with `idempotent=False` and use
  `Durable.operation_id()` as an idempotency key:

  ```python
  @Durable.tool(idempotent=False)
  def create_order(customer_id: str) -> dict:
      return api.create_order(customer_id, idempotency_key=Durable.operation_id())
  ```

- Agent errors are recorded as `AgentExecutionError` with the original type
  and message, so `Run.result()` works even when the underlying exception is
  not picklable. Inspect `run.steps()` for the failing operation.
- `Run.cancel()` stops a run; `Run.resume()` resumes an interrupted one.

## Data and operations

Workflow arguments, results, tool inputs and outputs, model responses, and human
requests can be persisted in the DBOS system database and visible in Argus.
Avoid passing secrets as tool arguments and control database and viewer access.
Apply retention and redaction in your application where needed. Replay data is
serialized with cloudpickle: only use a trusted database, since deserializing
untrusted pickle data can execute code.

Keep old workflow versions registered until their runs finish. A name or
version change creates a different workflow identity; test upgrades against
in-flight runs before deploying. Durable supports DBOS 3.6.x through 3.8.x
because the event integration uses DBOS internals.
