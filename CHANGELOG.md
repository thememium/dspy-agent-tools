# Changelog

## Unreleased

### 🚀 Enhancements

- **Quiet MLflow logging**: `mlflow(...)` now accepts `quiet: bool = True`,
  which sets the `mlflow` logger to `ERROR` so INFO and WARNING messages such
  as the async trace-export shutdown notice are hidden. Pass `quiet=False` to
  keep MLflow's default logging.
- **Durable OpenTelemetry payload capture**: DBOS workflow and step spans now
  include `input` and `output` attributes by default. Predictor steps also
  record their raw `llm` responses, and tool steps record their arguments and
  result. Structured values are JSON-encoded strings; no OpenTelemetry provider
  means no extra work.
- **Durable OpenTelemetry configuration**: DBOS workflow and step spans turn
  on automatically when `Durable` constructs its runtime and a
  `TracerProvider` is already configured (for example by `otel()`).
  `Durable.configure(...)` also accepts `enable_otlp=` (to force on or opt out)
  and `otlp_traces_endpoints=` (to install DBOS's own OTLP/HTTP exporter),
  enabling tracing directly without constructing `DBOS` manually. Only trace
  export is configured; the DBOS OTLP logger warning no longer fires.
- **RLM hooks by default**: `dspy-rlm-hooks` is now a core dependency.
  Importing `dspy_agent_tools` patches `dspy.RLM` construction so new agents
  inherit lifecycle hooks automatically; `Patch` applies the same defaults to
  existing agents. Hook configuration survives later `Patch` rebuilds,
  including direct `enable_rlm_hooks(...)` customization.
- **Automatic speculative tool calling**: new and patched `dspy.RLM` agents get
  RLM speculation by default with the `dspy-rlm-hooks` `SpeculationConfig`
  defaults: streaming shadow passes, persistent warm shadow, latency-aware
  claims, speculative `llm_query` and `llm_query_batched`, `max_inflight=8`,
  `max_dispatches_per_turn=2048`, and `timeout_s=5.0`. Pass
  `speculation=SpeculationConfig(...)` to tune it or `speculation=False` to
  disable it.
- **Durable speculative read-only tools**: Durable-wrapped RLM agents now keep
  both durability and speculation for explicitly marked
  `@tool(speculative=True)` read-only tools. The shadow prefetches the pure
  tool outside DBOS, while the real call checkpoints the claimed or raw result
  inside a normal DBOS step at the exact workflow point; durable RLM agents use
  the lazy shadow (`streaming=False`) to preserve predictor checkpoint names.
  `llm_query`/`llm_query_batched`, approvals/`Human` gates, workflow tools,
  toolbox dispatch, durable-object calls, and unmarked tools stay non-speculative
  on their normal durable paths.
- **ReAct speculative tool calling**: newly constructed `dspy.ReAct` and
  `dspy.ReActV2` agents get speculative tool calling automatically on import,
  and `Patch` applies the same defaults to existing agents/rebuilds. Completed calls are
  dispatched while the model streams — native provider tool-call deltas,
  text/JSON `tool_calls`, and legacy `next_tool_name`/`next_tool_args` — and
  real execution claims the prefetched result through the shared
  `dspy-rlm-hooks` speculation store; internal `submit`/`finish` tools are
  excluded and unclaimed calls are evicted at turn end. Pass
  `speculation=SpeculationConfig(...)` to tune it or `speculation=False` to
  disable it; settings survive `Patch` rebuilds. `dspy-rlm-hooks` also exposes
  `Speculator.dispatch(...)` for hosts that already know a concrete tool call.
- **Easy custom speculative tools**: `ToolSpec` and `@tool(...)` accept
  `speculative`, `deterministic`, and `latency_hint_ms`. Marking a pure custom
  tool with `@tool(speculative=True)` is enough — it implies `read_only=True`
  and RLM construction/`Patch` classifies it automatically with no extra
  config or enable call. Read-only alone is not speculative because not all
  tools can run early or more than once; built-in `llm_query` and
  `llm_query_batched` remain speculative by default. `deterministic` and
  `latency_hint_ms` are optional hints, and `speculate_user_tools=True` opts
  in other RLM tools by name.
- **Built-in read-only tools marked speculative**: `read_file`, `bash_ls`,
  `bash_ripgrep`, `bash_ripgrep_batch`, `bash_find`, `bash_find_batch`,
  `bash_glob`, `bash_glob_batch`, the read-only Skills tools, CLI discovery
  tools, and read-only memory tools are annotated `read_only=True,
  speculative=True` so RLM and durable RLM speculation pick them up
  automatically. Network tools (`web_search`, `web_news`, network shell
  fetches), MCP read-only primitives, and browser tools remain non-speculative.
- **OpenTelemetry auto-context**: hook iteration, hook, interpreter, and
  speculation spans parent to the active OpenTelemetry context. Speculation
  shadow dispatches now inherit the turn's captured context, so
  `rlm.speculation.execute` lands under the active iteration/ambient span
  instead of a detached trace root; claim spans continue to link execution.
- **Hook and speculation options on Patch**: `hooks=`, `pre_iteration_hook=`,
  `pre_execution_hook=`, `post_execution_hook=`, `post_iteration_hook=`,
  `otel=OtelConfig(...)`, and `speculation=` are accepted directly by `Patch`
  for `dspy.RLM`; hook/speculation settings persist across rebuilds.
- **Tracing install extras**: `dspy-agent-tools[otel]` and
  `dspy-agent-tools[mlflow]` build on the matching `dspy-rlm-hooks[otel]` and
  `dspy-rlm-hooks[mlflow]` extras. `[all]` includes OpenTelemetry tracing while
  MLflow remains opt-in via `[mlflow]`.
- **Top-level hook API**: the `dspy-rlm-hooks` public surface — hook output
  models, protocols, `enable_rlm_hooks`/`disable_rlm_hooks`, `OtelConfig`,
  `otel()`, `mlflow()`, `SpeculationConfig`, `SpecTool`, and
  `enable_rlm_speculation`/`disable_rlm_speculation` — is re-exported lazily
  from `dspy_agent_tools`.

### 🩹 Fixes

- **Repeated XML output blocks**: DSPy 3.5's `XMLAdapter` rejects repeated
  elements for non-list outputs such as ReAct's `<next_thought>` and
  `<tool_calls>`, failing the whole response when a model emits the next turn's
  block (for example a search step followed by `submit`). Importing
  `dspy_agent_tools` now patches `XMLAdapter` to keep the first block of each
  repeated non-list output field and discard later ones, matching
  `ChatAdapter`'s duplicate-field behavior.
- **Bare tool-call JSON recovery**: some models respond with a raw
  `{"name": "...", "args": {...}}` object (or a `{"tool_calls": [...]}` wrapper)
  instead of the adapter's expected XML/JSON/chat envelope. Importing
  `dspy_agent_tools` now recovers that payload into the `ToolCalls` output field
  for `XMLAdapter`, `JSONAdapter`, and `ChatAdapter`, filling an absent
  `next_thought` with an empty `Reasoning`.
- **Empty LM response retry**: providers occasionally finish with no visible
  text and no tool calls, which DSPy reports as `The LM returned an empty or
  null response.` Importing `dspy_agent_tools` now retries the base adapter call
  once for empty responses (both sync and async, including streaming
  speculation paths) without retrying ordinary parse failures.
- **Malformed XML field boundaries**: `XMLAdapter` rejected otherwise complete
  replies when a closing tag had trailing tokens on the same line, when extra
  duplicate `<tool_calls>` blocks or stray fragments followed the first block,
  when a JSON tool-call string contained a literal closing tag, or when
  `<next_thought>` was empty. The adapter compatibility patch now keeps the
  first valid block per non-list field and discards trailing junk, finds the
  JSON payload boundary before locating the closing tag (escaping XML specials
  in the payload), and normalizes empty `Reasoning` leaves.
- **Consistent native tool-call history**: when an adapter has
  `use_native_function_calling=True` but the configured LM does not support
  native function calling (for example an OpenRouter model), DSPy still
  replayed history as native `tool_call`/`tool_result` messages while the
  prompt asked for text XML `<tool_calls>`. Importing `dspy_agent_tools` now
  runs each adapter call with native mode gated by the LM's capability, so
  history matches the tool-call protocol the prompt actually uses.

### 💥 Breaking changes

- The base install now includes `dspy-rlm-hooks` (and therefore DSPy 3.1+).
- Importing `dspy_agent_tools` enables hooks and speculative execution on newly
  constructed `dspy.RLM` agents by default, and speculative tool calling on
  newly constructed `dspy.ReAct` / `dspy.ReActV2` agents by default; `Patch`
  applies them to existing agents. Use `hooks=False` and/or `speculation=False`
  to restore the previous behavior.

## v0.1.33 (2026-12-27)

[Compare changes](https://github.com/thememium/dspy-agent-tools/compare/v0.1.32...v0.1.33)

### 🚀 Enhancements

- **tooling**: add async wrappers and richer tool metadata (#28) ([e82971b](https://github.com/thememium/dspy-agent-tools/commit/e82971bf4ab2851201436192ebe7fb8f4aba267e))

### Contributors

- Edward Boswell <thememium@gmail.com>

## v0.1.32 (2026-12-24)

[Compare changes](https://github.com/thememium/dspy-agent-tools/compare/v0.1.31...v0.1.32)

### 🚀 Enhancements

- **memory**: enforce required embedding_lm and OpenRouter endpoint config ([cabcffa](https://github.com/thememium/dspy-agent-tools/commit/cabcffa66c294f963280fcb7e9a26af18305ad4e))

### 💅 Refactors

- **memory**: rename mode values from code/search to structured/string and update docs/tests ([3d205b0](https://github.com/thememium/dspy-agent-tools/commit/3d205b037207dc13d18746ce7cfb9b56ca05e149))
- **memory**: add backend cache and refactor MemoryStore init ([9e86998](https://github.com/thememium/dspy-agent-tools/commit/9e869982a75970c22cc52db72932ea494307853d))

### 🏡 Chore

- **deps**: bump dspy-lancedb-memory to 0.1.15 and remove local editable source ([5f2d370](https://github.com/thememium/dspy-agent-tools/commit/5f2d3701b1cd4bffc40967f90d2c86dfe9942adf))

### ✅ Tests

- **memory**: add tests for _resolve_embedding_lm behavior ([a196796](https://github.com/thememium/dspy-agent-tools/commit/a19679662e836fd791141b91d56f2f8e3c98a7af))
- **memory**: add tests for backend caching and key generation ([6dd7b9f](https://github.com/thememium/dspy-agent-tools/commit/6dd7b9fd4911f6fceb063c08dd8aebf57668493a))

### 🎨 Styles

- **test_tools.py**: break long build_memory call arguments ([7be71b3](https://github.com/thememium/dspy-agent-tools/commit/7be71b3628505ef9a3feb6b4437de820ef19c554))

### Contributors

- Edward Boswell <thememium@gmail.com>

## v0.1.31 (2026-12-23)

[Compare changes](https://github.com/thememium/dspy-agent-tools/compare/v0.1.30...v0.1.31)

### 🚀 Enhancements

- **memory**: allow global scope in MemoryStore ([8a3bb24](https://github.com/thememium/dspy-agent-tools/commit/8a3bb24185ff6dd378122fcf86992b4e4b643694))

### 📖 Documentation

- **memory-store**: make user_id optional ([59c1820](https://github.com/thememium/dspy-agent-tools/commit/59c1820046ac5f88c3e5642820db93f7d4d0226c))

### ✅ Tests

- **memory**: add tests for global store isolation and default user_id ([3d467c6](https://github.com/thememium/dspy-agent-tools/commit/3d467c61c40fc45c6d6ffca4b947091866adacf1))

### Contributors

- Edward Boswell <thememium@gmail.com>

## v0.1.30 (2026-12-23)

[Compare changes](https://github.com/thememium/dspy-agent-tools/compare/v0.1.29...v0.1.30)

### 🚀 Enhancements

- **memory**: allow model strings for extraction_lm and embedding_lm ([5056eb3](https://github.com/thememium/dspy-agent-tools/commit/5056eb3f9a47ff17e24960415be6bee2d2fddff3))

### 📖 Documentation

- allow string model names for embedding and extraction ([705f5d4](https://github.com/thememium/dspy-agent-tools/commit/705f5d43d2df50d7de941e7e64929acaec6044cf))
- clarify embedding model requirement for MemoryStore ([a9f0a82](https://github.com/thememium/dspy-agent-tools/commit/a9f0a82822f1ac0e093c9dc2d8d064928e109d41))

### Contributors

- Edward Boswell <thememium@gmail.com>

## v0.1.29 (2026-12-23)

[Compare changes](https://github.com/thememium/dspy-agent-tools/compare/v0.1.28...v0.1.29)

### 🚀 Enhancements

- **memory**: add persistent memory tools and API (#27) ([627c804](https://github.com/thememium/dspy-agent-tools/commit/627c80491e8622d73dae181be1cf5bde2a6520f0))

### Contributors

- Edward Boswell <thememium@gmail.com>

## v0.1.28 (2026-12-20)

[Compare changes](https://github.com/thememium/dspy-agent-tools/compare/v0.1.27...v0.1.28)

### 🚀 Enhancements

- **durable**: support per‑run arguments for agent factories ([8af59dd](https://github.com/thememium/dspy-agent-tools/commit/8af59ddcab4a11e12c508d8b6ab89c30b5bc242d))

### 💅 Refactors

- **durable**: add overload signatures for Durable.agent to improve type safety ([d950fec](https://github.com/thememium/dspy-agent-tools/commit/d950fec1052ce3c676622ce4ce608834baf09e05))

### Contributors

- Edward Boswell <thememium@gmail.com>

## v0.1.27 (2026-12-20)

[Compare changes](https://github.com/thememium/dspy-agent-tools/compare/v0.1.26...v0.1.27)

### 🚀 Enhancements

- **durable**: expose DBOS API with async schedule and workflow support (#26) ([7d8cc7d](https://github.com/thememium/dspy-agent-tools/commit/7d8cc7db487f023c5ebee07ab922bed5e002798b))

### Contributors

- Edward Boswell <thememium@gmail.com>

## v0.1.26 (2026-12-19)

[Compare changes](https://github.com/thememium/dspy-agent-tools/compare/v0.1.25...v0.1.26)

### 🚀 Enhancements

- **durable**: add constructor arg forwarding via ref (#25) ([f47b646](https://github.com/thememium/dspy-agent-tools/commit/f47b646d4aa967704623cd76437b831ac340b738))

### 💅 Refactors

- **mcp/oauth.py**: use typed constant for public client auth ([fe56c63](https://github.com/thememium/dspy-agent-tools/commit/fe56c630e1d2944e2bde7a1e20ea69a85b89c618))
- **mcp/oauth.py**: add nosec comment to token_endpoint_auth_method ([f36bb16](https://github.com/thememium/dspy-agent-tools/commit/f36bb16f857a9ab0f35db2f0b759bf284ba8596c))

### Contributors

- Edward Boswell <thememium@gmail.com>

## v0.1.25 (2026-12-18)

[Compare changes](https://github.com/thememium/dspy-agent-tools/compare/v0.1.24...v0.1.25)

### 🚀 Enhancements

- **mcp**: add OAuth 2.1 authentication support (#24) ([96094e3](https://github.com/thememium/dspy-agent-tools/commit/96094e37878a7ab2e19596c486f2abc8a9228b8a))

### 📖 Documentation

- **readme**: add MCPOAuth options table and clarify login flow details ([3c7319a](https://github.com/thememium/dspy-agent-tools/commit/3c7319ab9b529bc552d861cfb7f3e85fc21194da))

### Contributors

- Edward Boswell <thememium@gmail.com>

## v0.1.24 (2026-12-17)

[Compare changes](https://github.com/thememium/dspy-agent-tools/compare/v0.1.23...v0.1.24)

### 🚀 Enhancements

- **durable**: add dspy module with lazy dbos support and async state (#23) ([17fa7b3](https://github.com/thememium/dspy-agent-tools/commit/17fa7b34e6213042bc1a09d0a80ac7c7dc74edf5))

### Contributors

- Edward Boswell <thememium@gmail.com>

## v0.1.23 (2026-12-17)

[Compare changes](https://github.com/thememium/dspy-agent-tools/compare/v0.1.22...v0.1.23)

### 🚀 Enhancements

- **durable**: add workflow_tool decorator and workflow‑tool support ([7d06e00](https://github.com/thememium/dspy-agent-tools/commit/7d06e0022531b6d4aece9ce1cfdf3755bcaa1e3b))
- **tools**: add dual decorator to support sync/async tool usage (#22) ([126aa00](https://github.com/thememium/dspy-agent-tools/commit/126aa002ef19fa866f78c27c31b2ad364478b786))

### 📖 Documentation

- add Durable object workflow tools docs ([f7b305a](https://github.com/thememium/dspy-agent-tools/commit/f7b305afd54249af3de52560b7640e71d1334715))

### 🏡 Chore

- **deps**: bump dbos support to 3.6.x–3.8.x ([39f8a81](https://github.com/thememium/dspy-agent-tools/commit/39f8a815b2875f5effeaf473e202f25466acd398))

### ✅ Tests

- **durable**: add tests for durable object workflow tools and integration with RLM/React ([9d68405](https://github.com/thememium/dspy-agent-tools/commit/9d68405e2718f63290b0d1d1311200f61840da59))

### Contributors

- Edward Boswell <thememium@gmail.com>

## v0.1.22 (2026-12-15)

[Compare changes](https://github.com/thememium/dspy-agent-tools/compare/v0.1.21...v0.1.22)

### 🩹 Fixes

- **_pydoll.py**: provide missing TargetCrashed exception for pydoll 3.0.0 ([67ba319](https://github.com/thememium/dspy-agent-tools/commit/67ba3196cd83f2ebf4862ccbc8a49280e0671f2d))

### 💅 Refactors

- **dspy-agent-tools**: add nosec comments to suppress false positives ([9b67e45](https://github.com/thememium/dspy-agent-tools/commit/9b67e458054a6fc2bd4dd73b23ac581bc22b6bfa))

### 🏡 Chore

- **pyproject.toml**: exclude tests from bandit security checks ([7495ebc](https://github.com/thememium/dspy-agent-tools/commit/7495ebca8d87dede1245fb333995d1c3c0df4d4e))
- **deps**: pin pydoll-python to 3.0.0 for compatibility ([a0297ef](https://github.com/thememium/dspy-agent-tools/commit/a0297efcb5a9ba9bc65c189f054647e5895c0369))

### Contributors

- Edward Boswell <thememium@gmail.com>

## v0.1.21 (2026-12-07)

[Compare changes](https://github.com/thememium/dspy-agent-tools/compare/v0.1.20...v0.1.21)

### 🚀 Enhancements

- **sandbox**: add sandbox wrapper and toolbox integration (#21) ([f7ef752](https://github.com/thememium/dspy-agent-tools/commit/f7ef7521578375ebabca8efd704c6b3e3d34f544))

### Contributors

- Edward Boswell <thememium@gmail.com>

## v0.1.20 (2026-12-06)

[Compare changes](https://github.com/thememium/dspy-agent-tools/compare/v0.1.19...v0.1.20)

### 🏡 Chore

- **files**: add tree‑sitter dependency and compatibility layer ([074ab9f](https://github.com/thememium/dspy-agent-tools/commit/074ab9f875fa0bb82f414bbb050d95b2edc392d5))

### Contributors

- Edward Boswell <thememium@gmail.com>

## v0.1.19 (2026-12-06)

[Compare changes](https://github.com/thememium/dspy-agent-tools/compare/v0.1.18...v0.1.19)

### 🏡 Chore

- **files**: add tree‑sitter dependency and compatibility layer ([074ab9f](https://github.com/thememium/dspy-agent-tools/commit/074ab9f875fa0bb82f414bbb050d95b2edc392d5))

### Contributors

- Edward Boswell <thememium@gmail.com>

## Unreleased

### 🚀 Enhancements

- **tools**: every exported tool and generated tool list runs synchronously or
- **sandbox**: run MCP and CLI tools inside the guest. An `MCP(...)` tool
- **sandbox**: add `Build.default()` and the packaged `DEFAULT_DOCKERFILE` so
- **sandbox**: reuse a named `ephemeral=False` sandbox by starting it again
- **sandbox**: add `secrets=` and `Secret(...)` for microsandbox credential
- **sandbox**: add `keep_alive=True` to leave an owned microVM running when the
- **sandbox**: group advanced options into `Build`, `Provisioning`, and
- **sandbox**: add a top-level `network` option. Tool calls are blocked from
- **durable**: add a DBOS-backed `Durable` layer for agents, tools, and
- **durable**: adopt an existing process-wide DBOS runtime instead of
- **durable**: make `schedule()` idempotent across restarts with
- **durable**: align scheduling with DBOS: pass-through `create_schedule`, `apply_schedules`, `pause_schedule`, `resume_schedule`, `delete_schedule`, `trigger_schedule`, and `backfill_schedule`; accept durable-object methods, `queue_partition_key`, `shard_key`, scheduled-time context, `Schedule.runs()`, and `list_runs(schedule_name=...)`.
- **durable**: pass through the rest of the public `DBOS` API from `Durable`, including workflow management, queues, events/streams, workflow context helpers, async variants, and lifecycle methods.
- **durable**: expose the complete DBOS contexts reference with matching static types, including DBOS module exports, context managers, workflow context variables, workflow adapters, and Debouncer support.
- **durable**: expose the installed DBOS version via `Durable.dbos_version()` and list the supported DBOS range next to Durable.
- **durable**: export `CloudpickleSerializer` for host applications that share
- **durable**: sync/async parity. `Durable.tool`/`Durable.step` wrappers return
- **durable**: type the public API (`Durable(...)` overloads,
- **durable**: quiet logging by default. `Durable.configure(verbose=True)` or
- **durable**: checkpoint exact tool inputs and outputs, plus predictor inputs,
- **durable**: record the full agent/function workflow input and result in
- **durable**: publish `agent.input`/`agent.output`/`agent.error` workflow
- **durable**: add `@Durable.workflow` and `@Durable.step` as the DBOS-style
- **durable**: instrument RLM sandbox sub-agent predictors and tools instead
- **durable**: add cooperative `Run.pause()`/`Run.resume()` and
- **durable**: add tenant-scoped human requests and a
- **durable**: browser sessions can checkpoint tabs, cookies, and local/session
- **durable**: Toolbox discovery runs the resolved catalog tool as the step
- **durable**: add opt-in session recovery for browser tabs and MCP
- **durable**: add agent/function `version=` names, `@Durable.agent` factories,

### 🐛 Bug Fixes

- **durable**: support bound durable-object workflow methods as ReAct/RLM tools
- **durable**: run `Worker` handles and orchestration tools at workflow level
- **durable**: reject `Durable.sleep()` inside a checkpointed step with an
- **durable**: treat `MAX_RECOVERY_ATTEMPTS_EXCEEDED` as terminal so

## v0.1.18 (2026-11-22)

[Compare changes](https://github.com/thememium/dspy-agent-tools/compare/v0.1.17...v0.1.18)

### 💅 Refactors

- **pytest**: enable parallel test execution with pytest‑xdist ([71cbeaf](https://github.com/thememium/dspy-agent-tools/commit/71cbeaf22141336fa780e3661d5b2cb026a2785a))

### 🏡 Chore

- **deps**: bump usechange to 0.1.53 ([3a054c3](https://github.com/thememium/dspy-agent-tools/commit/3a054c3d54be4fc7c15ca86815b2b765fdaf46e8))

### Contributors

- Edward Boswell <thememium@gmail.com>

## v0.1.17 (2026-11-16)

[Compare changes](https://github.com/thememium/dspy-agent-tools/compare/v0.1.16...v0.1.17)

### 🚀 Enhancements

- **mcp**: allow MCP tool arguments that are not valid Python identifiers ([fd0cfb2](https://github.com/thememium/dspy-agent-tools/commit/fd0cfb2a1bc353b3c22619c273448ad6ca075eb9))

### 💅 Refactors

- return signature and renames from _mcp_signature ([7e5dcdb](https://github.com/thememium/dspy-agent-tools/commit/7e5dcdba8f743ba421e338ee546212de560153c3))
- **mcp**: pass renames to _as_sync_capable for proper signature handling ([99dabbd](https://github.com/thememium/dspy-agent-tools/commit/99dabbd24d9f93e3863f9e28ec85cb9d9b8bbc59))

### Contributors

- Edward Boswell <thememium@gmail.com>

## v0.1.16 (2026-11-16)

[Compare changes](https://github.com/thememium/dspy-agent-tools/compare/v0.1.15...v0.1.16)

### 🚀 Enhancements

- browser show cursor in recordings (#18) ([fcc55ad](https://github.com/thememium/dspy-agent-tools/commit/fcc55adecb687a09b72c977b86f1c458a269dc62))

### 📖 Documentation

- **browser**: add browser lifecycle section to clarify session handling ([1eeca67](https://github.com/thememium/dspy-agent-tools/commit/1eeca67a058d44a7787613593c5aa59a23212b11))
- add Browser lifecycle cleanup example ([8e308e7](https://github.com/thememium/dspy-agent-tools/commit/8e308e7ea5a690214b01cd0df41cd06b7ed077c2))

### Contributors

- Edward Boswell <thememium@gmail.com>

## v0.1.15 (2026-11-16)

[Compare changes](https://github.com/thememium/dspy-agent-tools/compare/v0.1.14...v0.1.15)

### 🚀 Enhancements

- browser improvements (#17) ([d3045ef](https://github.com/thememium/dspy-agent-tools/commit/d3045ef7f9277570440e4163f51a93f026ad7461))
- **pyproject**: add an `all` extras grouping optional bridges ([5bdd8ff](https://github.com/thememium/dspy-agent-tools/commit/5bdd8ff105e8af47300f7cd90249274420421bc2))

### 📖 Documentation

- add `[all]` optional bridge install example to README ([1200904](https://github.com/thememium/dspy-agent-tools/commit/120090447d9858adc7cb310d0a76366b1272b4df))

### Contributors

- Edward Boswell <thememium@gmail.com>

## v0.1.14 (2026-11-15)

[Compare changes](https://github.com/thememium/dspy-agent-tools/compare/v0.1.13...v0.1.14)

### 📖 Documentation

- improve pyproject.toml description ([83c403d](https://github.com/thememium/dspy-agent-tools/commit/83c403d63694e39d17091dc9b2f76164a0121b19))

### Contributors

- Edward Boswell <thememium@gmail.com>

## v0.1.13 (2026-11-15)

[Compare changes](https://github.com/thememium/dspy-agent-tools/compare/v0.1.12...v0.1.13)

### 🚀 Enhancements

- agent patch (#15) ([2f1692c](https://github.com/thememium/dspy-agent-tools/commit/2f1692c4e2e31cc74de2291ff516a2bc380be46c))

### 💅 Refactors

- agent tools (#16) ([9a97a17](https://github.com/thememium/dspy-agent-tools/commit/9a97a17863ebc8ec8887cd4b5a18dee7a9486355))

### 📖 Documentation

- **README**: reorganize patching agent documentation to clarify usage ([f2d0396](https://github.com/thememium/dspy-agent-tools/commit/f2d03965eedef765ab7b31ac7ba753616d78e02b))
- **README**: add “With a coding agent” section ([e249afb](https://github.com/thememium/dspy-agent-tools/commit/e249afb92f099337d0db807b814f8fc2e79ea554))

### 🏡 Chore

- **pyproject.toml**: bump usechange to 0.1.49 ([c38ba5c](https://github.com/thememium/dspy-agent-tools/commit/c38ba5cd525b9d488bd347a203a05978fc25480d))

### Contributors

- Edward Boswell <thememium@gmail.com>

## v0.1.12 (2026-11-15)

[Compare changes](https://github.com/thememium/dspy-agent-tools/compare/v0.1.11...v0.1.12)

### 🚀 Enhancements

- add browser tool (#14) (#14) ([76eb3e0](https://github.com/thememium/dspy-agent-tools/commit/76eb3e0fd88e09d1d6cc98ed153144435df24edc))
- add skills (#13) (#13) ([d11968d](https://github.com/thememium/dspy-agent-tools/commit/d11968d640c3e887fe26bb0173289e34dde170d0))

### 🎨 Styles

- **readme,docs**: adjust code block formatting and spacing ([e583e8f](https://github.com/thememium/dspy-agent-tools/commit/e583e8f55620dec6890e037a3f60340e7ec1d82f))

### Contributors

- Edward Boswell <thememium@gmail.com>

## v0.1.11 (2026-11-13)

[Compare changes](https://github.com/thememium/dspy-agent-tools/compare/v0.1.10...v0.1.11)

### 🚀 Enhancements

- add delete files tool (#12) (#12) ([eb29454](https://github.com/thememium/dspy-agent-tools/commit/eb294543c207828718bfe5d527139cdd67b4b5a1))

### Contributors

- Edward Boswell <thememium@gmail.com>

## v0.1.10 (2026-11-11)

[Compare changes](https://github.com/thememium/dspy-agent-tools/compare/v0.1.9...v0.1.10)

### 🚀 Enhancements

- **bash.py**: add grep/find fallback for missing ripgrep/fd ([9b7fef9](https://github.com/thememium/dspy-agent-tools/commit/9b7fef99a786d33a0ec2dc7427ef95a650290f64))
- **bash**: add CLI fallback engine when rgapi is missing ([fd5ec0a](https://github.com/thememium/dspy-agent-tools/commit/fd5ec0ad0780c794e85ab20dc64eab1a14bbe613))

### 💅 Refactors

- **bash**: add CLI engine fallback for rgapi ([8c39901](https://github.com/thememium/dspy-agent-tools/commit/8c39901f574582fb8d5dbf192f9a0a511b953cb1))
- **dspy_agent_tools/bash**: lazy‑import rgapi and catch ImportError ([da9ac15](https://github.com/thememium/dspy-agent-tools/commit/da9ac159ea64e48e827b8da5b288adbc1ee67e7b))

### 📖 Documentation

- **README**: clarify fallback to grep/find when rg/fd missing ([e9dd295](https://github.com/thememium/dspy-agent-tools/commit/e9dd295655004693c69d86ab5c82c30dba15a2ad))
- **README**: clarify rgapi fallback to binaries ([d7877e8](https://github.com/thememium/dspy-agent-tools/commit/d7877e87f89c287bdc26dda9ce8a36acbc439659))

### 🏡 Chore

- **pyproject.toml**: enforce 100% coverage for CI ([813ca11](https://github.com/thememium/dspy-agent-tools/commit/813ca118096815255d7fa5cd1631fc386c4e28bb))

### ✅ Tests

- **bash**: expand bash tool test coverage and adjust error messages ([bc48d1b](https://github.com/thememium/dspy-agent-tools/commit/bc48d1b55cb1c5c5e719ef173cadc7ce3713cb09))
- add tests for missing rgapi handling and import resilience ([c36ebb8](https://github.com/thememium/dspy-agent-tools/commit/c36ebb8bfe709c2d6c1b38af6771c1e835a67bcc))

### Other Changes

- Merge pull request #11 from thememium/eboswell/fix/rgapi-loading (#11) ([1af1a0a](https://github.com/thememium/dspy-agent-tools/commit/1af1a0a9ffee471ce6dddf0138db75e8c9118317))

### Contributors

- Edward Boswell <thememium@gmail.com>

## v0.1.9 (2026-10-31)

[Compare changes](https://github.com/thememium/dspy-agent-tools/compare/v0.1.8...v0.1.9)

### 🩹 Fixes

- adds mcp server retry for read only tools (#10) (#10) ([9fae39b](https://github.com/thememium/dspy-agent-tools/commit/9fae39b9e8ea5037740ae46543da4686142de812))

### Contributors

- Edward Boswell <thememium@gmail.com>

## v0.1.8 (2026-10-31)

[Compare changes](https://github.com/thememium/dspy-agent-tools/compare/v0.1.7...v0.1.8)

### 🚀 Enhancements

- **cli**: add arguments parsing, usage hints, and docs updates ([1e09f47](https://github.com/thememium/dspy-agent-tools/commit/1e09f4791849c19d72b86db9280aac230e583893))
- **cli**: add max_output_chars to cap command output size ([bcf5505](https://github.com/thememium/dspy-agent-tools/commit/bcf5505d5440cdbb3ce95acc22d524e3bad56fbd))
- **cli**: add include_search flag to factory and toolbox ([980f8bc](https://github.com/thememium/dspy-agent-tools/commit/980f8bc240fe3ceec73835413399da9cd77e5bb6))
- **cli**: support help flag as command and add no_help command ([219a7ef](https://github.com/thememium/dspy-agent-tools/commit/219a7efe671d05f3a6b8e486814751fff1af6eff))
- **cli**: support custom help flag for discovery ([22a337c](https://github.com/thememium/dspy-agent-tools/commit/22a337c61ed05b9e00fa39995ae011ffe899e379))
- **cli**: add JSON flag support and legacy command ([5a87854](https://github.com/thememium/dspy-agent-tools/commit/5a8785454258b502be93d5d1bbbdd7116afb25dd))
- **cli**: add JSON support flag to CLI discovery and command execution ([583dad5](https://github.com/thememium/dspy-agent-tools/commit/583dad567689c6d33864886f6972b76a9ae2796d))
- **dspy_agent_tools/__init__**: expose CLI helper classes Arg, Argument, Command, Option ([4a534a3](https://github.com/thememium/dspy-agent-tools/commit/4a534a3c04f22f4dd4c454944a1f8c07b217b2db))
- **cli**: add explicit command definitions and refactor CLI tool builder ([9ab8315](https://github.com/thememium/dspy-agent-tools/commit/9ab8315b2f4e7a8aea1c28de14966c9048478521))
- **cli**: add lazy discovery of executable commands via --help ([318dc03](https://github.com/thememium/dspy-agent-tools/commit/318dc0392ad29dc49ecb1580c76e35bc241d3b95))
- **dspy_agent_tools**: expose CLI and CLITools in package __all__ ([07638f0](https://github.com/thememium/dspy-agent-tools/commit/07638f059545ab517903b4821adc051fa7c4af92))
- **bash.py**: add optional env to subprocess execution ([d58beab](https://github.com/thememium/dspy-agent-tools/commit/d58beab2d9514cd720285461e906bacefeef6e99))
- **dspy_agent_tools**: add CLI discovery tools ([4066217](https://github.com/thememium/dspy-agent-tools/commit/4066217763a12853c18e28fa22034f391bc23014))

### 🩹 Fixes

- **test_cli**: correct flag kind, enrich error suggestions ([7e6ca75](https://github.com/thememium/dspy-agent-tools/commit/7e6ca75ce2eb7c715a10e4a7c57d91ba23201e54))

### 💅 Refactors

- **dspy_agent_tools/cli.py**: add include_search flag to control search_commands, adjust discovery behavior and update documentation ([3917c21](https://github.com/thememium/dspy-agent-tools/commit/3917c212a5632953b9b5e5a82904c20628f8b09e))
- **dspy_agent_tools**: relocate Arg to cli module, remove from exports ([b83d3cc](https://github.com/thememium/dspy-agent-tools/commit/b83d3cccaabf956724f05a9aaee2c325b0d1cca5))
- **dspy_agent_tools**: remove unused Arg from CLI imports ([17e6b59](https://github.com/thememium/dspy-agent-tools/commit/17e6b59c5f068d642f5e75ba37588c1669d2ea46))
- **cli.py**: remove legacy Arg from public API and update docs ([8e028ae](https://github.com/thememium/dspy-agent-tools/commit/8e028aec58642575f43d977113ca1bdf3968bbd5))
- **cli**: update Command constructor usage to keyword arguments ([8e10539](https://github.com/thememium/dspy-agent-tools/commit/8e10539f157f214729cc12e3f860ce7416d54a87))
- **dspy_agent_tools/cli.py**: make CLI argument classes keyword‑only and rename path to command ([73e1848](https://github.com/thememium/dspy-agent-tools/commit/73e1848d5bb8fb55e8d2d694b1e6dbb2f589b347))
- **cli.py**: add pragma no cover to defensive flag name check ([9ef48dc](https://github.com/thememium/dspy-agent-tools/commit/9ef48dcd51cc04fa0cdb3a097864a00926f1022b))

### 📖 Documentation

- **contributing**: improve project structure diagram and add import section ([5774e17](https://github.com/thememium/dspy-agent-tools/commit/5774e179944c51bdefeb79a57b2b2cbe27f6df2f))
- clarify CLI tool behavior and include_search option ([fcc18ed](https://github.com/thememium/dspy-agent-tools/commit/fcc18ed09101538ce52d55bc87fe2440dcdb2725))
- **readme**: add detailed help_flag description for better CLI usage ([55849f9](https://github.com/thememium/dspy-agent-tools/commit/55849f95a47a6adfd6adc2a7b49e09af8ce3a697))
- **README**: clarify Argument and Option as the only public declaration helpers ([0697452](https://github.com/thememium/dspy-agent-tools/commit/0697452dc1b88928d992e84181bbf49bc9a4d1fe))
- add json_flag description to README ([dbddbd8](https://github.com/thememium/dspy-agent-tools/commit/dbddbd8734a02e8d631768e8518c14621e1baf64))
- **README**: update CLI example syntax for clarity and consistency ([68bde6d](https://github.com/thememium/dspy-agent-tools/commit/68bde6d47ccc5b55fec21f18a86e54b4dae309ac))
- **README**: add explicit CLI commands section and update CLI description ([961eb1c](https://github.com/thememium/dspy-agent-tools/commit/961eb1cbf6769a6adaacf2f7a90ec19fde7c6490))
- add CLI documentation and update tool families list ([17a360d](https://github.com/thememium/dspy-agent-tools/commit/17a360d76e64d4f4453f1bcc9b71ecfc2d40f242))

### ✅ Tests

- extend smoke test to include Arg, Argument, Command, Option ([13c4b38](https://github.com/thememium/dspy-agent-tools/commit/13c4b3886c2519f4c4c49fe8bff4ba2af73793c7))
- add explicit command and argument handling tests ([79b7657](https://github.com/thememium/dspy-agent-tools/commit/79b76578eddd84d74783d41dfaec7f07ddcdae07))
- **test_cli**: add parse_flag helper to simplify flag parsing tests ([9db9702](https://github.com/thememium/dspy-agent-tools/commit/9db9702570df733844cedeafa7a6c802bef2d514))
- add comprehensive edge case tests for CLI parsing and discovery ([0401673](https://github.com/thememium/dspy-agent-tools/commit/04016734621af4377cd79b8cbf2706200a14bb13))
- **cli**: add extensive test suite for CLI module ([ec07069](https://github.com/thememium/dspy-agent-tools/commit/ec070690232b4356ed530ea859694ab10d4ccf74))
- **test_smoke**: include CLI and CLITools in EXPECTED_EXPORTS ([767e589](https://github.com/thememium/dspy-agent-tools/commit/767e589fe0e5e33477248f9f991ccea3c48ff737))

### Other Changes

- Merge pull request #9 from thememium/eboswell/feat/add-cli-tool-caller (#9) ([324795b](https://github.com/thememium/dspy-agent-tools/commit/324795b738d7065adb72b920bfca89671acd83e6))

### Contributors

- Edward Boswell <thememium@gmail.com>

## v0.1.7 (2026-10-30)

[Compare changes](https://github.com/thememium/dspy-agent-tools/compare/v0.1.6...v0.1.7)

### 🚀 Enhancements

- add tool search modes (#8) (#8) ([9b50e53](https://github.com/thememium/dspy-agent-tools/commit/9b50e53eac6de73f6920853ce003cc8c12a03284))
- add mcp tool (#7) (#7) ([10ee278](https://github.com/thememium/dspy-agent-tools/commit/10ee27878b45efc888d0e9d0ca2bc4f1be2f4b97))

### Contributors

- Edward Boswell <thememium@gmail.com>

## v0.1.6 (2026-10-30)

[Compare changes](https://github.com/thememium/dspy-agent-tools/compare/v0.1.5...v0.1.6)

### 🚀 Enhancements

- **search**: add failover search with retries and status ([12c6983](https://github.com/thememium/dspy-agent-tools/commit/12c6983244129ba4c95cb8e73085311622efc7cd))

### 📖 Documentation

- **readme**: update Search section to show multi‑engine web and news search with failover ([6b489c2](https://github.com/thememium/dspy-agent-tools/commit/6b489c22abfb766a2fd298205d35a48e22b79c70))

### ✅ Tests

- **search**: extend test coverage for search utilities ([f027d06](https://github.com/thememium/dspy-agent-tools/commit/f027d06dfe88ff6985fe175f557a0d2275de0c12))

### Other Changes

- Merge pull request #6 from thememium/eboswell/feat/improved-web-search-engines-retries-failovers (#6) ([1293280](https://github.com/thememium/dspy-agent-tools/commit/12932809774bb3bd2cd1eafc497b4cfb3ae37e21))

### Contributors

- Edward Boswell <thememium@gmail.com>

## v0.1.5 (2026-10-19)

[Compare changes](https://github.com/thememium/dspy-agent-tools/compare/v0.1.4...v0.1.5)

### 🚀 Enhancements

- **bash.py**: remove output truncation and switch to token‑based junk detection ([4837577](https://github.com/thememium/dspy-agent-tools/commit/4837577a6463ba61b28d0fd482dc7efcf1065127))

### 🩹 Fixes

- **bash**: eliminate old output cap and correct content filtering ([0b172f1](https://github.com/thememium/dspy-agent-tools/commit/0b172f15346a1f79172cbaec2e463bdff3677e67))

### 📖 Documentation

- **README**: change output truncation behaviour to return full output ([6ccbc6a](https://github.com/thememium/dspy-agent-tools/commit/6ccbc6aa784e0dcf30a54438ea635b41eb9ec7f8))

### 🏡 Chore

- **deps**: update dependency versions to newer releases ([9468237](https://github.com/thememium/dspy-agent-tools/commit/94682379b3f881166788d36dcf898843e11452b3))

### ✅ Tests

- **bash**: add tests for junk element detection and removal of unwanted tags, attributes, and comments ([baf9fa2](https://github.com/thememium/dspy-agent-tools/commit/baf9fa28e6942c4bf9d7f87ecd613bd02de3f570))

### Contributors

- Edward Boswell <thememium@gmail.com>

## v0.1.4 (2026-10-10)

[Compare changes](https://github.com/thememium/dspy-agent-tools/compare/v0.1.3...v0.1.4)

### 🩹 Fixes

- **search**: stop auto‑appending '-en' to two‑letter region codes ([50e6056](https://github.com/thememium/dspy-agent-tools/commit/50e6056cad171a3e35aa1cb4bde8068029680271))

### 💅 Refactors

- **search.py**: extend REGION_RE to allow 3‑letter region codes ([859816a](https://github.com/thememium/dspy-agent-tools/commit/859816ab626f0d0d581e2fcebef9f1322db3bf40))
- **search**: normalize region codes for DuckDuckGo ([83d8357](https://github.com/thememium/dspy-agent-tools/commit/83d83579705ddec5f1ec1da40c8e9b391cf11d43))

### ✅ Tests

- **search**: update default region logic and add region coercion tests ([dd55208](https://github.com/thememium/dspy-agent-tools/commit/dd552084373db0f1df77ba05b5e34d792cafa9e6))

### Contributors

- Edward Boswell <thememium@gmail.com>

## v0.1.3 (2026-10-10)

[Compare changes](https://github.com/thememium/dspy-agent-tools/compare/v0.1.2...v0.1.3)

### 🚀 Enhancements

- **.github/ISSUE_TEMPLATE**: add bug report issue template ([38606b2](https://github.com/thememium/dspy-agent-tools/commit/38606b24fa0e15ad85c618bced58f33082d65b96))

### 📖 Documentation

- **readme**: reformat bash_ripgrep_batch example call ([594bc33](https://github.com/thememium/dspy-agent-tools/commit/594bc337a22e8a80a766f8e183ead52b13edf400))
- **.github**: add contributing guide ([4663e4a](https://github.com/thememium/dspy-agent-tools/commit/4663e4ad8499db57c734f893ca2e5dea804d87ba))
- add SECURITY.md with vulnerability reporting guidelines ([203d410](https://github.com/thememium/dspy-agent-tools/commit/203d4109273210f56129e9f9fbeb539a93213fae))
- add MIT license ([3e8d420](https://github.com/thememium/dspy-agent-tools/commit/3e8d420548596fa6bb057ea8e444735d50d4948c))

### 🏡 Chore

- **pyproject**: enable license metadata ([8a5d6c1](https://github.com/thememium/dspy-agent-tools/commit/8a5d6c1246119dcd3f5beff71c0b749844a5caef))
- **pyproject**: remove dspy_agent_tools script entry ([f7919bc](https://github.com/thememium/dspy-agent-tools/commit/f7919bcff2c319684fdd474c9fda67d1a9fcee48))

### ✅ Tests

- add smoke tests for built distribution mappings and metadata ([0b0eb6d](https://github.com/thememium/dspy-agent-tools/commit/0b0eb6d06ec6b4685f158df74d919785fe3961dd))

### 🤖 CI

- **publish**: add workflow for automatic PyPI releases ([57a50f5](https://github.com/thememium/dspy-agent-tools/commit/57a50f5a5de24ae9143911a138e1c3edbffcbda9))

### Other Changes

- Merge pull request #5 from thememium/eboswell/chore/license-and-open-source-setup (#5) ([7bf8faf](https://github.com/thememium/dspy-agent-tools/commit/7bf8fafd23e25cde2335fb8fbf5cf030a5b35f63))

### Contributors

- Edward Boswell <thememium@gmail.com>

## v0.1.2 (2026-10-10)

[Compare changes](https://github.com/thememium/dspy-agent-tools/compare/v0.1.1...v0.1.2)

### 🚀 Enhancements

- **dspy_agent_tools**: expose bash_glob and bash_glob_batch ([ebf5635](https://github.com/thememium/dspy-agent-tools/commit/ebf5635a8ef9694a67b723c4461f174c3009adca))
- add glob-based lookup utilities to dspy_agent_tools/bash.py ([a115d07](https://github.com/thememium/dspy-agent-tools/commit/a115d074d745c982554afe28ea274c9460bf0f1d))
- **test**: add comprehensive tests for file utilities ([57fcd98](https://github.com/thememium/dspy-agent-tools/commit/57fcd984dde2ebbadbc86e5c265a360dce70bbe1))
- **dspy_agent_tools**: expose additional utility functions ([594ca19](https://github.com/thememium/dspy-agent-tools/commit/594ca1907c110fb85daf22c961f628d2e56c231c))
- **dspy_agent_tools**: add DuckDuckGo search utilities ([49c3ede](https://github.com/thememium/dspy-agent-tools/commit/49c3ede6658651a39f36ab97e256f0e39573e167))
- **dspy_agent_tools**: expose run_command tool in package exports ([e643087](https://github.com/thememium/dspy-agent-tools/commit/e64308757da7b0c859a0d74dd1a09accb0fcf397))
- **dspy_agent_tools**: add bash command runner ([d883674](https://github.com/thememium/dspy-agent-tools/commit/d883674ddba1b9b3f946e849a53717a85250e447))
- **dspy_agent_tools/files**: add multi‑mode editing with optimistic concurrency and block support ([c572b8c](https://github.com/thememium/dspy-agent-tools/commit/c572b8c7b0a0ba04df50117bcf730a5c78ac62a8))
- **files**: add read/write/edit helpers with snapshot concurrency ([0bf463a](https://github.com/thememium/dspy-agent-tools/commit/0bf463a328783cbb253e4d6916d00672a85bfeef))

### 🩹 Fixes

- **bash.py**: correct flag handling & timeout logic for rgapi ([e4f0974](https://github.com/thememium/dspy-agent-tools/commit/e4f0974f48330d5f5ad32af30f686ef6b4d29e0d))
- **files**: handle numbered prefixes in edit_file ([b3e5634](https://github.com/thememium/dspy-agent-tools/commit/b3e5634628f43c03a522bb5fe1627b29e63efa8f))

### 💅 Refactors

- **bash_agent_tools**: replace ripgrep/fd subprocesses with rgapi ([9bbb53a](https://github.com/thememium/dspy-agent-tools/commit/9bbb53a07abb89115527c997c17e3c942d46abb6))
- **dspy_agent_tools/files.py**: simplify guard for old_text ([3dd4394](https://github.com/thememium/dspy-agent-tools/commit/3dd439420b2f925a6bb19134766fdb588cfd5834))
- **dspy_agent_tools/__init__.py**: rename bash tool exports to descriptive names ([1c10b26](https://github.com/thememium/dspy-agent-tools/commit/1c10b260d84ae71be6d5f6f0af86e4bb72f1c134))
- **bash_tools**: rename tools to bash_* prefixes and add bash_fetch & bash_ls ([931166a](https://github.com/thememium/dspy-agent-tools/commit/931166ad9289362b49ec554e67b47b469f0eb34c))
- **bash.py**: unify shell execution logic and add batch utilities ([e3fb8df](https://github.com/thememium/dspy-agent-tools/commit/e3fb8df7c8cfbfc9e0b8b0ee4e38197c7af9efbd))
- **bash.py**: use Plumbum for command execution ([251f66f](https://github.com/thememium/dspy-agent-tools/commit/251f66f9e0a895fc9cef43d1c046b0e68c53c2f9))
- **example.py**: use keyword arguments for edit_file call ([277e660](https://github.com/thememium/dspy-agent-tools/commit/277e660456574ff4234636f86d94d936afa5141f))
- **files.py**: add line numbers to read_file output ([5133a3e](https://github.com/thememium/dspy-agent-tools/commit/5133a3ed7547f6eb95ce37a49218287ee0271fcf))
- **dspy_agent_tools**: expose file utilities and remove unused main ([0aa7b9f](https://github.com/thememium/dspy-agent-tools/commit/0aa7b9f1184df8df1f2d4aba8666bf12ea87d8d8))

### 📖 Documentation

- add comprehensive README with project overview and usage examples ([40a4626](https://github.com/thememium/dspy-agent-tools/commit/40a4626ea5b8fb6a404046523660a3197b376280))
- add example.py demonstrating edit_file and read_file usage ([5e7c5f0](https://github.com/thememium/dspy-agent-tools/commit/5e7c5f008ed7fd0c3c6b0ee70c454032770bdd9b))

### 🏡 Chore

- **deps**: add rgapi dependency ([ec4997f](https://github.com/thememium/dspy-agent-tools/commit/ec4997f6c1f986b9453efa3e29ae812a6697a028))
- **pyproject.toml**: drop test‑e2e task ([ad2e180](https://github.com/thememium/dspy-agent-tools/commit/ad2e1806c4bec873d0db333e81729c34a33ababc))
- **example**: remove example.py example file ([3632479](https://github.com/thememium/dspy-agent-tools/commit/3632479842dc86ed4ed4d8df75d7a0f83ca95c8c))
- **deps**: add bs4, ddgs, markdownify to dependencies ([651bebc](https://github.com/thememium/dspy-agent-tools/commit/651bebcb0e7e8273180200e76b6587a0f0cc391b))
- **pyproject**: add plumbum to dependencies ([57738de](https://github.com/thememium/dspy-agent-tools/commit/57738de5cb1612497269266d5ea8b4a8d67ce6b8))
- **pyproject.toml**: add tree-sitter-language-pack dependency ([d3e220f](https://github.com/thememium/dspy-agent-tools/commit/d3e220f6eef2337b285a40a771d9c8032ac24b1c))
- **pyproject.toml**: reformat authors and dev task for clarity ([51354ad](https://github.com/thememium/dspy-agent-tools/commit/51354adfbd502526a7e73a2c304e223ed504de2a))

### ✅ Tests

- **bash**: add tests for bash_glob and bash_glob_batch ([24f67bc](https://github.com/thememium/dspy-agent-tools/commit/24f67bc0f8299f59b70dc684bef5b54ec5571852))
- **bash**: trim trailing wall‑time line from find output ([228ecfd](https://github.com/thememium/dspy-agent-tools/commit/228ecfd26b4c725cb086766fe83609be7090709d))
- **bash**: extend ripgrep and find option testing and import fixes ([ae3a3a0](https://github.com/thememium/dspy-agent-tools/commit/ae3a3a0dfed3b3f7dfa6ec80001615ad8b331aa5))
- **search**: add unit tests for search utilities ([34f8aae](https://github.com/thememium/dspy-agent-tools/commit/34f8aae51aa0c6e010562b46c224b5b9ad56c1cc))
- **bash**: add comprehensive unit tests for bash tool module ([ad3c984](https://github.com/thememium/dspy-agent-tools/commit/ad3c9842b8adb850e40841b28483d1c926b4eb1c))

### 🎨 Styles

- **pyproject.toml**: set isort to use black profile ([11b22a1](https://github.com/thememium/dspy-agent-tools/commit/11b22a16e93737e6e6f77d299063dcbd9c7cb2a7))

### Other Changes

- Merge pull request #4 from thememium/eboswell/refactor/replace-rg-fd-with-rgapi (#4) ([246341b](https://github.com/thememium/dspy-agent-tools/commit/246341b41b903f51fe8a7e76dfc6f1ebdbc75b18))
- Merge pull request #3 from thememium/eboswell/test/add-test-coverage (#3) ([49e8b9d](https://github.com/thememium/dspy-agent-tools/commit/49e8b9d9fb39757533fca68876f42faf6e1b3cf1))
- Merge pull request #2 from thememium/eboswell/feat/add-bash-tools (#2) ([1cfee3c](https://github.com/thememium/dspy-agent-tools/commit/1cfee3c435235ce48997891f953e8e626680b433))
- Merge pull request #1 from thememium/eboswell/feat/add-file-tools (#1) ([83c120c](https://github.com/thememium/dspy-agent-tools/commit/83c120cad83f796b6ac3bc692d60c7b40f6e4f71))

### Contributors

- Edward Boswell <thememium@gmail.com>

## v0.1.1 (2026-09-15)

### 🚀 Enhancements

- **pyproject.toml, src/dspy_agent_tools**: add package metadata, CLI entry point and tooling config ([767b85e](https://github.com/thememium/dspy-agent-tools/commit/767b85e4db0a7bbc154c1f296929e916ed9f6183))

### Contributors

- Edward Boswell <thememium@gmail.com>
