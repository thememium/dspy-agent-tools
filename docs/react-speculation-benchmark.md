# ReAct speculative tool calling: speed comparison

This document records the measured speed impact of `dspy_agent_tools`' ReAct
speculative tool calling on `dspy.ReAct` and `dspy.ReActV2`.

## Bottom line

Speculation is a clear win for **`dspy.ReActV2` when one turn contains multiple
tool calls**. Normal ReActV2 execution runs those calls sequentially; speculation
starts each completed call while the model is still streaming and runs the calls
concurrently. End-to-end live speedups with `gpt-4o-mini` were **~1.15–1.35x**
at 300–600 ms tool latency, with the isolated tool phase dropping from
`N * latency` to roughly one tool latency.

Legacy **`dspy.ReAct`** emits one tool call per turn, so there is no
parallelization win. Speculation only overlaps the tail of generation and saves
about **50 ms** per turn (**3–5%** in the controlled run).

## What was measured

### Controlled benchmark

- Real `dspy.ReActV2` / `dspy.ReAct` execution, real `ReactSpeculation`
  streaming listeners, real claim hooks, and real tools that sleep for the
  configured latency.
- Scripted streaming predictor: `0.50 s` tool turn, `0.20 s` submit turn; tool
  call completions occur at evenly spaced offsets through the stream.
- `SpeculationConfig(streaming=True)` or `(streaming=False)` with
  `latency_aware=True`; default `max_inflight=8`.
- Medians of 3 runs. Network jitter, HTTP streaming, and DSPy `streamify`
  scaffolding are excluded, isolating the speculation mechanics.

### Live benchmark

- Model: `openrouter/openai/gpt-4o-mini`, `temperature=0`, `cache=False`,
  `max_tokens=800`.
- Three `lookup_ticket` calls in one turn, followed by `submit`, using a prompt
  that explicitly asks for three calls in the same response.
- Native path: `dspy.ChatAdapter(use_native_function_calling=True,
  parallel_tool_calls=True)`.
- Text/JSON path: default `dspy.ChatAdapter` (text `[[ ## tool_calls ## ]]`).
- Paired trials with mode order rotated and one discarded warmup run per mode;
  3–5 measured trials per configuration. Medians are reported. End-to-end times
  include provider latency variation.
- "Tool phase" is wall time not spent inside LM calls, which captures tool
  execution plus claim/submit overhead.

## Controlled benchmark: `dspy.ReActV2`

### Speedup vs tool latency

Three tools per turn, model tool turn 0.50 s, submit turn 0.20 s; medians of 3
runs.

| Tool latency | Off | Spec, streaming | Spec, no streaming | Stream speedup | No-stream speedup |
|---:|---:|---:|---:|---:|---:|
| 0 ms | 0.713 s | 0.707 s | 0.709 s | 1.01x | 1.00x |
| 50 ms | 0.870 s | 0.709 s | 0.765 s | 1.23x | 1.14x |
| 100 ms | 1.024 s | 0.708 s | 0.818 s | 1.45x | 1.25x |
| 200 ms | 1.322 s | 0.785 s | 0.916 s | 1.68x | 1.44x |
| 300 ms | 1.625 s | 0.886 s | 1.017 s | **1.83x** | 1.60x |
| 500 ms | 2.223 s | 1.084 s | 1.215 s | 2.05x | 1.83x |
| 800 ms | 3.125 s | 1.383 s | 1.516 s | **2.26x** | 2.06x |

```mermaid
xychart-beta
    title "ReActV2 speedup vs tool latency (3 tools)"
    x-axis ["0 ms", "50 ms", "100 ms", "200 ms", "300 ms", "500 ms", "800 ms"]
    y-axis "Speedup (x)" 0.9 --> 2.4
    bar [1.01, 1.23, 1.45, 1.68, 1.83, 2.05, 2.26]
    line [1.00, 1.14, 1.25, 1.44, 1.60, 1.83, 2.06]
```

Bars: streaming speculation. Line: non-streaming speculation. Exact values are
in the table above.

### Speedup vs number of parallel tool calls

Tool latency 300 ms, model tool turn 0.50 s, submit turn 0.20 s; medians of 3
runs. Max concurrency is the largest number of tools observed running at the
same time in the streaming run.

| Tools per turn | Off | Spec, streaming | Spec, no streaming | Stream speedup | No-stream speedup | Max concurrency |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1.014 s | 0.761 s | 1.012 s | 1.33x | 1.00x | 1 |
| 2 | 1.322 s | 0.844 s | 1.016 s | 1.57x | 1.30x | 2 |
| 3 | 1.624 s | 0.887 s | 1.017 s | 1.83x | 1.60x | 3 |
| 4 | 1.927 s | 0.907 s | 1.015 s | 2.13x | 1.90x | 4 |
| 6 | 2.541 s | 0.939 s | 1.021 s | 2.70x | 2.49x | 5 |
| 8 | 3.152 s | 0.954 s | 1.017 s | **3.30x** | 3.10x | 6 |

```mermaid
xychart-beta
    title "ReActV2 speedup vs parallel tool count (300 ms tools)"
    x-axis ["1", "2", "3", "4", "6", "8"]
    y-axis "Speedup (x)" 0.9 --> 3.5
    bar [1.33, 1.57, 1.83, 2.13, 2.70, 3.30]
    line [1.00, 1.30, 1.60, 1.90, 2.49, 3.10]
```

Bars: streaming speculation. Line: non-streaming speculation. Max concurrency
is below the tool count at 6 and 8 tools because call arguments finish
staggered through the stream, so earlier tools finish before later ones start;
the `max_inflight=8` cap is not reached.

### Execution timeline: 3 tools x 300 ms

Controlled run, measured tool start/end times:

| Event | Off | Spec, streaming |
|---|---:|---:|
| Tool 1 start / end | 0.506 s / 0.807 s | 0.127 s / 0.430 s |
| Tool 2 start / end | 0.809 s / 1.114 s | 0.252 s / 0.555 s |
| Tool 3 start / end | 1.116 s / 1.421 s | 0.377 s / 0.681 s |
| Total including 0.20 s submit | 1.628 s | 0.885 s |

Off runs the tools strictly one after another. With speculation, each call is
launched during streaming, all three overlap, and the first two have already
finished when ReAct execution reaches them.

## Legacy `dspy.ReAct`

Legacy ReAct emits one `next_tool_name` / `next_tool_args` pair per turn. Model
thought turn is 0.50 s, tool arguments complete at 0.45 s, finish turn 0.20 s,
extract turn 0.20 s; medians of 3 runs.

| Tool latency | Off | Spec, streaming | Speedup | Saved |
|---:|---:|---:|---:|---:|
| 100 ms | 1.021 s | 0.970 s | 1.05x | 51 ms |
| 300 ms | 1.223 s | 1.169 s | 1.05x | 54 ms |
| 500 ms | 1.423 s | 1.371 s | 1.04x | 52 ms |
| 800 ms | 1.720 s | 1.668 s | 1.03x | 52 ms |

At 300 ms the tool was dispatched at `0.453 s` during a `0.50 s` model turn,
only ~50 ms before normal execution would have started it. The saved time is a
constant tail-overlap, so relative speedup shrinks as tools get slower.

## Live benchmark: OpenRouter `gpt-4o-mini`

Medians of paired end-to-end trials after warmup. Native tool latency was
300 ms and 600 ms (3 trials each); text/JSON was 300 ms (5 trials), 600 ms
(3 trials), and 0 ms control (3 trials). "Off" has speculation disabled;
"Stream" uses `SpeculationConfig(streaming=True)`; "No-stream" uses
`SpeculationConfig(streaming=False)`.

| Tool path | Tool latency | Off | Spec stream | Spec no-stream | Speedup stream / no-stream | Tool phase off -> stream / no-stream |
|---|---:|---:|---:|---:|---:|---:|
| Native function calling | 300 ms | 5.56 s | 4.80 s | 4.81 s | 1.16x / 1.16x | 0.92 s -> 0.01 s / 0.31 s |
| Native function calling | 600 ms | 5.84 s | 4.66 s | 5.02 s | 1.25x / 1.16x | 1.82 s -> 0.27 s / 0.62 s |
| Text/JSON tool calls | 300 ms | 4.76 s | 4.37 s | 4.08 s | 1.09x / 1.17x | 0.92 s -> 0.11 s / 0.32 s |
| Text/JSON tool calls | 600 ms | 5.94 s | 4.72 s | 4.44 s | 1.26x / 1.34x | 1.82 s -> 0.36 s / 0.61 s |
| Text/JSON control | 0 ms | 3.86 s | 3.67 s | 3.60 s | within noise | 0.009 s -> 0.017 s / 0.012 s |

Live LM calls took roughly 3.5–4.8 s, which is why end-to-end ratios are
smaller than the controlled tool-phase collapse. The zero-latency control shows
only milliseconds of non-LM overhead from speculation/streaming; differences
there are provider noise.

## Takeaways

- **`dspy.ReActV2` with multiple calls per turn** is the case with real speed
  gains: the tool phase collapses from `N * latency` to approximately one tool
  latency, and often most of that is hidden under streaming.
- **`dspy.ReActV2` with one call per turn** gains only when the tool call
  completes early enough in the stream. In the controlled 1-tool, 300 ms case,
  streaming speculation was 1.33x, while non-streaming speculation was 1.00x.
- **Legacy `dspy.ReAct`** has no parallel tool calls, so savings are limited to
  the model's post-argument streaming tail (~50 ms in the controlled setup).
- **`streaming=False`** still parallelizes calls after the prediction and was
  competitive in live runs; it gives up overlap with generation but avoids
  relying on provider streaming timing.
- **Concurrency** is bounded by `max_inflight=8` and by when each call's
  arguments complete in the stream. Observed concurrency reached 6 with 8 tools
  in one turn without hitting the cap.
- Every speculative run reported its expected calls as claimed with no
  evictions: `3 speculated / 3 claimed / 0 evicted` for 3-tool runs and
  `8 speculated / 8 claimed / 0 evicted` for the 8-tool controlled run. No
  duplicate or hedged executions were observed.
- In live runs, two runs failed the exact-answer assertion due to model output
  (one baseline and one speculative run). Their timings remain included in the
  medians; speculation still reported all expected calls as claimed.

## Caveats

- Controlled timings simulate streaming and omit actual provider/HTTP latency
  and DSPy `streamify` overhead; they isolate speculation behavior. Live
  timings include everything but have provider noise and small sample sizes
  (3–5 paired trials).
- Live model calls dominate end-to-end time. A 1.2–1.8 s tool phase becomes a
  much smaller fraction of a 4–6 s run.
- The live benchmark uses an in-process tool that sleeps for the configured
  latency. Tools with different latency distributions, failed calls, or
  non-deterministic behavior can shift claim/wait behavior.
- Only explicitly marked `@tool(speculative=True)` tools were used; internal
  `submit` / `finish` calls were not speculated.
