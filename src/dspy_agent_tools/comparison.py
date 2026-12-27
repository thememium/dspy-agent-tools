"""Paired direct ReAct evaluations with simulated tools and prompt-level uncertainty."""

from __future__ import annotations

import copy
import json
from collections import defaultdict
from collections.abc import Callable
from random import Random
from statistics import fmean
from typing import Any

from .eval import Case, ToolEval, _score, _summary
from .spec import original_doc
from .toolbox.catalog import CatalogEntry

type Simulator = Callable[[str, dict[str, Any]], Any]


def _stand_in(
    entry: CatalogEntry, case: Case, variant: str, simulate: Simulator | None
):
    """Keep DSPy's schema and replace the callable. Never dispatch to a live tool."""
    import dspy

    def stub(**arguments: Any):
        if simulate:
            return simulate(entry.name, arguments)
        if case.fixture:
            fragment, response = case.fixture
            if (
                entry.name in case.expected
                and fragment.casefold()
                in json.dumps(arguments, ensure_ascii=False).casefold()
            ):
                return response
            return {"error": "No matching fixture."}
        return "Simulated call complete."

    desc = (
        entry.description
        if variant == "spec"
        else original_doc(entry.tool, entry.description)
    )
    # A fresh DSPy Tool avoids inheriting custom invocation methods or callbacks.
    result = dspy.Tool(
        stub,
        name=entry.name,
        desc=desc,
        args=copy.deepcopy(entry.tool.args),
        arg_types=entry.tool.arg_types,
        arg_desc=entry.tool.arg_desc,
    )
    result.has_kwargs = entry.tool.has_kwargs
    return result


def _paired(
    pairs: list[dict[str, Any]], metric: str, seed: int
) -> dict[str, Any] | None:
    """Resample prompts, retaining all repetitions of each paired observation."""
    differences = defaultdict(list)
    for pair in pairs:
        raw, spec = pair["raw"], pair["spec"]
        if metric == "selected" and not raw["expected"]:
            continue
        if raw[metric] is not None and spec[metric] is not None:
            differences[raw["query"]].append(int(spec[metric]) - int(raw[metric]))
    if not differences:
        return None
    values = [fmean(group) for group in differences.values()]
    rng = Random(seed)
    interval = None
    if len(values) > 1:
        samples = sorted(fmean(rng.choices(values, k=len(values))) for _ in range(2000))
        interval = [samples[49], samples[1949]]
    return {
        "delta": fmean(values),
        "ci95": interval,
        "prompts": len(values),
        "wins": sum(d > 0 for group in differences.values() for d in group),
        "losses": sum(d < 0 for group in differences.values() for d in group),
    }


def compare(
    evaluation: ToolEval,
    *,
    lm: Any,
    runs: int,
    seed: int,
    max_iters: int,
    limit: int | None,
    simulate: Simulator | None,
) -> dict[str, Any]:
    import dspy

    if runs < 1 or max_iters < 1 or (limit is not None and limit < 1):
        raise ValueError("runs, max_iters and limit must be positive")
    entries = list(evaluation.tools.entries)
    cases = list(evaluation.cases)
    rng = Random(seed)
    rng.shuffle(cases)
    cases = cases[:limit]
    names = {e.name for e in entries}
    if any(case.expected and not names.intersection(case.expected) for case in cases):
        raise ValueError("A case expects a tool outside this catalog")

    class Task(dspy.Signature):
        """Answer the task concisely. Use tools only if needed and return the requested value."""

        task: str = dspy.InputField()
        answer: str = dspy.OutputField()

    pairs = []
    with dspy.context(lm=lm, track_usage=True):
        for trial in range(runs):
            rng.shuffle(cases)
            for case in cases:
                rng.shuffle(entries)
                order = ["raw", "spec"]
                rng.shuffle(order)
                pair: dict[str, Any] = {
                    "run": trial + 1,
                    "order": order,
                    "tools": [e.name for e in entries],
                }
                for variant in order:
                    tools = [_stand_in(e, case, variant, simulate) for e in entries]
                    agent = dspy.ReAct(Task, tools=tools, max_iters=max_iters)
                    prediction = agent(task=case.query)
                    pair[variant] = _score(evaluation.tools, case, prediction)
                pairs.append(pair)
    return {
        "model": getattr(lm, "model", None),
        "runs": runs,
        "seed": seed,
        "max_iters": max_iters,
        "simulated": True,
        "prompts": len(cases),
        "raw": _summary([p["raw"] for p in pairs]),
        "spec": _summary([p["spec"] for p in pairs]),
        "paired": {
            "selection": _paired(pairs, "selected", seed),
            "completion": _paired(pairs, "passed", seed),
        },
        "pairs": pairs,
    }
