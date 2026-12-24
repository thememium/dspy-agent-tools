"""Reproducible discovery and DSPy ReAct trajectory evaluations."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass
from statistics import mean, median
from typing import Any

from jsonschema import Draft202012Validator

from .benchmark import CODING
from .toolbox import Toolbox


@dataclass(frozen=True)
class Case:
    query: str
    expected: tuple[str, ...]
    check: Callable[[Any], bool] | None = None
    # The coding benchmark uses a synthetic reply, never a real tool call.
    fixture: tuple[str, str] | None = None


CODING_BASICS = (
    Case("search file contents", ("bash_ripgrep",)),
    Case("show git status", ("bash_exec",)),
    Case("list directory", ("bash_ls",)),
    Case("find files by name", ("bash_find",)),
    Case("replace text in a file", ("edit_file",)),
    Case("run tests", ("bash_exec",)),
    Case("look for a string in the codebase", ("bash_ripgrep",)),
    Case("remove a file", ("delete_file",)),
    Case("find all Python files", ("bash_find", "bash_glob")),
    Case("grep", ("bash_ripgrep",)),
)
CORE_CASES = (
    *CODING_BASICS,
    Case("read a webpage", ("bash_fetch",)),
    Case("download a url", ("bash_fetch", "bash_curl")),
    Case("search the web", ("web_search",)),
    Case("latest headlines", ("web_news",)),
    Case("fetch JSON from an API", ("bash_curl",)),
)
PARAPHRASES = (
    Case("Which source files mention parse_config?", ("bash_ripgrep",)),
    Case("Show me today's news on robotics", ("web_news",)),
    Case("What is inside this folder?", ("bash_ls",)),
    Case("Open the changelog on disk", ("read_file",)),
    Case("Update a function implementation", ("edit_file",)),
    Case("Get the raw HTTP response", ("bash_curl",)),
    Case("Run the unit test suite", ("bash_exec",)),
    Case("Save this draft to disk", ("write_file",)),
)
_DATASETS = {
    "coding-basics": CODING_BASICS,
    "core": CORE_CASES,
    "coding": tuple(
        Case(query, (name,) if name else (), fixture=(fragment, answer))
        for name, records in CODING.items()
        for query, fragment, answer in records
    ),
    "paraphrases": PARAPHRASES,
}


def _ratio(values: list[bool]) -> float | None:
    return sum(values) / len(values) if values else None


def _calls(prediction: Any):
    """Yield calls from DSPy 3.4 trajectories or 3.5 multi-call history events."""
    trajectory = getattr(prediction, "trajectory", None)
    if trajectory is not None:
        for key, name in trajectory.items():
            if key.startswith("tool_name_") and name != "finish":
                index = key.removeprefix("tool_name_")
                observation = trajectory.get(f"observation_{index}")
                yield (
                    name,
                    trajectory.get(f"tool_args_{index}", {}),
                    observation,
                    isinstance(observation, str)
                    and observation.startswith("Execution error in "),
                )
        return
    for event in prediction.history.messages:
        group = event.get("tool_calls")
        if not group:
            continue
        results = {
            r.call_id: r
            for r in getattr(group.tool_call_results, "tool_call_results", ())
        }
        for call in group.tool_calls:
            if call.name != "submit":
                outcome = results.get(call.id)
                yield (
                    call.name,
                    call.args,
                    getattr(outcome, "value", None),
                    outcome is None or outcome.is_error,
                )


class ToolEval:
    """Score discovery offline or run an agent against user-supplied cases."""

    def __init__(
        self,
        tools: Toolbox | Iterable[Callable[..., Any]],
        dataset: str | Iterable[Case] = "coding-basics",
    ):
        self.tools = tools if isinstance(tools, Toolbox) else Toolbox(tools)
        self.cases = _DATASETS[dataset] if isinstance(dataset, str) else tuple(dataset)
        if not self.cases:
            raise ValueError("An evaluation needs at least one case")

    def compare(
        self,
        *,
        lm: Any,
        runs: int = 1,
        seed: int = 42,
        max_iters: int = 3,
        limit: int | None = None,
        simulate: Callable[[str, dict[str, Any]], Any] | None = None,
    ) -> dict[str, Any]:
        """Pair raw and rendered direct ReAct descriptions against inert tool doubles."""
        from .comparison import compare

        return compare(
            self,
            lm=lm,
            runs=runs,
            seed=seed,
            max_iters=max_iters,
            limit=limit,
            simulate=simulate,
        )

    def discovery(self) -> dict[str, Any]:
        rows: list[dict[str, Any]] = []
        for case in self.cases:
            if not case.expected:
                continue
            names = [e.name for e in self.tools.search(case.query)]
            rank = next((i for i, n in enumerate(names, 1) if n in case.expected), None)
            rows.append(
                {
                    "query": case.query,
                    "expected": case.expected,
                    "results": names,
                    "rank": rank,
                }
            )
        return {
            **{
                f"hit@{k}": _ratio(
                    [r["rank"] is not None and r["rank"] <= k for r in rows]
                )
                for k in (1, 3, 5)
            },
            "cases": rows,
        }

    def run(
        self, agent: Callable[..., Any], *, input_field: str = "task"
    ) -> dict[str, Any]:
        """Run real calls. Only graded cases contribute to task completion."""
        if any(case.fixture for case in self.cases):
            raise ValueError(
                "Synthetic fixtures require compare() to avoid live tool execution"
            )
        rows = [
            _score(self.tools, case, agent(**{input_field: case.query}))
            for case in self.cases
        ]
        return {**_summary(rows), "cases": rows}


def _score(tools: Toolbox, case: Case, prediction: Any) -> dict[str, Any]:
    schemas = {e.name: e.schema for e in tools.entries}
    prefix = tools.name_prefix
    attempted = []
    valid = []
    failed = False
    count = 0
    observed = False
    for raw_name, args, observation, is_error in _calls(prediction):
        count += 1
        failed |= is_error or (
            isinstance(observation, dict) and bool(observation.get("error"))
        )
        if tools.mode and raw_name in (
            prefix + "search_tools",
            prefix + "get_tool_details",
        ):
            continue
        name = raw_name
        if raw_name == prefix + "call_tool" and raw_name not in schemas:
            name = args.get("name")
            args = args.get("arguments") or {}
        attempted.append(name)
        schema = schemas.get(name)
        valid.append(
            schema is not None
            and isinstance(args, dict)
            and Draft202012Validator(schema).is_valid(args)
            and (
                schema.get("additionalProperties") is True
                or args.keys() <= schema.get("properties", {}).keys()
            )
        )
        if (
            case.fixture
            and valid[-1]
            and name in case.expected
            and observation == case.fixture[1]
        ):
            observed = True
    passed = bool(case.check(prediction)) if case.check else None
    if case.fixture:
        answer = str(prediction.answer).strip().casefold()
        expected = case.fixture[1].casefold()
        passed = (
            (observed and expected in answer)
            if case.expected
            else (not count and answer.rstrip(".") == expected)
        )
    selected = (
        bool(attempted and attempted[0] in case.expected)
        if case.expected
        else not count
    )
    usage = getattr(prediction, "get_lm_usage", lambda: None)() or {}
    totals = [v["total_tokens"] for v in usage.values() if "total_tokens" in v]
    return {
        "query": case.query,
        "expected": case.expected,
        "tools": attempted,
        "selected": selected,
        "passed": passed,
        "calls": count,
        "failed": failed,
        "valid": valid,
        "tokens": sum(totals) if totals else None,
    }


def _summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    calls = [r["calls"] for r in rows]
    tokens = [r["tokens"] for r in rows if r["tokens"] is not None]
    return {
        "selection": _ratio([r["selected"] for r in rows if r["expected"]]),
        "unnecessary_call_rate": _ratio(
            [bool(r["calls"]) for r in rows if not r["expected"]]
        ),
        "argument_validity": _ratio([v for r in rows for v in r["valid"]]),
        "completion": _ratio([r["passed"] for r in rows if r["passed"] is not None]),
        "recovery": _ratio(
            [r["passed"] for r in rows if r["passed"] is not None and r["failed"]]
        ),
        "median_calls": median(calls),
        "mean_calls": mean(calls),
        "median_tokens": median(tokens) if tokens else None,
        "mean_tokens": mean(tokens) if tokens else None,
    }
