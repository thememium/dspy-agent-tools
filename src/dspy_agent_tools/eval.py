"""Reproducible discovery and DSPy ReAct trajectory evaluations."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass
from statistics import median
from typing import Any

from jsonschema import Draft202012Validator

from .toolbox import Toolbox


@dataclass(frozen=True)
class Case:
    query: str
    expected: tuple[str, ...]
    check: Callable[[Any], bool] | None = None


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
        if not self.cases or any(not case.expected for case in self.cases):
            raise ValueError("Each evaluation needs prompts and expected tool names")

    def discovery(self) -> dict[str, Any]:
        rows: list[dict[str, Any]] = []
        for case in self.cases:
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
        schemas = {e.name: e.schema for e in self.tools.entries}
        valid, selected, completed, recovered, calls, tokens = [], [], [], [], [], []
        rows: list[dict[str, Any]] = []
        prefix = self.tools.name_prefix
        for case in self.cases:
            prediction = agent(**{input_field: case.query})
            attempted = []
            failed = False
            count = 0
            for raw_name, args, observation, is_error in _calls(prediction):
                count += 1
                failed |= is_error or (
                    isinstance(observation, dict) and bool(observation.get("error"))
                )
                if raw_name in (prefix + "search_tools", prefix + "get_tool_details"):
                    continue
                name = raw_name
                if name == prefix + "call_tool":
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
            calls.append(count)
            selected.append(bool(attempted and attempted[0] in case.expected))
            passed = bool(case.check(prediction)) if case.check else None
            if passed is not None:
                completed.append(passed)
                if failed:
                    recovered.append(passed)
            usage = getattr(prediction, "get_lm_usage", lambda: None)() or {}
            totals = [v["total_tokens"] for v in usage.values() if "total_tokens" in v]
            if totals:
                tokens.append(sum(totals))
            rows.append(
                {
                    "query": case.query,
                    "tools": attempted,
                    "passed": passed,
                    "calls": count,
                }
            )
        return {
            "selection": _ratio(selected),
            "argument_validity": _ratio(valid),
            "completion": _ratio(completed),
            "recovery": _ratio(recovered),
            "median_calls": median(calls),
            "median_tokens": median(tokens) if tokens else None,
            "cases": rows,
        }
