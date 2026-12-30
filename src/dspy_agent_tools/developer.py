"""Local developer commands. Plugin imports and tool execution are explicit."""

from __future__ import annotations

import argparse
import json
import os
import platform
import shutil
from dataclasses import asdict
from importlib import metadata
from pathlib import Path
from typing import Any

from jsonschema import Draft202012Validator

from . import bash, files, search
from .eval import _DATASETS, ToolEval
from .spec import original_doc
from .toolbox import Toolbox
from .toolbox.catalog import _details_record, _search_text

CORE = tuple(
    getattr(module, n) for module in (bash, files, search) for n in module.__all__
)

_AGENT = """import os

import dspy
from dspy_agent_tools import bash_find, bash_ripgrep, read_file

dspy.configure(lm=dspy.LM(os.environ["DSPY_MODEL"]))
agent = dspy.ReAct("task -> result", tools=[bash_find, bash_ripgrep, read_file])
print(agent(task=input("Task? ")).result)
"""
_PLUGIN = '''from dspy_agent_tools import tool


@tool(family="example", aliases=["say hello"], read_only=True, speculative=True)
def greet(name: str) -> str:
    """Greet one person by name."""
    return f"Hello, {name}!"


def tools():
    return [greet]
'''
_PROJECT = """[project]
name = "dspy-tools-example"
version = "0.1.0"
requires-python = ">=3.13"
dependencies = ["dspy-agent-tools"]

[project.entry-points.dspy_agent_tools]
example = "example_tools:tools"

[build-system]
requires = ["setuptools>=68"]
build-backend = "setuptools.build_meta"

[tool.setuptools]
py-modules = ["example_tools"]
"""
_TEST = """from dspy_agent_tools import Toolbox


def test_plugin():
    with Toolbox.from_plugins("example") as tools:
        assert tools.call("greet", name="Ada").data == "Hello, Ada!"
"""


def _init(kind: str, path: Path):
    path.mkdir(parents=True, exist_ok=True)
    files = (
        {"agent.py": _AGENT}
        if kind == "coding-agent"
        else {
            "pyproject.toml": _PROJECT,
            "example_tools.py": _PLUGIN,
            "test_plugin.py": _TEST,
        }
    )
    for name in files:
        if (path / name).exists():
            raise FileExistsError(path / name)
    for name, text in files.items():
        with (path / name).open("x") as stream:
            stream.write(text)
        print(path / name)


def _doctor() -> int:
    print("Python", platform.python_version())
    missing = False
    for dist in (
        "dspy-agent-tools",
        "dspy",
        "mcp",
        "pydoll-python",
        "dbos",
        "microsandbox",
        "dspy-lancedb-memory",
    ):
        try:
            print(dist, metadata.version(dist))
        except metadata.PackageNotFoundError:
            print(dist, "not installed")
            if dist == "dspy":
                print("Run dat in your DSPy environment.")
                missing = True
    for binary in ("bash", "curl", "ffmpeg"):
        print(binary, shutil.which(binary) or "not on PATH")
    print(
        "Plugins",
        sorted(ep.name for ep in metadata.entry_points(group="dspy_agent_tools")),
    )
    return int(missing)


def _json(value: Any):
    print(json.dumps(value, indent=2, default=str, ensure_ascii=False))


def _arguments(parser, entry, rest):
    flags = argparse.ArgumentParser(prog=f"dat run {entry.name}", allow_abbrev=False)
    flags.add_argument("--json", default="{}")
    for key, spec in entry.schema.get("properties", {}).items():
        if key in ("json", "help"):
            continue
        kind = spec.get("type")
        convert = {
            "integer": int,
            "number": float,
            "array": json.loads,
            "object": json.loads,
            "boolean": json.loads,
        }.get(kind, str)
        flags.add_argument(
            "--" + key.replace("_", "-"),
            dest=key,
            type=convert,
            default=argparse.SUPPRESS,
        )
    parsed = vars(flags.parse_args(rest))
    args = json.loads(parsed.pop("json"))
    if not isinstance(args, dict):
        parser.error("--json requires an object")
    return {**args, **parsed}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="dat", allow_abbrev=False)
    parser.add_argument(
        "--plugin",
        action="append",
        default=[],
        help="Load a trusted installed plugin instead of the core catalog. Repeat to combine.",
    )
    subs = parser.add_subparsers(dest="cmd", required=True)
    for name in ("doctor", "list", "check", "docs"):
        subs.add_parser(name)
    subs.add_parser("search").add_argument("query")
    for name in ("inspect", "run"):
        sub = subs.add_parser(name)
        sub.add_argument("name")
        if name == "run":
            sub.add_argument("args", nargs=argparse.REMAINDER)
    init = subs.add_parser("init")
    init.add_argument("kind", choices=["coding-agent", "plugin"])
    init.add_argument("path", type=Path, nargs="?", default=Path("."))
    evaluation = subs.add_parser(
        "eval",
        help="Score discovery offline or compare direct tool descriptions with an LM",
    )
    evaluation.set_defaults(dataset="core")
    actions = evaluation.add_subparsers(dest="action")
    for dataset in _DATASETS:
        actions.add_parser(
            dataset, help=f"Offline retrieval on {dataset}"
        ).set_defaults(dataset=dataset)
    compare = actions.add_parser(
        "compare", help="Run paired ReAct trials with simulated tools"
    )
    compare.add_argument("--dataset", choices=list(_DATASETS), default="coding")
    compare.add_argument(
        "--model", required=True, help="DSPy provider/model. Makes real LM requests."
    )
    compare.add_argument(
        "--variants",
        choices=["raw,spec"],
        default="raw,spec",
        help="Compare original and enriched descriptions in randomized order",
    )
    compare.add_argument(
        "--api-base", help="Custom endpoint. Uses DAT_API_KEY or a local placeholder."
    )
    compare.add_argument(
        "--runs", type=int, default=1, help="Paired repetitions per prompt"
    )
    compare.add_argument(
        "--limit", type=int, help="Number of prompts to sample without replacement"
    )
    compare.add_argument("--seed", type=int, default=42)
    compare.add_argument("--max-iters", type=int, default=3)
    compare.add_argument(
        "--details",
        action="store_true",
        help="Include per-prompt results and tool order",
    )
    opts = parser.parse_args(argv)
    try:
        if opts.cmd == "doctor":
            return _doctor()
        if opts.cmd == "init":
            _init(opts.kind, opts.path)
            return 0
        with (
            Toolbox.from_plugins(*opts.plugin) if opts.plugin else Toolbox(CORE)
        ) as box:
            if opts.cmd == "eval":
                evaluation = ToolEval(box, opts.dataset)
                if opts.action == "compare":
                    import dspy

                    config: dict[str, Any] = {}
                    if opts.api_base:
                        config.update(
                            api_base=opts.api_base,
                            api_key=os.environ.get("DAT_API_KEY", "local"),
                        )
                    lm = dspy.LM(opts.model, temperature=0, cache=False, **config)
                    report = evaluation.compare(
                        lm=lm,
                        runs=opts.runs,
                        seed=opts.seed,
                        max_iters=opts.max_iters,
                        limit=opts.limit,
                    )
                    if not opts.details:
                        report.pop("pairs")
                    _json({"dataset": opts.dataset, **report})
                else:
                    _json(evaluation.discovery())
            elif opts.cmd == "search":
                print(_search_text(box.search(opts.query)))
            elif opts.cmd in ("run", "inspect"):
                entry = next((e for e in box.entries if e.name == opts.name), None)
                if entry is None:
                    parser.error(f"Unknown tool {opts.name!r}")
                if opts.cmd == "inspect":
                    _json(
                        {
                            **_details_record(entry),
                            "original_description": original_doc(
                                entry.tool, entry.description
                            ),
                            "spec": asdict(entry.spec),
                        }
                    )
                else:
                    result = box.call(
                        entry.name, **_arguments(parser, entry, opts.args)
                    )
                    _json({"ok": result.ok, **asdict(result)})
                    return int(not result.ok)
            else:
                for e in box.entries:
                    if opts.cmd == "list":
                        print(e.name)
                    elif opts.cmd == "docs":
                        print(f"## `{e.name}`\n\n{e.description.strip()}\n\n```json")
                        _json({"schema": e.schema, "spec": asdict(e.spec)})
                        print("```\n")
                    else:
                        Draft202012Validator.check_schema(e.schema)
                        if not e.description.strip():
                            raise ValueError(f"Missing description for {e.name}")
                        print(e.name, "OK")
                if opts.cmd == "check" and not box.entries:
                    raise ValueError("Empty catalog")
    except (ValueError, TypeError, ImportError, OSError) as exc:
        parser.error(str(exc))
    return 0
