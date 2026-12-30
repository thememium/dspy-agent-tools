"""Public contracts across plain, managed and discovery invocation."""

import asyncio
import importlib.metadata
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import dspy
import pytest
from dspy.utils.dummies import DummyLM

from dspy_agent_tools import (
    MCP,
    Browser,
    Toolbox,
    ToolSpec,
    aio,
    bash_exec,
    read_file,
    tool,
    write_file,
)
from dspy_agent_tools.developer import CORE, main
from dspy_agent_tools.eval import Case, ToolEval


@tool(
    name="greet",
    aliases=["salute"],
    summary="Say hi",
    examples=["welcome guests"],
    read_only=True,
)
def hello(name: str) -> str:
    """Greet a person by name."""
    return f"Hello {name}"


def test_metadata_and_discovery():
    assert hello("Ada") == "Hello Ada"
    with Toolbox([hello], mode="code", name_prefix="test_") as box:
        assert box[0](query="salute")[0]["description"] == "Say hi"
        assert box[0](query="welcome")[0]["name"] == "test_greet"
        assert box[1](name="test_greet")["description"] == hello.__doc__
        assert box[2](name="test_greet", arguments={"name": "Ada"}) == "Hello Ada"
    with Toolbox(CORE) as box:
        assert ToolEval(box, "core").discovery()["hit@1"] == 1
        assert len(ToolEval(box, "paraphrases").discovery()["cases"]) == 8
        with pytest.raises(ValueError):
            ToolEval(box, [])


@pytest.mark.parametrize(
    "kwargs",
    [
        {"name": " "},
        {"aliases": [""]},
        {"timeout": 0},
        {"cache_ttl": 1},
        {"timeout": float("nan")},
        {"read_only": True, "latency_hint_ms": 0},
        {"read_only": True, "latency_hint_ms": float("inf")},
    ],
)
def test_invalid_spec(kwargs):
    with pytest.raises(ValueError):
        ToolSpec(**kwargs)


@pytest.mark.parametrize("hint", [True, "fast"])
def test_latency_hint_must_be_number(hint):
    with pytest.raises(TypeError, match="latency_hint_ms must be a number"):
        ToolSpec(read_only=True, latency_hint_ms=hint)


def test_tool_annotation_records_speculation_metadata():
    @tool(
        speculative=True,
        deterministic=True,
        latency_hint_ms=200,
    )
    def lookup(query: str) -> str:
        return query

    from dspy_agent_tools.spec import spec_of

    spec = spec_of(lookup)
    assert spec.speculative is True
    assert spec.read_only is True
    assert spec.deterministic is True
    assert spec.latency_hint_ms == 200


def test_tools_need_explicit_speculative_opt_in():
    assert ToolSpec().speculative is False
    assert ToolSpec(read_only=True).speculative is False
    opted_in = ToolSpec(speculative=True)
    assert opted_in.speculative is True
    assert opted_in.read_only is True


def test_builtin_local_read_only_tools_are_marked_speculative():
    from dspy_agent_tools import (
        bash_exec,
        bash_find,
        bash_find_batch,
        bash_glob,
        bash_glob_batch,
        bash_ls,
        bash_ripgrep,
        bash_ripgrep_batch,
        read_file,
        web_news,
        web_search,
        write_file,
    )
    from dspy_agent_tools.spec import spec_of

    for fn in (
        read_file,
        bash_ls,
        bash_ripgrep,
        bash_ripgrep_batch,
        bash_find,
        bash_find_batch,
        bash_glob,
        bash_glob_batch,
    ):
        spec = spec_of(fn)
        assert spec.read_only is True
        assert spec.speculative is True
    for fn in (web_search, web_news, bash_exec, write_file):
        assert spec_of(fn).speculative is False


@pytest.mark.parametrize("mode", [None, "code", "search"])
def test_policy_paths(mode):
    seen = []

    def update(x: int) -> int:
        seen.append(x)
        return x

    with Toolbox([update], mode=mode).with_tracing().with_approval(["update"]) as box:

        def invoke():
            return (
                box[0](x=4)
                if mode is None
                else box[2](name="update", arguments={"x": 4})
            )

        assert invoke()["error"]["code"] == "APPROVAL_REQUIRED"
        assert not box.call("UPDATE", x=3).ok
        assert seen == []
        assert box.traces[0].attempts == 0
        box.with_approval("update", lambda name, args: args["x"] == 4)
        assert invoke() == 4
        assert not box.call("update", x=3).ok
        assert seen == [4]
        with pytest.raises(ValueError):
            box.with_approval(["unknown"])


async def test_async_and_artifacts(tmp_path):
    path = str(tmp_path / "test")
    await aio.write_file(path, "abc")
    assert (await aio.read_file(path))[0].endswith("abc")

    async def allow(name, args):
        return True

    async with (
        Toolbox([hello], mode="code")
        .with_approval("greet", allow)
        .with_output_limit(tokens=1) as box
    ):
        result = await box.acall("greet", name="Ada")
        assert result.truncated and result.data == "Hell"
        args = {"handle": result.metadata["handle"], "offset": 4}
        page = await box[2].acall(name="read_artifact", arguments=args)
        assert page == {"text": "o Ad", "next_offset": 8}
        args["offset"] = 8
        assert (await box.acall("read_artifact", **args)).data == {
            "text": "a",
            "next_offset": None,
        }
        assert (await box[2].acall(name="greet", arguments={"name": "Ada"}))[
            "truncated"
        ]
        with pytest.raises(RuntimeError):
            box.call("greet", name="Ada")
    with pytest.raises(KeyError):
        box.read_artifact(result.metadata["handle"])


def test_result_errors(tmp_path):
    path = str(tmp_path / "f")
    with Toolbox([bash_exec, read_file, write_file]) as box:
        for name, args, code in [
            ("zzz", {}, "UNKNOWN_TOOL"),
            ("read_file", {}, "INVALID_ARGUMENT"),
            ("read_file", {"path": path}, "NOT_FOUND"),
            (
                "write_file",
                {"path": path, "content": "x", "snapshot": "bad"},
                "STALE_SNAPSHOT",
            ),
            ("bash_exec", {"command": "exit 7"}, "NONZERO_EXIT"),
        ]:
            result = box.call(name, **args)
            assert not result.ok and result.error and result.error.code == code
        assert result.metadata["exit_code"] == 7
        assert box.call("bash_exec", command="echo hello").ok


def test_cache_and_retries():
    calls = []

    @tool(read_only=True, cache_ttl=30)
    def lookup(x: int) -> list[int]:
        calls.append(x)
        if len(calls) == 1:
            raise ConnectionError("transient")
        return [x]

    def change(x: int):
        calls.append(x)
        raise ConnectionError("no retry")

    with Toolbox([lookup, change]).with_retries(1).with_cache(2).with_tracing() as box:
        result = box.call("lookup", x=1)
        assert result.metadata["attempts"] == 2
        result.data.clear()
        assert box[0](x=1) == [1]
        assert box.traces[-1].cached
        assert not box.call("change", x=2).ok
        assert calls == [1, 1, 2]
        box.with_approval("lookup")
        assert box[0](x=1)["error"]["code"] == "APPROVAL_REQUIRED"


async def test_deadline():
    @tool(timeout=0.005)
    async def delay():
        await asyncio.sleep(1)

    def blocking():
        time.sleep(0.1)

    with Toolbox([delay, blocking]).with_timeout(0.01) as box:
        for name in ("delay", "blocking"):
            result = await box.acall(name)
            assert result.error and result.error.code == "TIMEOUT"


def test_browser_metadata():
    with Browser() as tools:
        catalog = Toolbox(tools)
        assert all(entry.spec.family == "browser" for entry in catalog.entries)


def test_plugins(monkeypatch):
    loads = []
    point = SimpleNamespace(
        name="test", load=lambda: loads.append(1) or (lambda: [hello])
    )
    monkeypatch.setattr(importlib.metadata, "entry_points", lambda **kwargs: [point])
    with pytest.raises(ValueError):
        Toolbox.from_plugins("test", "unknown")
    assert not loads
    with Toolbox.from_plugins("test") as box:
        assert box.call("greet", name="Ada").data == "Hello Ada"


def test_mcp_round_trip():
    server = Path(__file__).parents[1] / "fixtures" / "export_server.py"
    with MCP(
        command=sys.executable, args=[str(server)], result_mode="structured"
    ) as client:
        assert client[0](a=3, b=4)["data"] == 7


def test_eval_react():
    box = Toolbox([hello])
    lm = DummyLM(
        [
            {
                "next_thought": "greet",
                "next_tool_name": "greet",
                "next_tool_args": {"name": "Ada"},
            },
            {"next_thought": "done", "next_tool_name": "finish", "next_tool_args": {}},
            {"reasoning": "greeted", "answer": "Hello Ada"},
        ]
    )
    with dspy.context(lm=lm):

        class Greeting(dspy.Signature):
            task: str = dspy.InputField()
            answer: str = dspy.OutputField()

        agent = dspy.ReAct(Greeting, tools=box, max_iters=2)
        report = ToolEval(
            box, [Case("welcome", ("greet",), lambda p: p.answer == "Hello Ada")]
        ).run(agent)
    assert (
        report["completion"] == report["selection"] == report["argument_validity"] == 1
    )
    assert report["median_calls"] == 1


def test_eval_recovery():
    prediction = SimpleNamespace(
        trajectory={
            "tool_name_0": "call_tool",
            "tool_args_0": {"name": "greet", "arguments": {}},
            "observation_0": "Execution error in greet: missing",
            "tool_name_1": "greet",
            "tool_args_1": {"name": "Ada"},
        },
        get_lm_usage=lambda: {"model": {"total_tokens": 200}},
    )
    report = ToolEval(
        Toolbox([hello]), [Case("welcome", ("greet",), lambda p: True)]
    ).run(lambda task: prediction)
    assert report["recovery"] == 1 and report["argument_validity"] == 0.5
    assert report["median_tokens"] == 200


def test_cli(capsys, tmp_path):
    for args in [
        ["doctor"],
        ["list"],
        ["check"],
        ["docs"],
        ["search", "grep"],
        ["eval"],
        ["inspect", "read_file"],
    ]:
        assert main(args) == 0
        assert capsys.readouterr().out
    assert main(["run", "read_file", "--path", __file__]) == 0
    assert json.loads(capsys.readouterr().out)["ok"]
    assert main(["run", "read_file", "--json", '{"path":"absent"}']) == 1
    assert main(["init", "coding-agent", str(tmp_path)]) == 0
    assert (
        "tools=[bash_find, bash_ripgrep, read_file]"
        in (tmp_path / "agent.py").read_text()
    )
    assert main(["init", "plugin", str(tmp_path)]) == 0
    for file in tmp_path.glob("*.py"):
        compile(file.read_text(), str(file), "exec")
    with pytest.raises(SystemExit):
        main(["init", "plugin", str(tmp_path)])


def test_embedding_retrieval():
    def embed(texts):
        return [
            [1, 0] if "greet" in text or text == "bonjour" else [0, 1] for text in texts
        ]

    with Toolbox([hello, read_file], mode="search", embedder=embed) as box:
        assert box[0](query="bonjour").startswith("1. greet")
        assert box.search("read file")[0].name == "read_file"
    for broken in (lambda _: [], lambda _: [[0]]):
        with pytest.raises(ValueError):
            Toolbox([hello], embedder=broken).search("bonjour")


def test_invalid_settings():
    from typing import Any, cast

    with pytest.raises(TypeError):
        tool(aliases="typo")
    with pytest.raises(TypeError):
        ToolSpec(aliases=cast(Any, "typo"))
    with pytest.raises(TypeError):
        ToolSpec(read_only=cast(Any, 1))

    def read_artifact():
        return "conflict"

    box = Toolbox([read_artifact])
    for setup in (
        lambda: box.with_output_limit(),
        lambda: box.with_output_limit(chars=0),
        lambda: box.with_output_limit(chars=1),
        lambda: box.with_retries(-1),
        lambda: box.with_timeout(0),
        lambda: box.with_sandbox(mode="code"),
    ):
        with pytest.raises(ValueError):
            setup()


def test_failures_and_custom_result():
    from dspy_agent_tools import ToolResult

    @tool(family="shell")
    def command(text: str):
        return text

    @tool(family="web")
    def search():
        return {"status": "error", "error": "offline"}

    def custom():
        return ToolResult(data="done")

    def failure(private: bool):
        if private:
            raise PermissionError("denied")
        raise RuntimeError("failed")

    vars(failure)["__durable_recover__"] = custom
    with Toolbox([command, search, custom, failure]).with_tracing() as box:
        assert box.call("custom").data == "done"
        for name, kwargs, code in [
            ("failure", {"private": True}, "PERMISSION_DENIED"),
            ("failure", {"private": False}, "TOOL_ERROR"),
            ("search", {}, "SEARCH_ERROR"),
            (
                "command",
                {"text": "[command timed out after 1s and was killed]\n(1.0s)"},
                "TIMEOUT",
            ),
            ("command", {"text": "[Error] unknown flag"}, "TOOL_ERROR"),
        ]:
            result = box.call(name, **kwargs)
            assert result.error and result.error.code == code

    def echo(x: int):
        return x

    assert Toolbox([dspy.Tool(echo)]).call("echo", x=3).data == 3


def test_cache_and_artifact_eviction():
    @tool(read_only=True)
    def identity(value):
        return str(value)

    with Toolbox([identity]).with_cache(60).with_output_limit(chars=2) as box:
        first = box.call("identity", value="old").metadata["handle"]
        for i in range(130):
            assert box.call("identity", value=str(i + 100)).ok
        assert not box.call("read_artifact", handle=first).ok
        with pytest.raises(ValueError):
            box.read_artifact(first, -1)
        assert box.call("identity", value="hi").data == "hi"
        assert box.call("identity", value={1, 2}).ok
    with Toolbox([hello]).with_cache(0.001) as box:
        box.call("greet", name="Ada")
        time.sleep(0.005)
        assert not box.call("greet", name="Ada").metadata["cached"]


def test_cli_failures(monkeypatch):
    def absent(name):
        raise importlib.metadata.PackageNotFoundError(name)

    monkeypatch.setattr(importlib.metadata, "version", absent)
    assert main(["doctor"]) == 1
    for args in [["run", "unknown"], ["run", "read_file", "--json", "[]"]]:
        with pytest.raises(SystemExit):
            main(args)

    def undocumented(help: str):
        return help

    for tools in [[], [undocumented]]:
        monkeypatch.setattr("dspy_agent_tools.developer.CORE", tools)
        with pytest.raises(SystemExit):
            main(["check"])
    assert main(["run", "undocumented", "--json", '{"help":"test"}']) == 0


def test_plugin_cleanup(monkeypatch):
    closed = []

    class Resource(list):
        def close(self):
            closed.append(True)

    point = SimpleNamespace(name="test", load=lambda: lambda: Resource([hello, hello]))
    monkeypatch.setattr(importlib.metadata, "entry_points", lambda **kwargs: [point])
    with pytest.raises(ValueError):
        Toolbox.from_plugins("test")
    assert closed


async def test_mcp_export_policy(monkeypatch):
    with Toolbox([hello]).with_approval("greet") as box:
        monkeypatch.setattr(
            "mcp.server.Server", lambda name, **options: SimpleNamespace(**options)
        )
        server = box.as_mcp_server()
        listing = await server.on_list_tools(None, None)
        assert listing.tools[0].annotations.read_only_hint
        result = await server.on_call_tool(
            None, SimpleNamespace(name="greet", arguments={"name": "Ada"})
        )
        assert result.is_error
        monkeypatch.setitem(sys.modules, "mcp.server", None)
        with pytest.raises(ImportError):
            box.as_mcp_server()


def test_history_and_discovery_evaluation():
    result = SimpleNamespace(call_id="1", value="ok", is_error=False)
    group = SimpleNamespace(
        tool_calls=[
            SimpleNamespace(name="search_tools", args={}, id="0"),
            SimpleNamespace(name="greet", args={"name": "Ada"}, id="1"),
        ],
        tool_call_results=SimpleNamespace(tool_call_results=[result]),
    )
    pred = SimpleNamespace(
        history=SimpleNamespace(messages=[{}, {"tool_calls": group}])
    )
    box = Toolbox([hello], mode="code")
    report = ToolEval(box, [Case("welcome", ("greet",))]).run(lambda task: pred)
    assert report["selection"] == 1
    assert report["completion"] is None


async def test_async_close_resources():
    closed = []

    class Source(list):
        def close(self):
            closed.append("sync")

    class AsyncSource(Source):
        async def aclose(self):
            closed.append("async")

    async with Toolbox([Source(), AsyncSource()]):
        pass
    assert closed == ["sync", "async"]


def test_custom_capture():
    from dspy_agent_tools.durable.lm import capture_responses

    class Custom(dspy.BaseLM):
        def __call__(self, *args, **kwargs):
            return ["result"]

    with dspy.context(lm=Custom("custom")), capture_responses() as responses:
        dspy.settings.lm("hello")
        assert responses == [["result"]]


def test_structured_adapter_errors():
    @tool(family="browser")
    def page():
        return {"status": "error", "error": "closed"}

    @tool(family="mcp")
    def service():
        return {"ok": False}

    inner = Toolbox([hello]).with_approval("greet")
    with Toolbox([inner, page, service]) as box:
        for name, kwargs, code in [
            ("greet", {"name": "Ada"}, "APPROVAL_REQUIRED"),
            ("page", {}, "BROWSER_ERROR"),
            ("service", {}, "MCP_ERROR"),
        ]:
            result = box.call(name, **kwargs)
            assert result.error and result.error.code == code
