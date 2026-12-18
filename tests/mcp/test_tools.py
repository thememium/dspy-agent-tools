"""Tests for dspy_agent_tools.mcp.tools."""

import asyncio
import importlib
import inspect
from contextlib import asynccontextmanager
from types import SimpleNamespace
from typing import ClassVar

import cloudpickle
import dspy
import pytest
from dspy.utils.dummies import DummyLM
from mcp.types import Tool as MCPTool

from dspy_agent_tools import MCP, MCPTools
from dspy_agent_tools.mcp.retry import _HTTPFailures
from dspy_agent_tools.mcp.tools import _http_transport, _sse_transport
from dspy_agent_tools.utils.dspy import _sandbox_extras

from .helpers import start, tools_module


class TestFactory:
    def test_returns_mcp_tools(self, tools):
        assert isinstance(tools, MCPTools)
        assert isinstance(tools, list)
        assert {tool.name for tool in tools} == {"add", "echo"}
        assert all(isinstance(tool, dspy.Tool) for tool in tools)

    def test_exposes_descriptions_and_schemas(self, tools):
        by_name = {tool.name: tool for tool in tools}
        assert by_name["add"].desc == "Add two integers and return the sum."
        assert by_name["add"].args["a"]["type"] == "integer"
        assert by_name["echo"].args["text"]["type"] == "string"

    def test_exposes_real_python_signatures(self, tools):
        by_name = {tool.name: tool for tool in tools}
        assert str(inspect.signature(by_name["add"].func)) == "(a: int, b: int)"
        assert str(inspect.signature(by_name["echo"].func)) == "(text: str)"

    def test_name_prefix(self):
        with start(name_prefix="srv_") as tools:
            assert {tool.name for tool in tools} == {"srv_add", "srv_echo"}

    def test_tools_are_marked_with_the_mcp_extra(self, tools):
        assert all(_sandbox_extras(tool) == ("mcp",) for tool in tools)

    async def test_tools_survive_pickling_into_a_sandbox(self, tools):
        func = cloudpickle.loads(cloudpickle.dumps(tools[0].func))

        assert await func(a=2, b=3) == "5"


class TestToolCalls:
    async def test_calls_server_through_dspy_tool(self, tools):
        by_name = {tool.name: tool for tool in tools}

        added = await by_name["add"].acall(a=2, b=3)
        echoed = await by_name["echo"].acall(text="hello")
        assert (added, echoed) == ("5", "hello")

    def test_sync_call_without_extra_configuration(self, tools):
        by_name = {tool.name: tool for tool in tools}
        assert by_name["add"](a=40, b=2) == "42"
        assert not dspy.settings.allow_tool_async_sync_conversion


class TestComposition:
    def test_combined_list_closes_both_servers(self):
        first = start(name_prefix="a_")
        second = start(name_prefix="b_")
        try:
            combined = first + second
            combined.close()
            assert first._connections[0].closed
            assert second._connections[0].closed
        finally:
            first.close()
            second.close()

    def test_adds_regular_tools_and_keeps_handle(self, tools):
        def shout(text: str) -> str:
            """Uppercase the text."""
            return text.upper()

        combined = tools + [shout]
        assert isinstance(combined, MCPTools)
        assert [tool.name for tool in tools] == ["add", "echo"]
        assert combined[-1] is shout

        reversed_combined = [shout] + tools
        assert isinstance(reversed_combined, MCPTools)
        assert reversed_combined[0] is shout
        assert [tool.name for tool in reversed_combined[1:]] == ["add", "echo"]

    async def test_combines_multiple_servers(self):
        async with start(name_prefix="a_") as first, start(name_prefix="b_") as second:
            combined = first + second
            assert isinstance(combined, MCPTools)
            assert [tool.name for tool in combined] == [
                "a_add",
                "a_echo",
                "b_add",
                "b_echo",
            ]

            by_name = {tool.name: tool for tool in combined}
            assert await by_name["b_add"].acall(a=1, b=1) == "2"

    def test_react_accepts_mcp_tools(self, tools):
        def shout(text: str) -> str:
            """Uppercase the text."""
            return text.upper()

        class QA(dspy.Signature):
            question: str = dspy.InputField()
            answer: str = dspy.OutputField()

        agent = dspy.ReAct(
            QA,
            tools=tools + [shout],
            max_iters=2,
        )
        assert isinstance(agent, dspy.ReAct)

    def test_react_runs_mcp_tool_synchronously(self, tools):
        class QA(dspy.Signature):
            question: str = dspy.InputField()
            answer: str = dspy.OutputField()

        lm = DummyLM(
            [
                {
                    "next_thought": "add them",
                    "next_tool_name": "add",
                    "next_tool_args": {"a": 2, "b": 3},
                },
                {
                    "next_thought": "done",
                    "next_tool_name": "finish",
                    "next_tool_args": {},
                },
                {"reasoning": "observed the sum", "answer": "5"},
            ]
        )
        agent = dspy.ReAct(QA, tools=tools, max_iters=3)

        with dspy.context(lm=lm):
            prediction = agent(question="what is 2+3?")

        assert prediction.trajectory["observation_0"] == "5"
        assert prediction.answer == "5"


class TestTransportSelection:
    @pytest.fixture()
    def selected(self, monkeypatch):
        calls = []

        for kind, name in (
            ("stdio", "_stdio_transport"),
            ("http", "_http_transport"),
            ("sse", "_sse_transport"),
        ):

            def factory(*args, _kind=kind, **kwargs):
                calls.append(_kind)
                return lambda: None

            monkeypatch.setattr(tools_module, name, factory)
        monkeypatch.setattr(
            tools_module, "_build_tools", lambda factory, **kwargs: factory
        )
        return calls

    def test_infers_stdio_from_command(self, selected):
        MCP(command="npx", args=["server"])
        assert selected == ["stdio"]

    def test_infers_http_from_url(self, selected):
        MCP(url="https://example.com/mcp")
        assert selected == ["http"]

    def test_explicit_http(self, selected):
        MCP(url="https://example.com/mcp", transport="http")
        assert selected == ["http"]

    def test_explicit_sse(self, selected):
        MCP(url="https://example.com/sse", transport="sse")
        assert selected == ["sse"]

    def test_requires_command_or_url(self):
        with pytest.raises(ValueError, match="requires command"):
            MCP()

    def test_rejects_command_and_url(self):
        with pytest.raises(ValueError, match="not both"):
            MCP(command="npx", url="https://example.com/mcp")

    def test_rejects_unknown_transport(self):
        with pytest.raises(ValueError, match="Unknown transport"):
            MCP(command="npx", transport="websocket")

    def test_stdio_requires_command(self):
        with pytest.raises(ValueError, match="requires command"):
            MCP(transport="stdio")

    def test_stdio_rejects_url(self):
        with pytest.raises(ValueError, match="does not accept url"):
            MCP(url="https://example.com/mcp", transport="stdio")

    def test_http_requires_url(self):
        with pytest.raises(ValueError, match="requires url"):
            MCP(transport="http")

    def test_http_rejects_command(self):
        with pytest.raises(ValueError, match="does not accept command"):
            MCP(command="npx", transport="http")

    def test_sse_requires_url(self):
        with pytest.raises(ValueError, match="requires url"):
            MCP(transport="sse")

    def test_custom_transport_rejects_command_or_url(self):
        with pytest.raises(ValueError, match="not both"):
            MCP(transport=lambda: None, command="npx")

    def test_custom_transport_is_used_directly(self, monkeypatch):
        def custom():
            return None

        monkeypatch.setattr(
            tools_module, "_build_tools", lambda factory, **kwargs: factory
        )

        assert MCP(transport=custom) is custom


class TestHttpTransport:
    def _fake_import(self, monkeypatch, module):
        real_import = importlib.import_module

        def fake_import(name, package=None):
            if name == "mcp.client.streamable_http":
                return module
            return real_import(name, package)

        monkeypatch.setattr(
            tools_module, "importlib", SimpleNamespace(import_module=fake_import)
        )

    async def test_missing_client_raises(self, monkeypatch):
        self._fake_import(monkeypatch, SimpleNamespace())
        transport = _http_transport(
            "http://example/mcp",
            headers=None,
            timeout=1.0,
            sse_read_timeout=2.0,
            auth=None,
            http_client_factory=None,
            terminate_on_close=True,
        )

        with pytest.raises(ImportError, match="Streamable HTTP client"):
            async with transport():
                pass

    async def test_builds_sdk_http_client_and_yields_streams(self, monkeypatch):
        self._fake_import(monkeypatch, _fake_streamable_sdk())
        failures = _HTTPFailures()
        transport = _http_transport(
            "http://example/mcp",
            headers=None,
            timeout=1.0,
            sse_read_timeout=2.0,
            auth=None,
            http_client_factory=None,
            terminate_on_close=True,
            failures=failures,
        )

        async with transport() as streams:
            assert streams == ("read", "write")

    async def test_uses_supplied_httpclient_factory(self, monkeypatch):
        self._fake_import(monkeypatch, _fake_streamable_sdk())
        transport = _http_transport(
            "http://example/mcp",
            headers=None,
            timeout=1.0,
            sse_read_timeout=2.0,
            auth=None,
            http_client_factory=_FakeHttpClient,
            terminate_on_close=True,
        )

        async with transport() as streams:
            assert streams == ("read", "write")

    async def test_sse_transport_wraps_client_factory(self, monkeypatch):
        import mcp.client.sse as sse_module

        seen = {}
        built = []

        @asynccontextmanager
        async def sse_client(**kwargs):
            seen.update(kwargs)
            yield ("read", "write")

        monkeypatch.setattr(sse_module, "sse_client", sse_client)

        def factory():
            built.append(True)
            return object()

        transport = _sse_transport(
            "http://example/sse",
            headers={"X-Test": "1"},
            timeout=5.0,
            sse_read_timeout=2.0,
            auth=None,
            httpx_client_factory=factory,
        )

        async with transport() as streams:
            assert streams == ("read", "write")
        assert seen["url"] == "http://example/sse"
        assert callable(seen["httpx_client_factory"])
        assert seen["httpx_client_factory"](url="ignored") is not None
        assert built == [True]

    async def test_sse_transport_closes_oauth_handler(self, monkeypatch):
        import mcp.client.sse as sse_module

        closed = []
        seen = {}

        async def closer() -> None:
            closed.append(True)

        async def provider(self, server_url: str):
            return "handler", closer

        @asynccontextmanager
        async def sse_client(**kwargs):
            seen.update(kwargs)
            yield ("read", "write")

        monkeypatch.setattr(tools_module.MCPOAuth, "_provider", provider)
        monkeypatch.setattr(sse_module, "sse_client", sse_client)
        transport = _sse_transport(
            "http://example/sse",
            headers=None,
            timeout=5.0,
            sse_read_timeout=2.0,
            auth=tools_module.MCPOAuth(open_browser=False),
            httpx_client_factory=None,
        )

        async with transport() as streams:
            assert streams == ("read", "write")
        assert seen["auth"] == "handler"
        assert closed == [True]


class _FakeHttpClient:
    def __init__(self):
        self.event_hooks = {}

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc_info):
        return False


def _fake_streamable_sdk():
    @asynccontextmanager
    async def streamable_http_client(url, *, http_client=None, terminate_on_close=True):
        yield ("read", "write")

    def create_mcp_http_client(**kwargs):
        return _FakeHttpClient()

    return SimpleNamespace(
        streamable_http_client=streamable_http_client,
        create_mcp_http_client=create_mcp_http_client,
    )


class TestPaginatedDiscovery:
    @pytest.fixture
    def connection(self, monkeypatch):
        class Session:
            cursors: ClassVar[list] = []
            pages: ClassVar[dict] = {
                None: SimpleNamespace(
                    tools=[MCPTool(name="first", input_schema={"type": "object"})],
                    next_cursor="page2",
                ),
                "page2": SimpleNamespace(
                    tools=[MCPTool(name="second", input_schema={"type": "object"})],
                    next_cursor=None,
                ),
            }

            async def list_tools(self, *, params=None):
                cursor = None if params is None else params.cursor
                self.cursors.append(cursor)
                return self.pages[cursor]

        class Connection:
            def __init__(self, *args, **kwargs):
                self.session = Session()
                self.closed = False
                self.timeouts = []

            def run(self, coro, timeout=None):
                self.timeouts.append(timeout)
                return asyncio.run(coro)

            def close(self):
                self.closed = True

        made = []

        def connect(*args, **kwargs):
            result = Connection()
            made.append(result)
            return result

        monkeypatch.setattr(tools_module, "_Connection", connect)
        return made, Session

    def test_collects_every_page_with_a_deadline(self, connection):
        made, _ = connection
        with MCP(command="unused", startup_timeout=2) as tools:
            assert [tool.name for tool in tools] == ["first", "second"]
            assert made[0].session.cursors == [None, "page2"]
            assert all(0 < timeout <= 2 for timeout in made[0].timeouts)
        assert made[0].closed

    def test_repeated_cursor_closes_connection(self, connection):
        made, session = connection
        session.pages["page2"].next_cursor = "page2"
        with pytest.raises(RuntimeError, match="repeated pagination cursor"):
            MCP(command="unused")
        assert made[0].closed

    def test_empty_string_is_an_opaque_cursor(self, connection):
        made, session = connection
        session.pages[None].next_cursor = ""
        session.pages[""] = session.pages.pop("page2")
        with MCP(command="unused") as tools:
            assert [tool.name for tool in tools] == ["first", "second"]
            assert made[0].session.cursors == [None, ""]

    def test_handshake_cannot_use_up_listing_budget(self, connection, monkeypatch):
        made, _ = connection
        times = iter([0.0, 2.0])
        monkeypatch.setattr(
            tools_module, "time", SimpleNamespace(monotonic=lambda: next(times))
        )
        with pytest.raises(TimeoutError, match="tool listing exceeded"):
            MCP(command="unused", startup_timeout=1)
        assert made[0].closed


class TestSandboxTransport:
    def test_http_and_sse_transports_are_serializable(self):
        http = _http_transport(
            "https://example.com/mcp",
            headers={"Authorization": "Bearer token"},
            timeout=30.0,
            sse_read_timeout=300.0,
            auth=None,
            http_client_factory=None,
            terminate_on_close=True,
            failures=_HTTPFailures(),
        )
        sse = _sse_transport(
            "https://example.com/sse",
            headers={"Authorization": "Bearer token"},
            timeout=5.0,
            sse_read_timeout=300.0,
            auth=None,
            httpx_client_factory=None,
        )

        assert callable(cloudpickle.loads(cloudpickle.dumps(http)))
        assert callable(cloudpickle.loads(cloudpickle.dumps(sse)))
