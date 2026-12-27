"""Tests for MCP prompts, resources, and resource templates."""

import asyncio
import base64
import inspect
import json
from types import SimpleNamespace
from typing import Any, cast

import dspy
import pytest
from dspy.utils.dummies import DummyLM
from mcp.types import ImageContent, TextContent

from dspy_agent_tools import MCP, MCPTools, Toolbox
from dspy_agent_tools.mcp.primitives import (
    MCPPrompt,
    MCPPromptArgument,
    MCPPromptMessage,
    MCPPromptResult,
    MCPResource,
    MCPResourceContent,
    MCPResourceResult,
    MCPResourceTemplate,
)
from dspy_agent_tools.utils.dspy import _sandbox_extras

from .helpers import primitives_module, start_primitives, tools_module


@pytest.fixture()
def primitives():
    client = start_primitives()
    try:
        yield client
    finally:
        client.close()


class TestDiscovery:
    def test_exposes_prompts_resources_and_templates(self, primitives):
        assert [tool.name for tool in primitives] == [
            "get_stock",
            "get_inventory",
            "get_item",
            "analyze_stock",
            "summarize_stock",
        ]
        assert primitives.resources == (
            MCPResource(
                name="get_inventory",
                uri="stock://inventory",
                description="Get stock levels for all items.",
                mime_type="application/json",
            ),
        )
        assert primitives.resource_templates == (
            MCPResourceTemplate(
                name="get_item",
                uri_template="stock://{item}",
                description="Get the number of units of an item in stock.",
                mime_type="text/plain",
            ),
        )
        assert primitives.prompts == (
            MCPPrompt(
                name="analyze_stock",
                description="Ask the assistant to analyze stock levels for an item.",
                arguments=(MCPPromptArgument(name="item", required=True),),
            ),
            MCPPrompt(
                name="summarize_stock",
                description="Ask the assistant to summarize stock levels for an item.",
                arguments=(
                    MCPPromptArgument(name="item", required=True),
                    MCPPromptArgument(name="style", required=False),
                ),
            ),
        )

    def test_generated_tools_are_read_only_mcp_entries(self, primitives):
        assert all(entry.spec.family == "mcp" for entry in primitives.entries)
        assert all(entry.spec.read_only for entry in primitives.entries[1:])
        assert all(_sandbox_extras(tool) == ("mcp",) for tool in primitives)
        assert all(
            callable(getattr(tool.func, "__durable_recover__", None))
            for tool in primitives
        )

    def test_name_prefix_applies_to_generated_tools(self):
        with start_primitives(name_prefix="srv_") as tools:
            assert [tool.name for tool in tools] == [
                "srv_get_stock",
                "srv_get_inventory",
                "srv_get_item",
                "srv_analyze_stock",
                "srv_summarize_stock",
            ]
            assert tools.resources[0].name == "get_inventory"
            assert tools.prompts[0].name == "analyze_stock"

    def test_paginated_primitives_are_collected(self, monkeypatch):
        class Session:
            def __init__(self):
                self.calls: list[tuple[str, str | None]] = []
                self.server_capabilities: Any = None
                self.pages = {
                    ("list_tools", None): SimpleNamespace(
                        tools=[],
                        next_cursor=None,
                    ),
                    ("list_prompts", None): SimpleNamespace(
                        prompts=[
                            SimpleNamespace(
                                name="first_prompt",
                                description="First.",
                                arguments=None,
                            )
                        ],
                        next_cursor="p2",
                    ),
                    ("list_prompts", "p2"): SimpleNamespace(
                        prompts=[
                            SimpleNamespace(
                                name="second_prompt",
                                description=None,
                                arguments=None,
                            )
                        ],
                        next_cursor=None,
                    ),
                    ("list_resources", None): SimpleNamespace(
                        resources=[
                            SimpleNamespace(
                                name="first_resource",
                                uri="test://first",
                                description=None,
                                mimeType="text/plain",
                            )
                        ],
                        next_cursor=None,
                    ),
                    ("list_resource_templates", None): SimpleNamespace(
                        resourceTemplates=[
                            SimpleNamespace(
                                name="first_template",
                                uriTemplate="test://{id}",
                                description=None,
                                mimeType="text/plain",
                            )
                        ],
                        nextCursor=None,
                    ),
                }

            async def list_tools(self, *, params=None):
                return self._page("list_tools", params)

            async def list_prompts(self, *, params=None):
                return self._page("list_prompts", params)

            async def list_resources(self, *, params=None):
                return self._page("list_resources", params)

            async def list_resource_templates(self, *, params=None):
                return self._page("list_resource_templates", params)

            def _page(self, method, params):
                cursor = None if params is None else params.cursor
                self.calls.append((method, cursor))
                return self.pages[(method, cursor)]

        class Connection:
            def __init__(self, *_args, **_kwargs):
                self.session = Session()
                self.session.server_capabilities = SimpleNamespace(
                    prompts=object(), resources=object()
                )
                self.closed = False

            def run(self, coro, timeout=None):
                return asyncio.run(coro)

            def close(self):
                self.closed = True

        made = []

        def connect(*args, **kwargs):
            connection = Connection()
            made.append(connection)
            return connection

        monkeypatch.setattr(tools_module, "_Connection", connect)
        with MCP(command="unused") as tools:
            assert [tool.name for tool in tools] == [
                "first_resource",
                "first_template",
                "first_prompt",
                "second_prompt",
            ]
            assert ("list_prompts", None) in made[0].session.calls
            assert ("list_prompts", "p2") in made[0].session.calls
        assert made[0].closed


class TestPrimitiveTools:
    def test_calls_generated_tools_synchronously(self, primitives):
        by_name = {tool.name: tool for tool in primitives}
        assert by_name["get_inventory"]() == json.dumps({"plumbus": 5, "portal-gun": 2})
        assert by_name["get_item"](item="portal-gun") == "2"
        assert by_name["analyze_stock"](item="plumbus") == (
            "Check the current stock level for 'plumbus' using get_stock, "
            "then explain whether it needs restocking."
        )
        assert by_name["summarize_stock"](item="plumbus") == (
            "Summarize stock for 'plumbus' in brief style."
        )
        assert (
            by_name["summarize_stock"](item="plumbus", style="detailed")
            == "Summarize stock for 'plumbus' in detailed style."
        )

    async def test_calls_generated_tools_asynchronously(self, primitives):
        by_name = {tool.name: tool for tool in primitives}
        assert await by_name["get_inventory"].acall() == json.dumps(
            {"plumbus": 5, "portal-gun": 2}
        )
        assert await by_name["get_item"].acall(item="portal-gun") == "2"
        assert await by_name["analyze_stock"].acall(item="plumbus") == (
            "Check the current stock level for 'plumbus' using get_stock, "
            "then explain whether it needs restocking."
        )
        assert (
            await by_name["summarize_stock"].acall(item="plumbus", style="detailed")
            == "Summarize stock for 'plumbus' in detailed style."
        )

    def test_generated_tools_expose_schemas_and_signatures(self, primitives):
        by_name = {tool.name: tool for tool in primitives}
        assert str(inspect.signature(by_name["get_item"].func)) == "(item: str)"
        assert str(inspect.signature(by_name["analyze_stock"].func)) == ("(item: str)")
        summary = by_name["summarize_stock"]
        parameters = summary.format_as_litellm_function_call()["function"]["parameters"]
        assert parameters["required"] == ["item"]
        assert parameters["properties"]["style"]["type"] == "string"
        assert inspect.signature(summary.func).parameters["style"].default is None

    def test_toolbox_accepts_generated_primitive_tools(self, primitives):
        with Toolbox(primitives) as box:
            result = box.call("get_item", item="portal-gun")
            assert result.ok
            assert result.data == "2"

    def test_react_can_call_a_prompt_tool(self, primitives):
        class Stock(dspy.Signature):
            question: str = dspy.InputField()
            answer: str = dspy.OutputField()

        lm = DummyLM(
            [
                {
                    "next_thought": "get the prompt",
                    "next_tool_name": "analyze_stock",
                    "next_tool_args": {"item": "plumbus"},
                },
                {
                    "next_thought": "done",
                    "next_tool_name": "finish",
                    "next_tool_args": {},
                },
                {"reasoning": "done", "answer": "restock"},
            ]
        )
        agent = dspy.ReAct(Stock, tools=primitives, max_iters=3)
        with dspy.context(lm=lm):
            prediction = agent(question="analyze plumbus")
        assert "plumbus" in prediction.trajectory["observation_0"]
        assert prediction.answer == "restock"


class TestDirectAccess:
    def test_read_resource_returns_normalized_contents(self, primitives):
        inventory = primitives.read_resource("stock://inventory")
        assert isinstance(inventory, MCPResourceResult)
        assert inventory.text == json.dumps({"plumbus": 5, "portal-gun": 2})
        assert inventory.contents == (
            MCPResourceContent(
                uri="stock://inventory",
                mime_type="application/json",
                text=json.dumps({"plumbus": 5, "portal-gun": 2}),
            ),
        )

        template = primitives.read_resource("stock://portal-gun")
        assert template.text == "2"
        assert template.contents[0].mime_type == "text/plain"

    def test_get_prompt_returns_messages_and_description(self, primitives):
        result = primitives.get_prompt("analyze_stock", {"item": "plumbus"})
        assert isinstance(result, MCPPromptResult)
        assert result.description == (
            "Ask the assistant to analyze stock levels for an item."
        )
        assert result.text == (
            "Check the current stock level for 'plumbus' using get_stock, "
            "then explain whether it needs restocking."
        )
        assert result.messages == (
            MCPPromptMessage(
                role="user",
                content=(
                    "Check the current stock level for 'plumbus' using get_stock, "
                    "then explain whether it needs restocking."
                ),
            ),
        )

    async def test_direct_methods_await_from_event_loop(self, primitives):
        resource = await primitives.read_resource("stock://inventory")
        prompt = await primitives.get_prompt(
            "summarize_stock", {"item": "plumbus", "style": "detailed"}
        )
        assert resource.text == json.dumps({"plumbus": 5, "portal-gun": 2})
        assert prompt.text == "Summarize stock for 'plumbus' in detailed style."

    def test_unknown_prompt_and_resource_raise(self, primitives):
        with pytest.raises(ValueError, match="No MCP server advertises prompt"):
            primitives.get_prompt("missing")
        with pytest.raises(ValueError, match="No MCP server advertises resource"):
            primitives.read_resource("missing://item")

    def test_direct_methods_raise_after_close(self):
        tools = start_primitives()
        tools.close()
        with pytest.raises(RuntimeError, match="MCP server is closed"):
            tools.get_prompt("analyze_stock")
        with pytest.raises(RuntimeError, match="MCP server is closed"):
            tools.read_resource("stock://inventory")

    def test_generated_tools_raise_after_close(self):
        tools = start_primitives()
        tool = {item.name: item for item in tools}["get_inventory"]
        tools.close()
        with pytest.raises(RuntimeError, match="MCP server is closed"):
            tool()

    def test_combined_servers_aggregate_and_reject_ambiguous_names(self):
        first = start_primitives(name_prefix="a_")
        second = start_primitives(name_prefix="b_")
        try:
            combined = first + second
            assert len(combined.prompts) == 4
            assert len(combined.resources) == 2
            assert len(combined.resource_templates) == 2
            with pytest.raises(ValueError, match="Multiple MCP servers"):
                combined.get_prompt("analyze_stock")
            with pytest.raises(ValueError, match="Multiple MCP servers"):
                combined.read_resource("stock://inventory")
        finally:
            first.close()
            second.close()


class TestRoutingBranches:
    def test_prompt_routing_requires_listed_match(self):
        route = MCPTools._prompt_connection  # type: ignore[attr-defined]
        connection = SimpleNamespace(prompts=(MCPPrompt(name="known"),))
        tools = MCPTools([], [connection])
        assert route(tools, "known") is connection

        missing = MCPTools([], [SimpleNamespace(prompts=())])
        with pytest.raises(ValueError, match="No MCP server advertises prompt"):
            route(missing, "unknown")

        ambiguous = MCPTools(
            [],
            [
                SimpleNamespace(prompts=(MCPPrompt(name="same"),)),
                SimpleNamespace(prompts=(MCPPrompt(name="same"),)),
            ],
        )
        with pytest.raises(ValueError, match="Multiple MCP servers advertise"):
            route(ambiguous, "same")

    def test_resource_routing_checks_static_then_templates(self):
        route = MCPTools._resource_connection  # type: ignore[attr-defined]
        connection = SimpleNamespace(
            resources=(MCPResource(name="r", uri="test://one"),),
            resource_templates=(
                MCPResourceTemplate(name="t", uri_template="test://items/{id}"),
            ),
        )
        tools = MCPTools([], [connection])
        assert route(tools, "test://one") is connection
        assert route(tools, "test://items/42") is connection

        missing = MCPTools(
            [],
            [SimpleNamespace(resources=(), resource_templates=())],
        )
        with pytest.raises(ValueError, match="No MCP server advertises resource"):
            route(missing, "other://x")

        duplicate = MCPTools(
            [],
            [
                SimpleNamespace(resources=(MCPResource(name="a", uri="dup://x"),)),
                SimpleNamespace(resources=(MCPResource(name="b", uri="dup://x"),)),
            ],
        )
        with pytest.raises(ValueError, match="Multiple MCP servers advertise"):
            route(duplicate, "dup://x")

        duplicate_templates = MCPTools(
            [],
            [
                SimpleNamespace(
                    resources=(),
                    resource_templates=(
                        MCPResourceTemplate(name="a", uri_template="dup://{id}"),
                    ),
                ),
                SimpleNamespace(
                    resources=(),
                    resource_templates=(
                        MCPResourceTemplate(name="b", uri_template="dup://{other}"),
                    ),
                ),
            ],
        )
        with pytest.raises(ValueError, match="Multiple MCP servers match"):
            route(duplicate_templates, "dup://1")

    def test_session_call_rejects_closed_sessions(self):
        with pytest.raises(RuntimeError, match="MCP server is closed"):
            tools_module._session_call(
                cast(Any, SimpleNamespace(closed=True, session=None)),
                "list_tools",
            )
        with pytest.raises(RuntimeError, match="MCP server is closed"):
            tools_module._session_call(
                cast(Any, SimpleNamespace(closed=False, session=None)),
                "list_tools",
            )

    def test_unique_name_suffixes_repeated_collisions(self):
        used = {"get_item", "get_item_resource"}
        assert (
            tools_module._unique_name("get_item", used, "resource")
            == "get_item_resource_2"
        )


class TestConversions:
    def test_prompt_conversion_handles_text_and_non_text(self):
        text = TextContent(type="text", text="hello")
        image = ImageContent(type="image", data="abc", mime_type="image/png")
        raw = SimpleNamespace(
            description="desc",
            messages=[
                SimpleNamespace(role="user", content=text),
                SimpleNamespace(role="assistant", content=image),
                SimpleNamespace(role="user", content="raw"),
                SimpleNamespace(role="user", content={"type": "custom"}),
                SimpleNamespace(role="user", content=SimpleNamespace(type="audio")),
            ],
        )
        result = primitives_module.prompt_result_from_mcp(raw)
        assert result.description == "desc"
        assert result.messages[0].content == "hello"
        assert result.messages[1].content == {
            "type": "image",
            "data": "abc",
            "mimeType": "image/png",
        }
        assert result.messages[2].content == "raw"
        assert result.messages[3].content == {"type": "custom"}
        assert result.messages[4].content == {"type": "audio"}
        assert result.text is None
        assert primitives_module.prompt_value(result) == [
            {"role": "user", "content": "hello"},
            {"role": "assistant", "content": result.messages[1].content},
            {"role": "user", "content": "raw"},
            {"role": "user", "content": {"type": "custom"}},
            {"role": "user", "content": {"type": "audio"}},
        ]
        assert (
            primitives_module.prompt_value(
                MCPPromptResult(
                    messages=(MCPPromptMessage(role="user", content="one"),)
                )
            )
            == "one"
        )
        assert MCPPromptResult().text is None
        assert primitives_module.prompt_value(MCPPromptResult()) == []

    def test_resource_conversion_decodes_blobs_and_camel_case(self):
        raw = SimpleNamespace(
            contents=[
                SimpleNamespace(uri="data://text", mimeType="text/plain", text="hi"),
                SimpleNamespace(
                    uri="data://bin",
                    mimeType="application/octet-stream",
                    blob=base64.b64encode(b"\x00\x01").decode(),
                ),
            ]
        )
        result = primitives_module.resource_result_from_mcp(raw)
        assert result.contents == (
            MCPResourceContent(uri="data://text", mime_type="text/plain", text="hi"),
            MCPResourceContent(
                uri="data://bin",
                mime_type="application/octet-stream",
                blob=b"\x00\x01",
            ),
        )
        assert result.text is None
        assert primitives_module.resource_value(result) == ["hi", b"\x00\x01"]
        assert (
            primitives_module.resource_value(
                MCPResourceResult(
                    contents=(MCPResourceContent(uri="data://bin", blob=b"\x00"),)
                )
            )
            == b"\x00"
        )
        assert primitives_module.resource_value(MCPResourceResult()) is None
        assert MCPResourceResult().text is None
        assert (
            MCPResourceResult(contents=(MCPResourceContent(uri="data://empty"),)).text
            is None
        )

    def test_sdk_metadata_conversion_supports_camel_case(self):
        prompt = primitives_module.prompt_from_mcp(
            SimpleNamespace(
                name="p",
                title="Prompt",
                description="Desc",
                arguments=[
                    SimpleNamespace(
                        name="arg",
                        title="Arg",
                        description="Argument",
                        required=True,
                    )
                ],
            )
        )
        assert prompt == MCPPrompt(
            name="p",
            title="Prompt",
            description="Desc",
            arguments=(
                MCPPromptArgument(
                    name="arg",
                    title="Arg",
                    description="Argument",
                    required=True,
                ),
            ),
        )
        resource = primitives_module.resource_from_mcp(
            SimpleNamespace(
                name="r",
                uri="test://r",
                title="Resource",
                description="Desc",
                mimeType="text/plain",
                size=3,
            )
        )
        assert resource == MCPResource(
            name="r",
            uri="test://r",
            title="Resource",
            description="Desc",
            mime_type="text/plain",
            size=3,
        )
        template = primitives_module.resource_template_from_mcp(
            SimpleNamespace(
                name="t",
                uriTemplate="test://{id}",
                title="Template",
                description="Desc",
                mimeType="text/plain",
            )
        )
        assert template == MCPResourceTemplate(
            name="t",
            uri_template="test://{id}",
            title="Template",
            description="Desc",
            mime_type="text/plain",
        )

    def test_prompt_and_template_schemas(self):
        prompt = MCPPrompt(
            name="p",
            arguments=(
                MCPPromptArgument(name="item", description="Item name", required=True),
                MCPPromptArgument(name="style"),
            ),
        )
        assert primitives_module.prompt_schema(prompt) == {
            "type": "object",
            "properties": {
                "item": {"type": "string", "description": "Item name"},
                "style": {"type": "string"},
            },
            "required": ["item"],
            "additionalProperties": False,
        }
        assert primitives_module.template_schema("test://{item}{?limit}") == {
            "type": "object",
            "properties": {"item": {"type": "string"}, "limit": {"type": "string"}},
            "required": ["item"],
            "additionalProperties": False,
        }


class TestUriTemplates:
    def test_expands_rfc6570_operators(self):
        expand = primitives_module.expand_uri_template
        assert expand("stock://{item}", {"item": "portal gun"}) == (
            "stock://portal%20gun"
        )
        assert expand("test://{+path}", {"path": "a/b"}) == "test://a/b"
        assert expand("test://items{#frag}", {"frag": "top"}) == ("test://items#top")
        assert expand("file{.ext}", {"ext": "json"}) == "file.json"
        assert expand("root{/seg}", {"seg": "a b"}) == "root/a%20b"
        assert expand("test{;flag}", {"flag": ""}) == "test;flag"
        assert expand("test{;count}", {"count": "2"}) == "test;count=2"
        assert expand("test{?q,limit}", {"q": "a b", "limit": "5"}) == (
            "test?q=a%20b&limit=5"
        )
        assert expand("test{?missing}", {}) == "test"
        assert expand("test{&x}", {"x": ""}) == "test&x="
        assert expand("test{?missing}", {"missing": None}) == "test"
        assert expand("test{first:3}", {"first": "abcdef"}) == "testabc"
        assert expand("test{items*}", {"items": "a"}) == "testa"
        assert expand("test{}{x}", {"x": "1"}) == "test1"
        assert expand("test{unknown:bad}", {"unknown:bad": "v"}) == "testv"
        assert expand("test{+}", {}) == "test"

    def test_matches_templates(self):
        match = primitives_module.uri_matches_template
        assert match("stock://{item}", "stock://portal-gun")
        assert not match("stock://{item}", "other://portal-gun")
        assert not match("stock://inventory", "stock://other")
        assert primitives_module.template_variables("test://{id}{?limit}{/rest}") == (
            ("id", True),
            ("limit", False),
            ("rest", True),
        )
        assert primitives_module.template_variables("test://{}") == ()
