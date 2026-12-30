"""Tests for ReAct speculative tool calling (native and text tool calls)."""

from __future__ import annotations

import asyncio
import concurrent.futures
import json
from types import SimpleNamespace
from typing import Any, cast

import dspy
import pytest
from dspy.primitives.prediction import Prediction
from dspy.utils.dummies import DummyLM
from dspy.utils.exceptions import AdapterParseError
from dspy_rlm_hooks import SpecTool

from dspy_agent_tools import Patch, SpeculationConfig, read_file, tool
from dspy_agent_tools.patch import react_speculation as rs

from .helpers import QA


def _chunk(
    content: str | None = None,
    tool_calls: Any = None,
    finish_reason: str | None = None,
) -> Any:
    return SimpleNamespace(
        choices=[
            SimpleNamespace(
                delta=SimpleNamespace(content=content, tool_calls=tool_calls),
                finish_reason=finish_reason,
            )
        ]
    )


def _native_call(name: str | None = None, arguments: Any = None, index: int = 0) -> Any:
    function = SimpleNamespace(name=name, arguments=arguments)
    return SimpleNamespace(index=index, function=function)


def _legacy_lm() -> DummyLM:
    return DummyLM(
        [
            {
                "next_thought": "look",
                "next_tool_name": "lookup",
                "next_tool_args": {"q": "a"},
            },
            {"next_thought": "done", "next_tool_name": "finish", "next_tool_args": {}},
            {"reasoning": "done", "answer": "ok"},
        ]
    )


def _v2_lm(q: str = "a") -> DummyLM:
    return DummyLM(
        [
            {
                "next_thought": "look",
                "tool_calls": {"tool_calls": [{"name": "lookup", "args": {"q": q}}]},
            },
            {
                "next_thought": "done",
                "tool_calls": {
                    "tool_calls": [{"name": "submit", "args": {"answer": "ok"}}]
                },
            },
        ]
    )


def _parse_error() -> AdapterParseError:
    return AdapterParseError(
        "ChatAdapter", cast(Any, dspy.Signature)("q -> a"), "bad", "missing fields"
    )


def test_react_patch_defaults_config_rebuild_and_disable():
    calls: list[str] = []

    @tool(speculative=True, deterministic=True, latency_hint_ms=12)
    def lookup(q: str) -> str:
        calls.append(q)
        return f"v:{q}"

    agent = dspy.ReAct(QA, tools=[lookup])
    config = SpeculationConfig(
        max_inflight=3,
        max_dispatches_per_turn=10,
        streaming=False,
        speculate_user_tools=True,
    )
    Patch(agent, speculation=config)
    assert vars(agent)["_speculation_config"] is config
    registry = agent._speculator.registry
    assert registry.get("lookup").speculatable is True
    assert registry.get("lookup").deterministic is True
    assert registry.get("lookup").latency_hint_ms == 12
    assert "finish" not in registry.names()

    # Adding an unmarked tool rebuilds and restores raw tools before wrapping.
    Patch(agent, tools=[read_file])
    assert registry is not agent._speculator.registry
    assert set(agent._speculator.registry.names()) == {"lookup", "read_file"}

    Patch(agent, speculation=False)
    assert "_react_speculation" not in vars(agent)
    assert "_speculation_config" not in vars(agent)

    Patch(agent, tools=[lookup])
    assert "_speculation_config" not in vars(agent)
    Patch(agent, speculation=True)
    assert vars(agent)["_speculation_config"] == config

    # A fresh ReAct Patch enables default speculation automatically.
    fresh = dspy.ReAct(QA, tools=[lookup])
    Patch(fresh)
    assert vars(fresh)["_speculation_config"] == SpeculationConfig()


def test_reactv2_patch_speculation_default_and_rebuild():
    @tool(speculative=True)
    def lookup(q: str) -> str:
        return f"v:{q}"

    agent = dspy.ReActV2(QA, tools=[lookup])
    Patch(agent, tools=[read_file])
    assert "_react_speculation" in vars(agent)
    assert set(agent._speculator.registry.names()) == {"lookup", "read_file"}
    assert agent._react_speculation.mode == "tool_calls"
    Patch(agent, tools=[lookup])
    assert "read_file" in agent.tools


def test_react_fallback_execution_sync_and_async_claim_once():
    calls: list[str] = []

    @tool(speculative=True)
    def lookup(q: str) -> str:
        calls.append(q)
        return f"v:{q}"

    agent = dspy.ReAct(QA, tools=[lookup], max_iters=2)
    Patch(agent, speculation=SpeculationConfig(streaming=False))
    with dspy.context(lm=_legacy_lm()):
        pred = agent(question="x")
    assert pred.answer == "ok"
    assert calls == ["a"]
    assert agent._speculator.stats() == {
        "speculated": 1,
        "claimed": 1,
        "evicted": 0,
    }

    calls.clear()
    async_agent = dspy.ReAct(QA, tools=[lookup], max_iters=2)
    Patch(async_agent, speculation=SpeculationConfig(streaming=False))
    with dspy.context(lm=_legacy_lm()):
        pred = asyncio.run(async_agent.acall(question="x"))
    assert pred.answer == "ok"
    assert calls == ["a"]
    assert async_agent._speculator.stats()["claimed"] == 1


def test_reactv2_fallback_execution_sync_and_async_and_unspeculative_tools():
    calls: list[str] = []

    @tool(speculative=True)
    def lookup(q: str) -> str:
        calls.append(q)
        return f"v:{q}"

    def plain(q: str) -> str:
        calls.append(q)
        return f"p:{q}"

    agent = dspy.ReActV2(QA, tools=[lookup], max_iters=2)
    Patch(agent, tools=[plain], speculation=SpeculationConfig(streaming=False))
    assert set(agent._speculator.registry.names()) == {"lookup"}
    with dspy.context(lm=_v2_lm()):
        pred = agent(question="x")
    assert pred.answer == "ok"
    assert calls == ["a"]
    assert agent._speculator.stats()["claimed"] == 1

    calls.clear()
    overridden = dspy.ReActV2(QA, tools=[lookup, plain], max_iters=2)
    Patch(
        overridden,
        speculation=SpeculationConfig(streaming=False, speculate_user_tools=True),
    )
    assert set(overridden._speculator.registry.names()) == {"lookup", "plain"}
    with dspy.context(lm=_v2_lm("b")):
        pred = asyncio.run(overridden.acall(question="x"))
    assert pred.answer == "ok"
    assert calls == ["b"]


def test_react_without_speculatable_tools_does_not_wrap():
    agent = dspy.ReAct(QA, tools=[], max_iters=1)
    Patch(agent)
    controller = agent._react_speculation
    assert controller._wrapped is False
    assert "forward" not in vars(agent.react)
    controller.disable()
    Patch(agent, speculation=False)


def test_enable_react_speculation_replaces_existing_and_missing_tool():
    @tool(speculative=True)
    def lookup(q: str) -> str:
        return q

    agent = dspy.ReAct(QA, tools=[lookup])
    tools = {
        "lookup": SpecTool(lookup, name="lookup"),
        "ghost": SpecTool(lookup, name="ghost"),
    }
    config = SpeculationConfig(streaming=False)
    rs.enable_react_speculation(agent, tools=tools, config=config)
    assert "lookup" in agent.tools
    assert "ghost" not in agent.tools
    first = agent._react_speculation
    rs.enable_react_speculation(agent, tools=tools, config=config)
    assert agent._react_speculation is not first
    rs.disable_react_speculation(agent)
    rs.disable_react_speculation(agent)
    assert "_react_speculation" not in vars(agent)


def test_react_streaming_text_tool_calls_and_native_tool_calls(monkeypatch):
    def run(use_native: bool):
        calls: list[str] = []

        @tool(speculative=True)
        def lookup(q: str) -> str:
            calls.append(q)
            return f"v:{q}"

        state = {"turn": 0}

        def fake_streamify(program, stream_listeners=None, **kwargs):
            async def run_stream(**kw):
                listeners = stream_listeners or []
                if state["turn"] == 0:
                    if use_native:
                        chunks = [
                            _chunk(
                                tool_calls=[
                                    _native_call("look", '{"q":', index=0),
                                    _native_call(None, '"c"}', index=0),
                                ]
                            ),
                            _chunk(finish_reason="tool_calls"),
                        ]
                    else:
                        chunks = [
                            _chunk("[[ ## tool_calls ## ]]\n"),
                            _chunk(
                                '{"tool_calls": [{"name": "lookup", "args": {"q": "a"}}]}'
                            ),
                        ]
                    for chunk in chunks:
                        for listener in listeners:
                            listener.receive(chunk)
                    for listener in listeners:
                        listener.finalize()
                state["turn"] += 1
                yield await program.acall(**kw)

            return run_stream

        monkeypatch.setattr(dspy.streaming, "streamify", fake_streamify)
        agent = dspy.ReActV2(QA, tools=[lookup], max_iters=2)
        Patch(agent, speculation=SpeculationConfig(streaming=True))
        with dspy.context(
            lm=_v2_lm("c" if use_native else "a"), adapter=dspy.ChatAdapter()
        ):
            pred = agent(question="x")
        assert pred.answer == "ok"
        assert len(calls) == 1
        assert agent._speculator.stats()["claimed"] == 1

    run(False)
    run(True)


def test_react_async_streaming_success(monkeypatch):
    calls: list[str] = []

    @tool(speculative=True)
    def lookup(q: str) -> str:
        calls.append(q)
        return f"v:{q}"

    def fake_streamify(program, stream_listeners=None, **kwargs):
        async def run_stream(**kw):
            yield await program.acall(**kw)

        return run_stream

    monkeypatch.setattr(dspy.streaming, "streamify", fake_streamify)
    agent = dspy.ReActV2(QA, tools=[lookup], max_iters=2)
    Patch(agent, speculation=SpeculationConfig(streaming=True))

    async def main():
        with dspy.context(lm=_v2_lm("z"), adapter=dspy.ChatAdapter()):
            return await agent.acall(question="x")

    assert asyncio.run(main()).answer == "ok"
    assert calls == ["z"]
    assert agent._speculator.stats()["claimed"] == 1


def test_react_streaming_legacy_text_listener(monkeypatch):
    calls: list[str] = []

    @tool(speculative=True)
    def lookup(q: str) -> str:
        calls.append(q)
        return f"v:{q}"

    state = {"turn": 0}

    def fake_streamify(program, stream_listeners=None, **kwargs):
        async def run_stream(**kw):
            listeners = stream_listeners or []
            if state["turn"] == 0:
                chunks = [
                    _chunk("[[ ## next_tool_name ## ]]\n"),
                    _chunk("lookup\n"),
                    _chunk("[[ ## next_tool_args ## ]]\n"),
                    _chunk('{"q": "a"}\n'),
                ]
                for chunk in chunks:
                    for listener in listeners:
                        listener.receive(chunk)
                for listener in listeners:
                    listener.finalize()
            state["turn"] += 1
            yield await program.acall(**kw)

        return run_stream

    monkeypatch.setattr(dspy.streaming, "streamify", fake_streamify)
    agent = dspy.ReAct(QA, tools=[lookup], max_iters=2)
    Patch(agent, speculation=SpeculationConfig(streaming=True))
    with dspy.context(lm=_legacy_lm(), adapter=dspy.ChatAdapter()):
        pred = agent(question="x")
    assert pred.answer == "ok"
    assert calls == ["a"]
    assert agent._speculator.stats()["claimed"] == 1


def test_react_streaming_fallback_and_parse_errors(monkeypatch):
    @tool(speculative=True)
    def lookup(q: str) -> str:
        return q

    def failing_streamify(*args: Any, **kwargs: Any):
        async def run_stream(**kw: Any):
            if False:
                yield None
            raise ValueError("stream unavailable")

        return run_stream

    monkeypatch.setattr(dspy.streaming, "streamify", failing_streamify)
    agent = dspy.ReAct(QA, tools=[lookup], max_iters=2)
    Patch(agent, speculation=SpeculationConfig(streaming=True))
    with dspy.context(lm=_legacy_lm()):
        pred = agent(question="x")
    assert pred.answer == "ok"

    async def run_async():
        async_agent = dspy.ReActV2(QA, tools=[lookup], max_iters=2)
        Patch(async_agent, speculation=SpeculationConfig(streaming=True))
        with dspy.context(lm=_v2_lm()):
            return await async_agent.acall(question="x")

    assert asyncio.run(run_async()).answer == "ok"

    def parse_streamify(*args: Any, **kwargs: Any):
        async def run_stream(**kw: Any):
            if False:
                yield None
            raise BaseExceptionGroup("x", [_parse_error()])

        return run_stream

    monkeypatch.setattr(dspy.streaming, "streamify", parse_streamify)
    bad = dspy.ReAct(QA, tools=[lookup], max_iters=2)
    Patch(bad, speculation=SpeculationConfig(streaming=True))
    with dspy.context(lm=_legacy_lm()), pytest.raises(AdapterParseError):
        bad(question="x")

    async def run_bad_async():
        bad_async = dspy.ReActV2(QA, tools=[lookup], max_iters=2)
        Patch(bad_async, speculation=SpeculationConfig(streaming=True))
        with dspy.context(lm=_v2_lm()):
            await bad_async.acall(question="x")

    with pytest.raises(AdapterParseError):
        asyncio.run(run_bad_async())


def test_react_streaming_running_loop_branch(monkeypatch):
    @tool(speculative=True)
    def lookup(q: str) -> str:
        return q

    def fake_streamify(program, stream_listeners=None, **kwargs):
        async def run_stream(**kw):
            yield await program.acall(**kw)

        return run_stream

    monkeypatch.setattr(dspy.streaming, "streamify", fake_streamify)
    agent = dspy.ReAct(QA, tools=[lookup], max_iters=2)
    Patch(agent, speculation=SpeculationConfig(streaming=True))

    async def main():
        with dspy.context(lm=_legacy_lm()):
            return agent(question="x")

    pred = asyncio.run(main())
    assert pred.answer == "ok"


def test_tool_calls_text_parser_branches():
    emitted: list[tuple[str, dict[str, Any]]] = []
    parser = rs._ToolCallsTextParser(lambda n, a: emitted.append((n, a)))
    parser.feed("")
    parser.feed("no key")
    parser.feed('{"tool_calls"')
    parser.feed(": [")
    parser.feed('{"name":"a","args":{"x":1}},')
    parser.feed(
        json.dumps({"function": {"name": "b", "arguments": json.dumps({"y": 2})}}) + ","
    )
    parser.feed('{"function":{"name":"bad","arguments":"not-json"}},')
    parser.feed('{"name":"list","args":"[]"},')
    parser.feed('{"name":"tup","args":[1]},')
    parser.feed('{"name":"argtop","arguments":"{\\"k\\":1}"},')
    parser.feed('{"name":"none"},')
    parser.feed('null,{"name":"empty","args":{"z":3}}]')
    parser.feed("ignored")
    assert emitted == [
        ("a", {"x": 1}),
        ("b", {"y": 2}),
        ("bad", {}),
        ("list", {}),
        ("tup", {}),
        ("argtop", {"k": 1}),
        ("none", {}),
        ("empty", {"z": 3}),
    ]

    partial = rs._ToolCallsTextParser(lambda n, a: emitted.append((n, a)))
    partial.feed('{"tool_calls": [{"name":')
    partial.feed('"p","args":{}}]}')
    assert emitted[-1] == ("p", {})


def test_tool_calls_listener_native_and_text_paths():
    class MyChat(dspy.ChatAdapter):
        pass

    agent = dspy.ReActV2(QA, tools=[])
    state = rs._TurnState(
        cast(Any, SimpleNamespace(spec=SimpleNamespace(dispatch=lambda *a, **k: None)))
    )
    with dspy.context(adapter=None):
        rs._ToolCallsListener(cast(Any, SimpleNamespace()), state, agent.react)
    with dspy.context(adapter=dspy.ChatAdapter()):
        rs._ToolCallsListener(cast(Any, SimpleNamespace()), state, agent.react)
    with dspy.context(adapter=MyChat()):
        listener = rs._ToolCallsListener(
            cast(Any, SimpleNamespace()), state, agent.react
        )
        assert "MyChat" in listener.adapter_identifiers

    emitted: list[tuple[str, dict[str, Any]]] = []

    class State:
        def dispatch_stream(self, name: str, args: dict[str, Any]) -> None:
            emitted.append((name, dict(args)))

    listener = rs._ToolCallsListener(
        cast(Any, SimpleNamespace()), cast(Any, State()), agent.react
    )
    assert listener._handle_native(_chunk()) is False
    assert listener._handle_native(SimpleNamespace(choices=[])) is False
    assert listener._handle_native(_chunk(content=None)) is False
    listener.receive(_chunk(content=None))
    listener.receive(
        {
            "choices": [
                {
                    "delta": {
                        "tool_calls": [
                            {
                                "index": 0,
                                "function": {
                                    "name": "look",
                                    "arguments": {"q": "dict"},
                                },
                            },
                            {"index": 1, "name": "plain", "args": "{}"},
                        ]
                    },
                    "finish_reason": "tool_calls",
                }
            ]
        }
    )
    listener.receive(_chunk(tool_calls=[_native_call("frag", '{"q":', index=3)]))
    listener.receive(_chunk(tool_calls=[_native_call("frag", None, index=3)]))
    listener.receive(_chunk(tool_calls=[_native_call("ment", "1}", index=3)]))
    listener.receive(_chunk(tool_calls=[_native_call("look", "bad", index=4)]))
    listener.receive(_chunk(tool_calls=[_native_call("look", "[]", index=4)]))
    listener.receive(_chunk(tool_calls=[_native_call("listargs", "[]", index=5)]))
    listener.receive(
        _chunk(
            tool_calls=[_native_call("noargs", "", index=2)],
            finish_reason="tool_calls",
        )
    )
    listener.receive(
        _chunk(
            tool_calls=[_native_call("noargs", "", index=2)],
            finish_reason="tool_calls",
        )
    )
    assert ("look", {"q": "dict"}) in emitted
    assert ("plain", {}) in emitted
    assert ("fragment", {"q": 1}) in emitted
    assert ("noargs", {}) in emitted


def test_legacy_feed_and_listener_and_prediction_helpers():
    emitted: list[tuple[str, dict[str, Any]]] = []
    controller = SimpleNamespace(
        spec=SimpleNamespace(
            dispatch=lambda name, args, kwargs, source="react": (
                emitted.append((name, dict(kwargs))),
                object(),
            )[1]
        )
    )
    bad_state = rs._TurnState(cast(Any, controller))
    bad_state.feed_legacy("other", "x")
    bad_state.feed_legacy("next_tool_name", "  ")
    bad_state.feed_legacy("next_tool_name", "   lookup")
    bad_state.feed_legacy("next_tool_args", "{bad")
    bad_state2 = rs._TurnState(cast(Any, controller))
    bad_state2.feed_legacy("next_tool_name", "lookup")
    bad_state2.feed_legacy("next_tool_args", "[]")
    assert emitted == []

    state = rs._TurnState(cast(Any, controller))
    state.feed_legacy("next_tool_name", '"lookup"')
    state.feed_legacy("next_tool_args", '{"q":"a"}')
    state.feed_legacy("next_tool_args", '{"q":"b"}')
    assert emitted == [("lookup", {"q": "a"})]

    agent = dspy.ReActV2(QA, tools=[])
    state2 = rs._TurnState(
        cast(Any, SimpleNamespace(spec=SimpleNamespace(dispatch=lambda *a, **k: None)))
    )
    listener = rs._LegacyListener(
        "next_tool_name", cast(Any, controller), state2, agent.react
    )
    with dspy.context(adapter=dspy.ChatAdapter()):
        listener.receive(_chunk("[[ ## next_tool_name ## ]]\n"))
        listener.receive(_chunk("lookup\n"))
    listener.receive(_chunk(content=None))

    legacy_controller = SimpleNamespace(mode="legacy")
    assert (
        rs.ReactSpeculation._prediction_calls(
            cast(Any, legacy_controller), SimpleNamespace()
        )
        == []
    )
    assert rs.ReactSpeculation._prediction_calls(
        cast(Any, legacy_controller),
        SimpleNamespace(next_tool_name="lookup", next_tool_args={"q": "a"}),
    ) == [("lookup", {"q": "a"})]

    v2_controller = SimpleNamespace(mode="tool_calls")
    assert (
        rs.ReactSpeculation._prediction_calls(
            cast(Any, v2_controller), SimpleNamespace()
        )
        == []
    )
    assert (
        rs.ReactSpeculation._prediction_calls(
            cast(Any, v2_controller), SimpleNamespace(tool_calls={"bad": 1})
        )
        == []
    )


def test_consume_stream_and_adapter_parse_failure_helpers():
    async def run():
        pred = Prediction(answer="ok")

        async def good(**kwargs: Any):
            yield "chunk"
            yield pred
            yield "after"

        assert await rs._consume_react_stream(good, {}) is pred

        async def after_prediction_error(**kwargs: Any):
            yield pred
            raise ValueError("late")

        assert await rs._consume_react_stream(after_prediction_error, {}) is pred

        async def bad(**kwargs: Any):
            yield "chunk"
            raise ValueError("early")

        with pytest.raises(ValueError, match="early"):
            await rs._consume_react_stream(bad, {})

        async def cancelled(**kwargs: Any):
            yield "chunk"
            raise concurrent.futures.CancelledError

        with pytest.raises(concurrent.futures.CancelledError):
            await rs._consume_react_stream(cancelled, {})

        class BadStream:
            def __init__(self, gen: Any) -> None:
                self._gen = gen

            def __aiter__(self) -> Any:
                return self

            async def __anext__(self) -> Any:
                return await self._gen.__anext__()

            async def aclose(self) -> None:
                raise ValueError("close")

        async def close_fails(**kwargs: Any):
            try:
                yield pred
            finally:
                raise ValueError("close")

        def astream(**_kwargs: Any) -> Any:
            return BadStream(close_fails())

        assert await rs._consume_react_stream(astream, {}) is pred

    asyncio.run(run())
    assert isinstance(rs._adapter_parse_failure(_parse_error()), AdapterParseError)
    group = BaseExceptionGroup("x", [_parse_error()])
    assert isinstance(rs._adapter_parse_failure(group), AdapterParseError)
    assert rs._adapter_parse_failure(ValueError("x")) is None
    assert (
        rs._adapter_parse_failure(BaseExceptionGroup("x", [ValueError(), ValueError()]))
        is None
    )


def test_run_coroutine_running_loop_and_error_branches():
    async def main():
        assert rs._run_coroutine(asyncio.sleep(0, result="ok")) == "ok"

        async def boom():
            raise ValueError("boom")

        with pytest.raises(ValueError, match="boom"):
            rs._run_coroutine(boom())

    asyncio.run(main())


def test_react_mode_and_wrap_tools_missing_tool():
    assert rs._react_mode(SimpleNamespace()) == "legacy"

    @tool(speculative=True)
    def lookup(q: str) -> str:
        return q

    agent = dspy.ReAct(QA, tools=[lookup])
    controller = rs.ReactSpeculation(
        agent,
        agent.react,
        mode="legacy",
        config=SpeculationConfig(streaming=False, speculate_user_tools=True),
        tools={"lookup": lookup, "missing": lookup},
    )
    assert "lookup" in agent.tools
    controller.disable()


def test_react_construction_applies_speculation_automatically_without_patch():
    @tool(speculative=True)
    def lookup(q: str) -> str:
        return q

    react = dspy.ReAct(QA, tools=[lookup])
    assert vars(react)["_speculation_config"] == SpeculationConfig()
    assert "_react_speculation" in vars(react)
    assert react._speculator.registry.get("lookup").speculatable is True

    v2 = dspy.ReActV2(QA, tools=[lookup])
    assert vars(v2)["_speculation_config"] == SpeculationConfig()
    assert "_react_speculation" in vars(v2)
    assert v2._react_speculation.mode == "tool_calls"

    from dspy_agent_tools.patch import patch as patch_module

    patch_module._ensure_react_defaults(react)  # already applied -> no-op
    assert "finish" not in react._speculator.registry.names()


def test_install_react_defaults_is_idempotent(monkeypatch):
    from dspy_agent_tools.patch import patch as patch_module

    patch_module._install_react_defaults()
    monkeypatch.setattr(patch_module, "_REACT_DEFAULTS_INSTALLED", False)
    patch_module._install_react_defaults()
    assert patch_module._REACT_DEFAULTS_INSTALLED is True
