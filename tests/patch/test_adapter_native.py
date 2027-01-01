"""Tests for gating native tool-call mode by LM capability."""

from __future__ import annotations

import asyncio
from typing import Any, cast

import dspy
from dspy.adapters.base import Adapter
from dspy.adapters.types.tool import ToolCalls
from dspy.utils.dummies import DummyLM

from dspy_agent_tools.patch import adapter_native as compat


class FakeLM:
    def __init__(self, supported: bool) -> None:
        self.supports_function_calling = supported


class RawLM(DummyLM):
    def __init__(self, text: str) -> None:
        super().__init__([{}])
        self._text = text

    def _format_answer_fields(self, field_names_and_values: Any) -> Any:
        del field_names_and_values
        return self._text


def test_gate_downgrades_only_when_lm_lacks_native_function_calling():
    adapter = dspy.XMLAdapter(use_native_function_calling=True)
    gated = compat._gated_adapter(adapter, FakeLM(False), {})
    assert gated is not adapter
    assert gated.use_native_function_calling is False
    assert adapter.use_native_function_calling is True

    assert compat._gated_adapter(adapter, FakeLM(True), {}) is adapter
    assert compat._gated_adapter(adapter, None, {}) is adapter
    assert compat._gated_adapter(adapter, FakeLM(False), None) is adapter

    tool_signature = cast(Any, dspy.Signature)("question -> tool_calls: ToolCalls")
    plain_signature = cast(Any, dspy.Signature)("question -> answer: str")
    assert (
        compat._gated_adapter(adapter, FakeLM(False), {}, tool_signature) is not adapter
    )
    assert compat._gated_adapter(adapter, FakeLM(False), {}, plain_signature) is adapter

    text_adapter = dspy.XMLAdapter(use_native_function_calling=False)
    assert compat._gated_adapter(text_adapter, FakeLM(False), {}) is text_adapter


def test_history_uses_text_protocol_when_lm_lacks_native_function_calling():
    class HistorySignature(dspy.Signature):
        question: str = dspy.InputField()
        history: dspy.History = dspy.InputField()
        tool_calls: ToolCalls = dspy.OutputField()

    tool_calls = ToolCalls.model_validate(
        {
            "tool_calls": [{"id": "call_0_0", "name": "lookup", "args": {"q": "a"}}],
            "tool_call_results": {
                "tool_call_results": [
                    {
                        "call_id": "call_0_0",
                        "name": "lookup",
                        "value": "v:a",
                        "is_error": False,
                    }
                ]
            },
        }
    )
    history = dspy.History(messages=[{"question": "q0", "tool_calls": tool_calls}])
    lm = RawLM(
        '<tool_calls>\n{"tool_calls":[{"name":"lookup","args":{"q":"a"}}]}\n'
        "</tool_calls>"
    )
    adapter = dspy.XMLAdapter(use_native_function_calling=True)
    with dspy.context(lm=lm, adapter=adapter):
        dspy.Predict(HistorySignature)(question="q1", history=history)

    assert lm.supports_function_calling is False
    messages = lm.history[0]["messages"]
    assert all(isinstance(message.get("content"), str) for message in messages)
    assert any(
        message["role"] == "assistant" and "<tool_calls>" in message["content"]
        for message in messages
    )
    assert any(
        message["role"] == "user" and "<tool_call_results>" in message["content"]
        for message in messages
    )
    assert not any("tool_calls" in message for message in messages)
    assert not any(message["role"] == "tool" for message in messages)


def test_async_call_through_gated_adapter():
    async def run() -> None:
        lm = RawLM(
            '<tool_calls>\n{"tool_calls":[{"name":"lookup","args":{"q":"a"}}]}\n'
            "</tool_calls>"
        )
        signature = cast(Any, dspy.Signature)("question -> tool_calls: ToolCalls")
        with dspy.context(
            lm=lm, adapter=dspy.XMLAdapter(use_native_function_calling=True)
        ):
            pred = await dspy.Predict(signature).acall(question="q")
        assert [call.name for call in pred.tool_calls.tool_calls] == ["lookup"]

    asyncio.run(run())


def test_install_is_idempotent(monkeypatch):
    monkeypatch.setattr(compat, "_INSTALLED", False)
    originals = (Adapter.__call__, Adapter.acall)
    compat.install_adapter_native_compat()
    assert compat._INSTALLED is True
    assert (Adapter.__call__, Adapter.acall) == originals


def test_install_can_be_called_twice(monkeypatch):
    monkeypatch.setattr(compat, "_INSTALLED", False)
    compat.install_adapter_native_compat()
    compat.install_adapter_native_compat()
    assert compat._INSTALLED is True
