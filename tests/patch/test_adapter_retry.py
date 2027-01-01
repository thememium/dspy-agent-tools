"""Tests for empty-response retry in DSPy adapters."""

from __future__ import annotations

import asyncio
from typing import Any, cast

import dspy
from dspy.adapters.types.tool import ToolCalls
from dspy.utils.dummies import DummyLM
from dspy.utils.exceptions import AdapterParseError

from dspy_agent_tools.patch import adapter_retry as compat

VALID = (
    '<tool_calls>\n{"tool_calls":[{"name":"lookup","args":{"q":"a"}}]}\n</tool_calls>'
)


class RawLM(DummyLM):
    def __init__(self, responses: list[str]) -> None:
        super().__init__([{} for _ in responses])
        self._responses = iter(responses)
        self.calls = 0

    def _format_answer_fields(self, field_names_and_values: Any) -> Any:
        self.calls += 1
        return next(self._responses)


def _signature() -> Any:
    return cast(Any, dspy.Signature)("question -> tool_calls: ToolCalls")


def _adapter() -> Any:
    return dspy.XMLAdapter(use_json_adapter_fallback=False)


def test_retries_once_on_empty_response():
    lm = RawLM(["", VALID])
    signature = _signature()
    assert signature.output_fields["tool_calls"].annotation is ToolCalls
    with dspy.context(lm=lm, adapter=_adapter()):
        pred = dspy.Predict(signature)(question="q")
    assert lm.calls == 2
    assert [call.name for call in pred.tool_calls.tool_calls] == ["lookup"]


def test_async_retries_once_on_empty_response():
    async def run() -> None:
        lm = RawLM(["", VALID])
        with dspy.context(lm=lm, adapter=_adapter()):
            pred = await dspy.Predict(_signature()).acall(question="q")
        assert lm.calls == 2
        assert [call.name for call in pred.tool_calls.tool_calls] == ["lookup"]

    asyncio.run(run())


def test_stops_after_one_empty_response_retry():
    lm = RawLM(["", ""])
    with dspy.context(lm=lm, adapter=_adapter()):
        try:
            dspy.Predict(_signature())(question="q")
        except AdapterParseError as exc:
            assert "empty or null response" in str(exc)
        else:
            raise AssertionError("expected AdapterParseError")
    assert lm.calls == 2


def test_does_not_retry_non_empty_parse_failure():
    lm = RawLM(["not a tool calls field"])
    with dspy.context(lm=lm, adapter=_adapter()):
        try:
            dspy.Predict(_signature())(question="q")
        except AdapterParseError as exc:
            assert "empty or null response" not in str(exc)
        else:
            raise AssertionError("expected AdapterParseError")
    assert lm.calls == 1


def test_install_is_idempotent(monkeypatch):
    monkeypatch.setattr(compat, "_INSTALLED", False)
    original = dspy.adapters.base.Adapter.__call__
    compat.install_adapter_empty_response_retry()
    assert compat._INSTALLED is True
    assert dspy.adapters.base.Adapter.__call__ is original


def test_install_can_be_called_twice(monkeypatch):
    monkeypatch.setattr(compat, "_INSTALLED", False)
    compat.install_adapter_empty_response_retry()
    compat.install_adapter_empty_response_retry()
    assert compat._INSTALLED is True


def test_async_failure_is_raised_after_retries():
    async def run() -> None:
        lm = RawLM(["", ""])
        with dspy.context(lm=lm, adapter=_adapter()):
            try:
                await dspy.Predict(_signature()).acall(question="q")
            except AdapterParseError as exc:
                assert "empty or null response" in str(exc)
            else:
                raise AssertionError("expected AdapterParseError")
        assert lm.calls == 2

    asyncio.run(run())


def test_async_does_not_retry_non_empty_parse_failure():
    async def run() -> None:
        lm = RawLM(["not a tool calls field"])
        with dspy.context(lm=lm, adapter=_adapter()):
            try:
                await dspy.Predict(_signature()).acall(question="q")
            except AdapterParseError as exc:
                assert "empty or null response" not in str(exc)
            else:
                raise AssertionError("expected AdapterParseError")
        assert lm.calls == 1

    asyncio.run(run())
