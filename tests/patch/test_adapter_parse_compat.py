"""Tests for recoverable LM output formats in DSPy adapters."""

from __future__ import annotations

from typing import Any, cast

import dspy
import pytest
from dspy.adapters.chat_adapter import ChatAdapter
from dspy.adapters.json_adapter import JSONAdapter
from dspy.adapters.types.reasoning import Reasoning
from dspy.adapters.types.tool import ToolCalls
from dspy.adapters.xml_adapter import XMLAdapter
from dspy.utils.exceptions import AdapterParseError

from dspy_agent_tools.patch import adapter_parse as compat

COMPLETION = """<tool_calls>
{"tool_calls":[{"name":"web_search","args":{"query":"first"}},{"name":"web_search","args":{"query":"second"}}]}
</tool_calls>

<tool_calls>
{"tool_calls":[{"name":"submit","args":{"answer":"done"}}]}
</tool_calls>"""

BARE_CALL = (
    '{"name": "web_search", '
    '"args": {"query": "tallest building in the world 2025", "max_results": 5}}'
)


def _react_signature() -> Any:
    signature = cast(Any, dspy.Signature)(
        "question -> next_thought: Reasoning, tool_calls: ToolCalls"
    )
    assert signature.output_fields["next_thought"].annotation is Reasoning
    return signature


def test_keep_first_field_blocks_drops_later_blocks():
    assert (
        compat._keep_first_field_blocks("<tool_calls>{}</tool_calls>", ["tool_calls"])
        is None
    )
    assert compat._keep_first_field_blocks("no fields", ["tool_calls"]) is None

    text = "<next_thought>plan</next_thought>\n" + COMPLETION.replace(
        "\n\n<tool_calls>",
        "\n<next_thought>later</next_thought>\n<tool_calls>",
    )
    repaired = compat._keep_first_field_blocks(text, ["next_thought", "tool_calls"])
    assert repaired is not None
    assert repaired.count("<tool_calls>") == 1
    assert repaired.count("</tool_calls>") == 1
    assert repaired.count("<next_thought>") == 1
    assert "<next_thought>plan</next_thought>" in repaired
    assert "web_search" in repaired
    assert "submit" not in repaired


def test_xml_adapter_parses_repeated_tool_calls_keeping_first():
    signature = cast(Any, dspy.Signature)("question -> tool_calls: ToolCalls")
    adapter = XMLAdapter()
    result = adapter.parse(signature, COMPLETION)
    calls = result["tool_calls"].tool_calls
    assert [call.name for call in calls] == ["web_search", "web_search"]
    assert [call.args["query"] for call in calls] == ["first", "second"]


@pytest.mark.parametrize("adapter_cls", [XMLAdapter, JSONAdapter, ChatAdapter])
@pytest.mark.parametrize(
    "completion",
    [
        BARE_CALL,
        f'{{"tool_calls":[{BARE_CALL}]}}',
        f"[{BARE_CALL}]",
    ],
)
def test_bare_tool_call_json_is_recovered(adapter_cls, completion):
    signature = _react_signature()
    result = adapter_cls().parse(signature, completion)
    assert str(result["next_thought"]) == ""
    calls = result["tool_calls"].tool_calls
    assert len(calls) == 1
    assert calls[0].name == "web_search"
    assert calls[0].args == {
        "query": "tallest building in the world 2025",
        "max_results": 5,
    }


def test_unrecoverable_tool_calls_response_still_raises():
    signature = _react_signature()
    with pytest.raises(AdapterParseError):
        XMLAdapter().parse(signature, '{"answer": "not a tool call"}')


def test_non_list_output_field_detection():
    tool_signature = cast(Any, dspy.Signature)("question -> tool_calls: ToolCalls")
    plain_signature = cast(Any, dspy.Signature)("question -> answer: str")
    list_signature = cast(Any, dspy.Signature)("question -> tags: list[str]")
    assert tool_signature.output_fields["tool_calls"].annotation is ToolCalls
    assert compat._non_list_output_fields(tool_signature) == ["tool_calls"]
    assert compat._non_list_output_fields(plain_signature) == ["answer"]
    assert compat._non_list_output_fields(list_signature) == []
    assert compat._non_list_output_fields(object()) == []


def test_install_is_idempotent(monkeypatch):
    monkeypatch.setattr(compat, "_INSTALLED", False)
    originals = (ChatAdapter.parse, JSONAdapter.parse, XMLAdapter.parse)
    compat.install_adapter_parse_compat()
    assert compat._INSTALLED is True
    assert (ChatAdapter.parse, JSONAdapter.parse, XMLAdapter.parse) == originals
