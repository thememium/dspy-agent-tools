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


def test_xml_adapter_parses_trailing_prose_after_closing_tag():
    signature = cast(Any, dspy.Signature)("question -> tool_calls: ToolCalls")
    completion = (
        "<tool_calls>\n"
        '{"tool_calls":[{"name":"web_search","args":{"query":"trailing"}}]}\n'
        "</tool_calls> stray tokens\n*End of turn*\n"
    )
    result = XMLAdapter().parse(signature, completion)
    calls = result["tool_calls"].tool_calls
    assert [(call.name, call.args["query"]) for call in calls] == [
        ("web_search", "trailing")
    ]


def test_xml_adapter_keeps_first_block_before_malformed_duplicates():
    signature = cast(Any, dspy.Signature)("question -> tool_calls: ToolCalls")
    completion = (
        "<tool_calls>\n"
        '{"tool_calls":[{"name":"web_search","args":{"query":"first"}}]}\n'
        "</tool_calls>\n\n"
        "<tool_calls>\n"
        '{"tool_calls":[{"name":"submit","args":{"answer":"mentions '
        '</tool_calls> inside"}}]}\n'
        "</tool_calls>\n\n"
        "trailing commentary"
    )
    result = XMLAdapter().parse(signature, completion)
    calls = result["tool_calls"].tool_calls
    assert [(call.name, call.args["query"]) for call in calls] == [
        ("web_search", "first")
    ]


def test_xml_adapter_parses_json_payload_with_embedded_closing_tag():
    signature = cast(Any, dspy.Signature)("question -> tool_calls: ToolCalls")
    completion = (
        "<tool_calls>\n"
        '{"tool_calls":[{"name":"submit","args":{"answer":"literal '
        '</tool_calls> text"}}]}\n'
        "</tool_calls>"
    )
    result = XMLAdapter().parse(signature, completion)
    calls = result["tool_calls"].tool_calls
    assert len(calls) == 1
    assert calls[0].name == "submit"
    assert calls[0].args == {"answer": "literal </tool_calls> text"}


def test_xml_adapter_parses_empty_reasoning_block():
    signature = _react_signature()
    completion = (
        "<next_thought>\n\n</next_thought>\n\n"
        "<tool_calls>\n"
        '{"tool_calls":[{"name":"web_search","args":{"query":"empty thought"}}]}\n'
        "</tool_calls>"
    )
    result = XMLAdapter().parse(signature, completion)
    assert str(result["next_thought"]) == ""
    assert [call.name for call in result["tool_calls"].tool_calls] == ["web_search"]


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


def test_optional_list_output_field_is_not_treated_as_scalar():

    signature = cast(Any, dspy.Signature)("question -> tags: Optional[list[str]]")
    assert compat._non_list_output_fields(signature) == []


def test_json_field_block_falls_back_when_payload_is_not_json():
    completion = "<tool_calls>\n{not json\n</tool_calls>"
    block = compat._first_field_block(
        completion, "tool_calls", json_field=True, reasoning_field=False
    )
    assert block is not None
    assert block[2] == completion
    assert (
        compat._first_field_block(
            "<tool_calls>\n{not json",
            "tool_calls",
            json_field=True,
            reasoning_field=False,
        )
        is None
    )


def test_keep_first_field_blocks_skips_overlapping_blocks():
    completion = "<outer><inner>x</inner></outer>"
    repaired = compat._keep_first_field_blocks(completion, ["outer", "inner"])
    assert repaired is None


def test_load_json_payload_handles_fences_and_repair():
    assert compat._load_json_payload('```json\n{"name":"a"}\n```') == {"name": "a"}
    assert compat._load_json_payload('```\n[{"name":"a","args":{}}]\n```') == [
        {"name": "a", "args": {}}
    ]
    assert compat._load_json_payload('{"name": "a", "args": {') is not None


def test_load_json_payload_returns_none_when_repair_unavailable(monkeypatch):
    import sys

    monkeypatch.setitem(sys.modules, "json_repair", None)
    assert compat._load_json_payload('{"name": "a", "args": {') is None
    assert compat._load_json_payload("not json") is None


def test_normalize_tool_calls_rejects_invalid_shapes():
    assert compat._normalize_tool_calls("x") is None
    assert compat._normalize_tool_calls(42) is None
    assert compat._normalize_tool_calls([]) is None
    assert compat._normalize_tool_calls({"tool_calls": []}) is None
    assert compat._normalize_tool_calls({"tool_calls": "bad"}) is None
    assert compat._normalize_tool_calls({"args": {}}) is None
    assert compat._normalize_tool_calls([{"args": {}}]) is None
    assert compat._normalize_tool_calls({"name": "x", "args": "not json"}) is None
    assert compat._normalize_tool_calls({"name": "x", "args": "[1]"}) is None
    assert compat._normalize_tool_calls({"name": "x", "args": 5}) is None


def test_normalize_tool_calls_defaults_and_decodes_args():
    assert compat._normalize_tool_calls({"name": "x"}) == [{"name": "x", "args": {}}]
    assert compat._normalize_tool_calls(
        {"name": "x", "args": '{"a": 1}', "id": "1"}
    ) == [{"id": "1", "name": "x", "args": {"a": 1}}]


def test_recover_tool_calls_parses_extra_output_fields():
    from dspy.adapters.utils import apply_output_field_defaults, parse_value

    signature = _react_signature()
    completion = (
        '{"next_thought":"plan","tool_calls":[{"name":"web_search","args":{}}]}'
    )
    recovered = compat._recover_tool_calls(
        signature,
        completion,
        ToolCalls,
        Reasoning,
        parse_value,
        apply_output_field_defaults,
    )
    assert recovered is not None
    assert str(recovered["next_thought"]) == "plan"
    assert [call.name for call in recovered["tool_calls"].tool_calls] == ["web_search"]


def test_recover_tool_calls_returns_none_on_parse_error_and_missing_fields():
    from dspy.adapters.utils import apply_output_field_defaults, parse_value

    completion = '{"tool_calls":[{"name":"x","args":{}}]}'
    signature = cast(Any, dspy.Signature)("question -> tool_calls: ToolCalls")

    def boom(*_args: Any) -> Any:
        raise ValueError("bad")

    assert (
        compat._recover_tool_calls(
            signature,
            completion,
            ToolCalls,
            Reasoning,
            boom,
            apply_output_field_defaults,
        )
        is None
    )
    missing = cast(Any, dspy.Signature)("question -> count: int, tool_calls: ToolCalls")
    assert (
        compat._recover_tool_calls(
            missing,
            completion,
            ToolCalls,
            Reasoning,
            parse_value,
            apply_output_field_defaults,
        )
        is None
    )


def test_xml_parse_recovers_from_repaired_candidate(monkeypatch):
    def original(*_args: Any) -> Any:
        raise AdapterParseError("adapter", _args[1], "resp")

    values = {"ok": True}
    calls = iter([None, values])
    monkeypatch.setattr(compat, "_recover_tool_calls", lambda *_args: next(calls))
    wrapped = compat._wrap_parse(
        original,
        AdapterParseError,
        is_xml=True,
        tool_calls_type=ToolCalls,
        reasoning_type=Reasoning,
        parse_value=None,
        apply_defaults=None,
    )
    signature = _react_signature()
    assert wrapped(None, signature, "<next_thought>x</next_thought> junk") == values


def test_install_can_be_called_twice(monkeypatch):
    monkeypatch.setattr(compat, "_INSTALLED", False)
    compat.install_adapter_parse_compat()
    compat.install_adapter_parse_compat()
    assert compat._INSTALLED is True


def test_tool_calls_field_detection_and_missing_field():
    from dspy.adapters.utils import apply_output_field_defaults, parse_value

    plain = cast(Any, dspy.Signature)("question -> answer: str")
    assert compat._tool_calls_field_name(plain, ToolCalls) is None
    assert (
        compat._recover_tool_calls(
            plain,
            '{"answer":"x"}',
            ToolCalls,
            Reasoning,
            parse_value,
            apply_output_field_defaults,
        )
        is None
    )


@pytest.mark.parametrize("adapter_cls", [JSONAdapter, ChatAdapter])
def test_non_xml_unrecoverable_response_raises(adapter_cls):
    with pytest.raises(AdapterParseError):
        adapter_cls().parse(_react_signature(), '{"answer": "not a tool call"}')
