"""Exercise direct function metadata and the paired, simulated ReAct path."""

import inspect
import json
from typing import Any, cast

import dspy
import pytest
from dspy.utils.dummies import DummyLM

from dspy_agent_tools import Toolbox, ToolSpec, read_file, tool
from dspy_agent_tools.comparison import _paired
from dspy_agent_tools.developer import CORE, main
from dspy_agent_tools.eval import Case, ToolEval
from dspy_agent_tools.spec import original_doc

from ..helpers import react_call, react_submit


def test_direct_react_description():
    def shipment(order_id: str) -> str:
        """Look up an order by ID."""
        return order_id

    original = dspy.Tool(shipment)
    original_signature = inspect.signature(shipment)
    arguments = {"order_id": "T-1"}
    decorated = tool(
        name="track",
        summary="Track an order.",
        when="Checking delivery.",
        avoid="Billing queries.",
        aliases=["parcel"],
        examples=[arguments, "Where is my package?"],
        read_only=True,
    )(shipment)
    arguments.clear()
    assert decorated is shipment and decorated("T-2") == "T-2"
    assert inspect.signature(decorated) == original_signature
    assert original_doc(decorated, "") == original.desc
    assert dspy.Tool(decorated).args == original.args

    class Task(dspy.Signature):
        task: str = dspy.InputField()
        answer: str = dspy.OutputField()

    agent: Any = dspy.ReAct(Task, tools=[decorated])
    rendered = agent.tools["track"].desc
    assert (
        rendered
        == """Track an order.
Look up an order by ID.
Use when: Checking delivery.
Avoid: Billing queries.
Also known as: parcel
Examples:
- {"order_id": "T-1"}
- Where is my package?
Effects: read-only"""
    )
    prompt = dspy.XMLAdapter().format(
        agent.react.signature,
        [],
        {
            "task": "x",
            "history": dspy.History(messages=[]),
            "tools": list(agent.tools.values()),
            "turn_budget": "Turn 1 of 2",
        },
    )
    text = "\n".join(str(message.text) for message in prompt.messages).replace(
        '\\"', '"'
    )
    assert " ".join(rendered.split()) in " ".join(text.split())
    assert Toolbox([shipment]).search("parcel")[0].description == rendered
    assert (
        tool(summary="Revised")(shipment).__doc__ == "Revised\nLook up an order by ID."
    )


def test_example_validation():
    for examples in ([None], ["  "], [{"x": float("nan")}]):
        with pytest.raises(ValueError):
            ToolSpec(examples=cast(Any, examples))
    with pytest.raises(TypeError):
        tool(examples=[{"wrong": 3}])(lambda x: x)
    with pytest.raises(TypeError):
        tool(examples=[{}])(lambda x: x)


def test_core_schema_examples():
    from jsonschema import Draft202012Validator

    for entry in Toolbox(CORE).entries:
        assert "Use when:" in entry.description
        for example in entry.spec.examples:
            assert Draft202012Validator(entry.schema).is_valid(example)


def test_coding_fixtures():
    evaluation = ToolEval(CORE, "coding")
    assert len({c.query for c in evaluation.cases}) == 100
    assert len(evaluation.discovery()["cases"]) == 90
    with pytest.raises(ValueError, match="live"):
        evaluation.run(lambda **_: pytest.fail("unsafe"))
    with pytest.raises(ValueError, match="positive"):
        evaluation.compare(lm=None, runs=0)
    with pytest.raises(ValueError, match="outside"):
        ToolEval([read_file], "coding").compare(lm=None)


def _script(name="read_file", path="abc", answer="hello"):
    steps = [react_submit(answer=answer)]
    if name:
        steps.insert(0, react_call(name, {"path": path}))
    return steps


def test_compare_react_preserves_description_pair_and_never_calls_tool():
    @tool(aliases=["parcel"])
    def lookup(path: str) -> str:
        """Read a record."""
        pytest.fail("The runner must not call a live tool")

    lm = DummyLM(_script("lookup") * 4)
    result = ToolEval(
        [lookup], [Case("find abc", ("lookup",), fixture=("abc", "hello"))]
    ).compare(lm=lm, runs=2)
    assert result["raw"]["selection"] == result["spec"]["completion"] == 1
    assert len(result["pairs"]) == 2
    assert result["paired"]["selection"]["ci95"] is None
    prompts = [str(row["messages"]) for row in lm.history]
    assert any("Also known as: parcel" in text for text in prompts)
    assert any(
        "Read a record." in text and "Also known as: parcel" not in text
        for text in prompts
    )


def test_compare_simulator_and_no_tool():
    case = Case("Read abc", ("read_file",), lambda p: p.answer == "hello")
    simulated = []

    def simulate(name, arguments):
        simulated.append((name, arguments))
        return "hello"

    results = ToolEval([read_file], [case]).compare(
        lm=DummyLM(_script() * 2), simulate=simulate
    )
    assert simulated == [("read_file", {"path": "abc"})] * 2
    assert results["spec"]["completion"] == 1
    case = Case("say hello", (), fixture=("", "hello"))
    results = ToolEval([read_file], [case]).compare(lm=DummyLM(_script("") * 2))
    assert results["raw"]["unnecessary_call_rate"] == 0
    assert results["spec"]["completion"] == 1
    assert results["paired"]["selection"] is None
    case = Case("Read abc", ("read_file",), fixture=("abc", "hello"))
    results = ToolEval([read_file], [case]).compare(
        lm=DummyLM(_script(path="other") * 2)
    )
    assert results["spec"]["completion"] == 0
    assert results["spec"]["recovery"] == 0
    case = Case("Read abc", ("read_file",))
    results = ToolEval([read_file], [case]).compare(lm=DummyLM(_script() * 2))
    assert results["paired"]["completion"] is None


def test_paired_statistics():
    pairs = []
    for query, raw, spec in [
        ("one", 0, 1),
        ("one", 1, 0),
        ("two", 0, 1),
        ("two", 0, 1),
    ]:
        pairs.append(
            {
                "raw": {"query": query, "expected": ["foo"], "selected": raw},
                "spec": {"selected": spec},
            }
        )
    assert _paired(pairs, "selected", 5) == {
        "delta": 0.5,
        "ci95": [0.0, 1.0],
        "prompts": 2,
        "wins": 3,
        "losses": 1,
    }


def test_cli_compare(monkeypatch, capsys):
    from dspy_agent_tools import developer

    calls = []

    def model(name, **kwargs):
        calls.append((name, kwargs))
        return DummyLM(_script() * 2)

    monkeypatch.setattr(dspy, "LM", model)
    monkeypatch.setattr(developer, "CORE", [read_file])
    monkeypatch.setitem(
        developer._DATASETS, "tiny", (Case("Read abc", ("read_file",)),)
    )
    monkeypatch.delenv("DAT_API_KEY", raising=False)
    assert (
        main(
            [
                "eval",
                "compare",
                "--dataset",
                "tiny",
                "--model",
                "local",
                "--limit",
                "1",
                "--api-base",
                "http://localhost:8080/v1",
            ]
        )
        == 0
    )
    report = json.loads(capsys.readouterr().out)
    assert "pairs" not in report and report["raw"]["selection"] == 1
    assert calls[0][1]["cache"] is False and calls[0][1]["api_key"] == "local"
