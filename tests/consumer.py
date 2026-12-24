"""Run against the wheel in a DSPy project, without provider keys."""

import asyncio
from collections.abc import Callable
from importlib.resources import files
from typing import Any, assert_type

import dspy
from dspy.utils.dummies import DummyLM

from dspy_agent_tools import aio, read_file
from dspy_agent_tools.eval import Case, ToolEval


class Question(dspy.Signature):
    task: str = dspy.InputField()
    answer: str = dspy.OutputField()


async def check_async():
    text, snapshot = assert_type(await aio.read_file(__file__), tuple[str, str])
    assert text and snapshot
    assert "ok" in assert_type(await aio.bash_exec("echo ok"), str)


if __name__ == "__main__":
    assert files("dspy_agent_tools").joinpath("py.typed").is_file()
    assert assert_type(read_file(__file__), tuple[str, str])[0]
    asyncio.run(check_async())
    tools: list[Callable[..., Any]] = [read_file]
    agent = dspy.ReAct(Question, tools=tools, max_iters=2)
    if "submit" in agent.tools:
        answers = [
            {
                "next_thought": "read",
                "tool_calls": [{"name": "read_file", "args": {"path": __file__}}],
            },
            {
                "next_thought": "done",
                "tool_calls": [{"name": "submit", "args": {"answer": "ok"}}],
            },
        ]
    else:
        answers = [
            {
                "next_thought": "read",
                "next_tool_name": "read_file",
                "next_tool_args": {"path": __file__},
            },
            {
                "next_thought": "done",
                "next_tool_name": "finish",
                "next_tool_args": {},
            },
            {"reasoning": "read the file", "answer": "ok"},
        ]
    adapter = dspy.JSONAdapter()
    with dspy.context(lm=DummyLM(answers, adapter=adapter), adapter=adapter):

        def grade(result):
            if hasattr(result, "trajectory"):
                data = result.trajectory["observation_0"]
            else:
                data = (
                    result.history.messages[0]["tool_calls"]
                    .tool_call_results.tool_call_results[0]
                    .value
                )
            return result.answer == "ok" and "check_async" in data[0]

        case = Case("Read the consumer test.", ("read_file",), grade)
        report = ToolEval(tools, [case]).run(agent)
        assert (
            report["completion"]
            == report["selection"]
            == report["argument_validity"]
            == 1
        )
