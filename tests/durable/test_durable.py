"""Behavioural tests for Durable, Human, Run, and worker tools."""

from __future__ import annotations

import asyncio
import inspect
import json
import pickle
import shutil
from datetime import UTC, datetime
from typing import Any

import dspy
import pytest
from dbos import DBOS

from dspy_agent_tools import (
    ApprovalRequest,
    Durable,
    DurableFunction,
    EventType,
    Human,
    Patch,
    QuestionRequest,
    Run,
    Toolbox,
    Worker,
    tool,
)
from dspy_agent_tools.durable import human as human_module
from dspy_agent_tools.durable.exceptions import (
    AgentExecutionError,
    DurableError,
    HumanInputRequired,
)

from .conftest import unique_name


def _dbos_api(name: str) -> Any:
    return getattr(Durable, name)


from .helpers import KeyedLM, wait_for_pending


def _react(signature: str, tools: list[object]) -> Any:
    # DSPy's runtime accepts signature strings; its annotation only advertises
    # Signature classes.
    return dspy.ReAct(signature, tools=tools)  # ty: ignore[invalid-argument-type]


def _durable_object_counter() -> Any:
    if not hasattr(DBOS, "durable_object"):
        pytest.skip("DBOS durable objects require DBOS 3.8+")
    from dbos import DurableObject

    object_name = unique_name("counter")

    @DBOS.durable_object(object_name)
    class Counter(DurableObject):
        @DBOS.workflow()
        def bump(self, by: int = 1) -> int:
            """Increment the durable counter."""
            count = self.state.get("count", 0) + by
            self.state.set("count", count)
            return count

    return Counter


BUMP_ANSWERS = {
    "[[ ## answer ## ]]": {"reasoning": "done", "answer": "done"},
    "observation_0": {
        "next_thought": "done",
        "next_tool_name": "finish",
        "next_tool_args": {},
    },
    "next_tool_name": {
        "next_thought": "bump",
        "next_tool_name": "bump",
        "next_tool_args": {"by": 2},
    },
}


REACT_ANSWERS = {
    "[[ ## answer ## ]]": {"reasoning": "looked it up", "answer": "Sunny in Paris"},
    "observation_1": {
        "next_thought": "done",
        "next_tool_name": "finish",
        "next_tool_args": {},
    },
    "observation_0": {
        "next_thought": "done",
        "next_tool_name": "finish",
        "next_tool_args": {},
    },
    "next_tool_name": {
        "next_thought": "weather",
        "next_tool_name": "get_weather",
        "next_tool_args": {"city": "Paris"},
    },
}

WRITE_ANSWERS = {
    "[[ ## answer ## ]]": {"reasoning": "wrote", "answer": "written"},
    "observation_0": {
        "next_thought": "done",
        "next_tool_name": "finish",
        "next_tool_args": {},
    },
    "next_tool_name": {
        "next_thought": "write",
        "next_tool_name": "write_file",
        "next_tool_args": {"path": "x.txt"},
    },
}

DIRECT_ANSWERS = {
    "[[ ## answer ## ]]": {"reasoning": "direct", "answer": "Sunny in Paris"},
    "next_tool_name": {
        "next_thought": "done",
        "next_tool_name": "finish",
        "next_tool_args": {},
    },
}

ASK_ANSWERS = {
    "[[ ## answer ## ]]": {"reasoning": "asked", "answer": "used develop"},
    "observation_1": {
        "next_thought": "done",
        "next_tool_name": "finish",
        "next_tool_args": {},
    },
    "observation_0": {
        "next_thought": "done",
        "next_tool_name": "finish",
        "next_tool_args": {},
    },
    "next_tool_name": {
        "next_thought": "ask",
        "next_tool_name": "ask_human",
        "next_tool_args": {
            "question": "Which branch?",
            "choices": ["main", "develop"],
        },
    },
}


def test_tool_wrapper_preserves_metadata_and_runs_outside_workflow():
    def add(a: int, b: int) -> int:
        """Add two numbers."""
        return a + b

    wrapped = Durable.tool(add)
    assert wrapped.__name__ == "add"
    assert wrapped.__doc__ == "Add two numbers."
    assert list(inspect.signature(wrapped).parameters) == ["a", "b"]
    assert wrapped(2, 3) == 5


def test_async_tool_outside_workflow():
    async def double(value: int) -> int:
        return value * 2

    wrapped = Durable.tool(double)
    assert wrapped(4) == 8


def test_rlm_tools_are_instrumented_in_place():
    def lookup(query: str) -> str:
        """Look up a query."""
        return query

    module = dspy.RLM("question -> answer", tools=[lookup])
    original = module._user_tools["lookup"]
    Durable(module, name=unique_name("rlm"))
    wrapped = module._user_tools["lookup"]
    assert wrapped is not original
    assert wrapped.func.__durable_tool__ is True
    assert module.tools["lookup"] is wrapped


def test_rlm_prepare_forwards_newer_signature():
    calls: list[bool] = []

    def prepare(budget: Any = None, typed: bool = True) -> dict[str, Any]:
        calls.append(typed)
        return {
            "llm_query": lambda prompt: prompt,
            "llm_query_batched": lambda prompts: prompts,
        }

    module = dspy.RLM("question -> answer", tools=[])
    vars(module)["_prepare_execution_tools"] = prepare
    Durable(module, name=unique_name("rlm-prepare"))
    tools = module._prepare_execution_tools(None, False)
    assert calls == [False]
    assert tools["llm_query"].__durable_tool__ is True


def test_rlm_batched_queries_checkpoint_each_prompt():
    class FakeRLM(dspy.Module):
        def __init__(self) -> None:
            super().__init__()

        def _prepare_execution_tools(self, budget: Any = None) -> dict[str, Any]:
            return {
                "llm_query": lambda prompt: f"echo:{prompt}",
                "llm_query_batched": lambda prompts: list(prompts),
            }

    fake = FakeRLM()
    Durable(fake, name=unique_name("batched-rlm"))
    assert fake._prepare_execution_tools()["llm_query_batched"](["outside"]) == [
        "outside"
    ]

    @Durable.workflow(name=unique_name("batched-run"))
    def main() -> list[str]:
        tools = fake._prepare_execution_tools()
        return tools["llm_query_batched"](["one", "two"])

    run = main.start()
    assert run.result() == ["one", "two"]
    names = [step["function_name"] for step in run.steps()]
    assert any(name.endswith("llm_query_batched:0") for name in names)
    assert any(name.endswith("llm_query_batched:1") for name in names)


def test_durable_rlm_speculative_read_only_hook_checkpoints_as_step():
    calls: list[str] = []

    @tool(speculative=True, deterministic=True)
    def lookup(query: str) -> str:
        calls.append(query)
        return f"value:{query}"

    rlm = dspy.RLM("question -> answer", tools=[lookup])
    Durable(rlm, name=unique_name("durable-spec-hook"))
    hook = rlm._speculator.hooks()["lookup"]

    class Caller(dspy.Module):
        def forward(self, question: str) -> Any:
            return dspy.Prediction(answer=hook(question))

    agent = Durable(Caller(), name=unique_name("durable-spec-caller"))
    run = agent.start(question="x")
    assert run.result().answer == "value:x"
    names = [step["function_name"] for step in run.steps()]
    assert "lookup" in names
    assert calls == ["x"]


def test_patch_accepts_durable_rlm_and_reinstruments():
    def lookup(query: str) -> str:
        """Look up a query."""
        return query

    agent = Durable(
        dspy.RLM("question -> answer", tools=[]),
        name=unique_name("patched-rlm"),
    )
    returned = Patch(agent, tools=lookup)
    assert returned is agent
    assert "lookup" in agent.module.tools
    assert agent.module.tools["lookup"].func.__durable_tool__ is True
    assert getattr(agent.module.generate_action, "__durable_predictor__", False)


def test_react_agent_checkpoints_llm_and_tool_calls():
    calls: list[str] = []

    def get_weather(city: str) -> str:
        """Get the weather for a city."""
        calls.append(city)
        return "sunny"

    lm = KeyedLM(REACT_ANSWERS)
    dspy.configure(lm=lm)
    module = _react("question -> answer", tools=[get_weather])
    agent = Durable(module, name=unique_name("react"))
    run = agent.start(question="What is the weather?")

    assert run.result().answer == "Sunny in Paris"
    assert calls == ["Paris"]
    assert lm.calls == 3  # two ReAct turns and the final extract

    events = list(run.events())
    types = [event.type for event in events]
    assert types[0] == EventType.RUN_STARTED
    assert types[-1] == EventType.RUN_COMPLETED
    assert events[0].data["input"]["question"] == "What is the weather?"
    assert events[-1].data["output"]["answer"] == "Sunny in Paris"
    assert EventType.TOOL_COMPLETED in types
    assert [
        event.data["tool"] for event in events if event.type == EventType.TOOL_STARTED
    ] == ["get_weather"]

    tool_started = next(
        event for event in events if event.type == EventType.TOOL_STARTED
    )
    assert tool_started.data["input"] == {
        "args": [],
        "kwargs": {"city": "Paris"},
    }
    tool_completed = next(
        event for event in events if event.type == EventType.TOOL_COMPLETED
    )
    assert tool_completed.data["output"] == "sunny"

    llm_completed = next(
        event for event in events if event.type == EventType.LLM_COMPLETED
    )
    assert llm_completed.data["output"]["next_tool_name"] == "get_weather"
    assert llm_completed.data["llm"]

    steps = run.steps()
    assert not any(
        step["function_name"] in {"DBOS.writeStream", "DBOS.setEvent"} for step in steps
    )
    assert DBOS.get_event(run.id, "agent.input", timeout_seconds=0) == {
        "question": "What is the weather?"
    }
    assert DBOS.get_event(run.id, "agent.output", timeout_seconds=0)["answer"] == (
        "Sunny in Paris"
    )
    tool_step = next(step for step in steps if step["function_name"] == "get_weather")
    assert tool_step["output"]["input"] == {
        "args": [],
        "kwargs": {"city": "Paris"},
    }
    assert tool_step["output"]["output"] == "sunny"

    llm_steps = [
        step for step in steps if step["function_name"].startswith(f"{agent.name}:llm:")
    ]
    assert len(llm_steps) == 3
    first_llm = llm_steps[0]["output"]
    assert first_llm["predictor"] == "react"
    assert first_llm["output_type"] == "prediction"
    assert first_llm["input"]["kwargs"]["question"] == "What is the weather?"
    assert first_llm["output"]["next_tool_name"] == "get_weather"
    assert first_llm["llm"]
    # The DBOS viewer renders this envelope as plain data, not a Python pickle.
    json.dumps(first_llm)


def test_react_accepts_durable_object_workflow_method_tool():
    Counter = _durable_object_counter()
    counter = Counter.ref("react-bound")
    dspy.configure(lm=KeyedLM(BUMP_ANSWERS))
    agent = Durable(
        _react("question -> answer", [counter.bump]),
        name=unique_name("react-object"),
    )
    run = agent.start(question="bump?")
    assert run.result().answer == "done"
    assert counter.state.get("count") == 2
    names = [step["function_name"] for step in run.steps()]
    workflow_name = counter.bump.__func__.dbos_function_name
    assert workflow_name in names
    assert "bump" not in names


def test_workflow_tool_decorator_runs_wrapper_at_workflow_level():
    Counter = _durable_object_counter()
    counter = Counter.ref("react-wrapped")

    @Durable.workflow_tool
    def bump() -> int:
        """Bump the durable counter."""
        return counter.bump(3)

    answers = {
        **BUMP_ANSWERS,
        "next_tool_name": {
            "next_thought": "bump",
            "next_tool_name": "bump",
            "next_tool_args": {},
        },
    }
    dspy.configure(lm=KeyedLM(answers))
    agent = Durable(
        _react("question -> answer", [bump]),
        name=unique_name("react-wrapped-object"),
    )
    run = agent.start(question="bump?")
    assert run.result().answer == "done"
    assert counter.state.get("count") == 3
    names = [step["function_name"] for step in run.steps()]
    assert counter.bump.__func__.dbos_function_name in names
    assert "bump" not in names


@pytest.mark.skipif(
    shutil.which("deno") is None,
    reason="Deno is required to run the real dspy.RLM test",
)
def test_rlm_accepts_durable_object_workflow_method_tool():
    Counter = _durable_object_counter()
    counter = Counter.ref("rlm-bound")
    answers = {
        "1/4": {"reasoning": "bump", "code": "result = bump(by=4)"},
        "2/4": {"reasoning": "submit", "code": "SUBMIT(answer=str(result))"},
        "3/4": {"reasoning": "submit", "code": "SUBMIT(answer=str(result))"},
    }
    dspy.configure(lm=KeyedLM(answers))
    agent = Durable(
        dspy.RLM("question -> answer", tools=[counter.bump], max_iters=4),
        name=unique_name("rlm-object"),
    )
    run = agent.start(question="?")
    result = run.result()
    assert result.answer == "4"
    assert counter.state.get("count") == 4
    names = [step["function_name"] for step in run.steps()]
    assert counter.bump.__func__.dbos_function_name in names
    assert "bump" not in names


def test_durable_object_module_public_api_and_signature_pickle():
    if not hasattr(DBOS, "durable_object"):
        pytest.skip("DBOS durable objects require DBOS 3.8+")
    from dbos import DurableObject
    from dspy.signatures.signature import make_signature

    import dspy_agent_tools
    import dspy_agent_tools.durable as durable_package
    from dspy_agent_tools import DurableObjectModule
    from dspy_agent_tools.durable import DurableObjectModule as PackageModule

    assert DurableObjectModule is PackageModule
    assert "DurableObjectModule" in dspy_agent_tools.__all__
    assert "DurableObjectModule" in durable_package.__all__
    assert issubclass(DurableObjectModule, DurableObject)
    assert issubclass(DurableObjectModule, dspy.Module)

    assert pickle.loads(pickle.dumps(dspy.Signature)) is dspy.Signature
    dynamic = make_signature(
        {"question": dspy.InputField(), "answer": dspy.OutputField()},
        "Answer the question.",
        signature_name="DynamicQuestion",
    )
    restored = pickle.loads(pickle.dumps(dynamic))
    assert restored is not dynamic
    assert issubclass(restored, dspy.Signature)
    assert restored.__name__ == "DynamicQuestion"
    assert restored.instructions == "Answer the question."
    assert list(restored.model_fields) == ["question", "answer"]


def test_durable_class_module_public_api_and_configured_instance():
    from dbos import DBOSConfiguredInstance

    import dspy_agent_tools
    import dspy_agent_tools.durable as durable_package
    from dspy_agent_tools import DurableClassModule
    from dspy_agent_tools.durable import DurableClassModule as PackageModule

    assert DurableClassModule is PackageModule
    assert "DurableClassModule" in dspy_agent_tools.__all__
    assert "DurableClassModule" in durable_package.__all__
    assert issubclass(DurableClassModule, DBOSConfiguredInstance)
    assert issubclass(DurableClassModule, dspy.Module)

    class Configured(DurableClassModule):
        pass

    class Defaulted(DurableClassModule):
        pass

    configured = Configured(config_name=unique_name("configured-module"))
    assert isinstance(configured, DBOSConfiguredInstance)
    assert isinstance(configured, dspy.Module)
    assert configured.config_name.startswith("configured-module-")
    assert Defaulted().config_name == "default"


async def test_durable_class_module_runs_configured_instance_workflow(launched_runtime):
    from dspy_agent_tools import DurableClassModule

    dspy.configure(
        lm=KeyedLM(
            {
                "[[ ## answer ## ]]": {
                    "reasoning": "direct",
                    "answer": "42",
                }
            }
        )
    )

    @DBOS.dbos_class(unique_name("class-module"))
    class QuestionModule(DurableClassModule):
        def __init__(self, config_name: str = "QuestionModule") -> None:
            super().__init__(config_name)
            self.program = dspy.ChainOfThought("question -> answer")

        @DBOS.workflow()
        async def aforward(self, question: str) -> dspy.Prediction:
            return await self.generate_answer(question)

        @DBOS.step()
        async def generate_answer(self, question: str) -> dspy.Prediction:
            return await self.program.acall(question=question)

    module = QuestionModule(config_name=unique_name("class-module-instance"))
    result = await module.aforward(question="?")
    assert result.answer == "42"


def test_optional_exports_raise_attribute_error_for_unknown_names():
    import dspy_agent_tools
    import dspy_agent_tools.durable as durable_package

    with pytest.raises(AttributeError, match="not_a_real_export"):
        _ = dspy_agent_tools.not_a_real_export
    with pytest.raises(AttributeError, match="not_a_real_export"):
        _ = durable_package.not_a_real_export


def test_durable_object_module_ref_forwards_constructor_args():
    if not hasattr(DBOS, "durable_object"):
        pytest.skip("DBOS durable objects require DBOS 3.8+")
    from dspy_agent_tools import DurableObjectModule

    @Durable.durable_object(unique_name("ref-args"))
    class Configured(DurableObjectModule):
        def __init__(self, label: str, count: int = 0) -> None:
            super().__init__()
            self.label = label
            self.count = count

    first = Configured.ref("one", "first", count=1)
    assert (first.label, first.count) == ("first", 1)
    second = Configured.ref("two", label="second")
    assert (second.label, second.count) == ("second", 0)

    # DBOS rebuilds objects with ref(object_id) and no constructor arguments.
    rebuilt = Configured.ref("one")  # ty: ignore[missing-argument]
    assert (rebuilt.label, rebuilt.count) == ("first", 1)
    assert Configured.ref("two").label == "second"  # ty: ignore[missing-argument]

    with pytest.raises(TypeError, match="label"):
        Configured.ref("missing")  # ty: ignore[missing-argument]


def test_durable_object_module_ref_handles_nested_and_inherited_inits():
    if not hasattr(DBOS, "durable_object"):
        pytest.skip("DBOS durable objects require DBOS 3.8+")
    from dspy_agent_tools import DurableObjectModule

    @Durable.durable_object(unique_name("ref-argless-super"))
    class Base(DurableObjectModule):
        def __init__(self, base_label: str = "base") -> None:
            super().__init__()
            self.base_label = base_label

    @Durable.durable_object(unique_name("ref-argless-child"))
    class ArglessChild(Base):
        def __init__(self, own_label: str) -> None:
            self.own_label = own_label
            super().__init__()

    @Durable.durable_object(unique_name("ref-positional-super"))
    class ArgChild(Base):
        def __init__(self, own_label: str) -> None:
            self.own_label = own_label
            super().__init__("from-child")

    @Durable.durable_object(unique_name("ref-inherited-wrapper"))
    class InheritedChild(Base):
        pass

    argless = ArglessChild.ref("argless", own_label="child")
    assert (argless.own_label, argless.base_label) == ("child", "base")

    argful = ArgChild.ref("argful", own_label="child")
    assert (argful.own_label, argful.base_label) == ("child", "from-child")

    inherited = InheritedChild.ref("inherited", base_label="from-ref")
    assert inherited.base_label == "from-ref"
    assert InheritedChild.ref("inherited").base_label == "from-ref"


def test_durable_object_module_runs_workflow_with_durable_state(launched_runtime):
    if not hasattr(DBOS, "durable_object"):
        pytest.skip("DBOS durable objects require DBOS 3.8+")
    from dspy_agent_tools import DurableObjectModule

    dspy.configure(lm=KeyedLM({"[[ ## answer ## ]]": {"answer": "42"}}))
    object_name = unique_name("question-agent")

    @DBOS.durable_object(object_name)
    class QuestionAgent(DurableObjectModule):
        def __init__(self) -> None:
            super().__init__()
            self.program = dspy.Predict("question -> answer")

        @DBOS.workflow()
        def forward(self, question: str) -> dspy.Prediction:
            history = self.state.get("history", default=[])
            prediction = self.generate_answer(question, history)
            history.append({"question": question, "answer": prediction.answer})
            self.state.set("history", history)
            return prediction

        @DBOS.step()
        def generate_answer(
            self, question: str, history: list[dict[str, str]]
        ) -> dspy.Prediction:
            return self.program(question=question)

    agent = QuestionAgent.ref("session-1")
    assert agent(question="one").answer == "42"
    assert agent(question="two").answer == "42"
    assert isinstance(agent.program, dspy.Module)
    assert agent.state.get("history") == [
        {"question": "one", "answer": "42"},
        {"question": "two", "answer": "42"},
    ]


def test_durable_wraps_durable_object_module_with_nested_react_tools(launched_runtime):
    if not hasattr(DBOS, "durable_object"):
        pytest.skip("DBOS durable objects require DBOS 3.8+")
    from dspy_agent_tools import DurableObjectModule

    calls: list[str] = []

    def get_weather(city: str) -> str:
        """Get the weather for a city."""
        calls.append(city)
        return "sunny"

    @Durable.durable_object(unique_name("combined-agent"))
    class QuestionAgent(DurableObjectModule):
        def __init__(self) -> None:
            super().__init__()
            self.program = _react("question -> answer", [get_weather])

        def forward(self, question: str) -> dspy.Prediction:
            history = self.state.get("history", default=[])
            prediction = self.program(question=question)
            history.append({"question": question, "answer": prediction.answer})
            self.state.set("history", history)
            return prediction

    dspy.configure(lm=KeyedLM(REACT_ANSWERS))
    agent_obj = QuestionAgent.ref("session-1")
    agent = Durable(agent_obj, name=unique_name("combined-agent-run"))
    run = agent.start(question="What is the weather in Paris?")
    result = run.result()
    assert result.answer == "Sunny in Paris"
    assert calls == ["Paris"]
    assert agent_obj.state.get("history") == [
        {"question": "What is the weather in Paris?", "answer": "Sunny in Paris"}
    ]
    names = [step["function_name"] for step in run.steps()]
    assert "get_weather" in names
    assert any(name.endswith(":llm:program.react") for name in names)
    assert "DBOS.objectState.get" in names
    assert "DBOS.objectState.set" in names
    assert not any(name.endswith(".forward") for name in names)


@pytest.mark.skipif(
    shutil.which("deno") is None,
    reason="Deno is required to run the real dspy.RLM test",
)
def test_durable_wraps_durable_object_module_with_rlm(launched_runtime):
    if not hasattr(DBOS, "durable_object"):
        pytest.skip("DBOS durable objects require DBOS 3.8+")
    from dspy_agent_tools import DurableObjectModule

    calls: list[str] = []

    def get_weather(city: str) -> str:
        """Get the weather for a city."""
        calls.append(city)
        return "sunny"

    @Durable.durable_object(unique_name("combined-rlm-agent"))
    class WeatherAgent(DurableObjectModule):
        def __init__(self) -> None:
            super().__init__()
            self.program = dspy.RLM(
                "question -> answer", tools=[get_weather], max_iters=4
            )

        def forward(self, question: str) -> dspy.Prediction:
            history = self.state.get("history", default=[])
            prediction = self.program(question=question)
            history.append({"question": question, "answer": prediction.answer})
            self.state.set("history", history)
            return prediction

    answers = {
        "1/4": {
            "reasoning": "call tool",
            "code": "out = get_weather(city='Paris')",
        },
        "2/4": {"reasoning": "submit", "code": "SUBMIT(answer=str(out))"},
        "3/4": {"reasoning": "submit", "code": "SUBMIT(answer=str(out))"},
    }
    dspy.configure(lm=KeyedLM(answers))
    agent_obj = WeatherAgent.ref("session-1")
    agent = Durable(agent_obj, name=unique_name("combined-rlm-run"))
    run = agent.start(question="What is the weather in Paris?")
    result = run.result()
    assert result.answer == "sunny"
    assert calls == ["Paris"]
    assert agent_obj.state.get("history") == [
        {"question": "What is the weather in Paris?", "answer": "sunny"}
    ]
    names = [step["function_name"] for step in run.steps()]
    assert "get_weather" in names
    assert any(name.startswith(f"{agent.name}:llm:program") for name in names)
    assert "DBOS.objectState.get" in names
    assert "DBOS.objectState.set" in names
    assert not any(name.endswith(".forward") for name in names)


@pytest.fixture
def rlm_weather_lm():
    answers = {
        "1/4": {
            "reasoning": "call tool",
            "code": "out = get_weather(city='Paris')",
        },
        "2/4": {"reasoning": "submit", "code": "SUBMIT(answer=str(out))"},
        "3/4": {"reasoning": "submit", "code": "SUBMIT(answer=str(out))"},
    }
    lm = KeyedLM(answers)
    dspy.configure(lm=lm)
    return lm


@pytest.mark.parametrize("style", ["sync", "async"])
@pytest.mark.skipif(
    shutil.which("deno") is None,
    reason="Deno is required to run the real dspy.RLM test",
)
async def test_durable_wraps_module_with_async_aforward_rlm_tools(
    style, rlm_weather_lm, launched_runtime
):
    if not hasattr(DBOS, "durable_object"):
        pytest.skip("DBOS durable objects require DBOS 3.8+")
    from dspy_agent_tools import DurableObjectModule

    calls: list[str] = []

    def get_weather(city: str) -> str:
        """Get the weather for a city."""
        calls.append(city)
        return "sunny"

    @Durable.durable_object(unique_name("combined-rlm-aforward"))
    class WeatherAgent(DurableObjectModule):
        def __init__(self) -> None:
            super().__init__()
            self.program = dspy.RLM(
                "question -> answer", tools=[get_weather], max_iters=4
            )

        @Durable.workflow(name=unique_name("rlm-aforward"))
        async def aforward(self, question: str) -> dspy.Prediction:
            history = self.state.get("history", default=[])
            if style == "sync":
                prediction = self.program(question=question)
            else:
                prediction = await self.program.acall(question=question)
            history.append({"question": question, "answer": prediction.answer})
            self.state.set("history", history)
            return prediction

    agent_obj = WeatherAgent.ref("session-1")
    agent = Durable(agent_obj, name=unique_name("combined-rlm-aforward-run"))
    result = await agent.acall(question="What is the weather in Paris?")
    assert result.answer == "sunny"
    assert calls == ["Paris"]
    assert await agent_obj.state.get_async("history") == [
        {"question": "What is the weather in Paris?", "answer": "sunny"}
    ]
    run = await agent.astart(question="again?")
    assert (await run.aresult()).answer == "sunny"
    names = [step["function_name"] for step in run.steps()]
    assert "get_weather" in names
    assert any(name.startswith(f"{agent.name}:llm:program") for name in names)
    assert "DBOS.objectState.get" in names
    assert "DBOS.objectState.set" in names
    assert not any(name.endswith(".aforward") for name in names)


def test_durable_wraps_module_with_dbos_workflow_forward(launched_runtime):
    if not hasattr(DBOS, "durable_object"):
        pytest.skip("DBOS durable objects require DBOS 3.8+")
    from dspy_agent_tools import DurableObjectModule

    dspy.configure(lm=KeyedLM({"[[ ## answer ## ]]": {"answer": "42"}}))

    @Durable.durable_object(unique_name("dbos-wf-forward"))
    class QuestionAgent(DurableObjectModule):
        def __init__(self) -> None:
            super().__init__()
            self.program = dspy.Predict("question -> answer")

        @DBOS.workflow()
        def forward(self, question: str) -> dspy.Prediction:
            history = self.state.get("history", default=[])
            prediction = self.program(question=question)
            history.append({"question": question, "answer": prediction.answer})
            self.state.set("history", history)
            return prediction

    agent_obj = QuestionAgent.ref("session-1")
    agent = Durable(agent_obj, name=unique_name("dbos-wf-forward-run"))
    run = agent.start(question="hi")
    assert run.result().answer == "42"
    assert agent_obj.state.get("history") == [{"question": "hi", "answer": "42"}]
    names = [step["function_name"] for step in run.steps()]
    assert any(name.startswith(f"{agent.name}:llm:program") for name in names)
    assert "DBOS.objectState.get" in names
    assert "DBOS.objectState.set" in names
    assert not any(name.endswith(".forward") for name in names)


def test_durable_wraps_module_with_durable_workflow_forward(launched_runtime):
    if not hasattr(DBOS, "durable_object"):
        pytest.skip("DBOS durable objects require DBOS 3.8+")
    from dspy_agent_tools import DurableObjectModule

    dspy.configure(lm=KeyedLM({"[[ ## answer ## ]]": {"answer": "42"}}))

    @Durable.durable_object(unique_name("durable-wf-forward"))
    class QuestionAgent(DurableObjectModule):
        def __init__(self) -> None:
            super().__init__()
            self.program = dspy.Predict("question -> answer")

        @Durable.workflow()
        def forward(self, question: str) -> dspy.Prediction:
            history = self.state.get("history", default=[])
            prediction = self.program(question=question)
            history.append({"question": question, "answer": prediction.answer})
            self.state.set("history", history)
            return prediction

    agent_obj = QuestionAgent.ref("session-1")
    agent = Durable(agent_obj, name=unique_name("durable-wf-forward-run"))
    run = agent.start(question="hi")
    assert run.result().answer == "42"
    assert agent_obj.state.get("history") == [{"question": "hi", "answer": "42"}]
    names = [step["function_name"] for step in run.steps()]
    assert any(name.startswith(f"{agent.name}:llm:program") for name in names)
    assert "DBOS.objectState.get" in names
    assert "DBOS.objectState.set" in names
    assert not any(name.endswith(".forward") for name in names)


async def test_durable_wraps_module_with_dbos_workflow_aforward(
    direct_answers_lm, launched_runtime
):
    if not hasattr(DBOS, "durable_object"):
        pytest.skip("DBOS durable objects require DBOS 3.8+")
    from dspy_agent_tools import DurableObjectModule

    @Durable.durable_object(unique_name("dbos-wf-aforward"))
    class QuestionAgent(DurableObjectModule):
        def __init__(self) -> None:
            super().__init__()
            self.program = dspy.Predict("question -> answer")

        @DBOS.workflow()
        async def aforward(self, question: str) -> dspy.Prediction:
            history = self.state.get("history", default=[])
            prediction = self.program(question=question)
            history.append({"question": question, "answer": prediction.answer})
            self.state.set("history", history)
            return prediction

    agent_obj = QuestionAgent.ref("session-1")
    agent = Durable(agent_obj, name=unique_name("dbos-wf-aforward-run"))
    result = await agent.acall(question="hi")
    assert result.answer == "Sunny in Paris"
    assert await agent_obj.state.get_async("history") == [
        {"question": "hi", "answer": "Sunny in Paris"}
    ]
    run = await agent.astart(question="again")
    assert (await run.aresult()).answer == "Sunny in Paris"
    names = [step["function_name"] for step in run.steps()]
    assert any(name.startswith(f"{agent.name}:llm:program") for name in names)
    assert not any(name.endswith(".aforward") for name in names)


async def test_durable_wraps_module_with_durable_workflow_aforward(
    direct_answers_lm, launched_runtime
):
    if not hasattr(DBOS, "durable_object"):
        pytest.skip("DBOS durable objects require DBOS 3.8+")
    from dspy_agent_tools import DurableObjectModule

    @Durable.durable_object(unique_name("durable-wf-aforward"))
    class QuestionAgent(DurableObjectModule):
        def __init__(self) -> None:
            super().__init__()
            self.program = dspy.Predict("question -> answer")

        @Durable.workflow()
        async def aforward(self, question: str) -> dspy.Prediction:
            history = await self.state.get_async("history", default=[])
            prediction = await self.program.acall(question=question)
            history.append({"question": question, "answer": prediction.answer})
            await self.state.set_async("history", history)
            return prediction

    agent_obj = QuestionAgent.ref("session-1")
    agent = Durable(agent_obj, name=unique_name("durable-wf-aforward-run"))
    result = await agent.acall(question="hi")
    assert result.answer == "Sunny in Paris"
    assert await agent_obj.state.get_async("history") == [
        {"question": "hi", "answer": "Sunny in Paris"}
    ]
    run = await agent.astart(question="again")
    assert (await run.aresult()).answer == "Sunny in Paris"
    names = [step["function_name"] for step in run.steps()]
    assert any(name.startswith(f"{agent.name}:llm:program") for name in names)
    assert not any(name.endswith(".aforward") for name in names)


def test_agent_call_is_synchronous():
    lm = KeyedLM(DIRECT_ANSWERS)
    dspy.configure(lm=lm)
    module = _react("question -> answer", tools=[])
    agent = Durable(module, name=unique_name("sync"))
    assert agent(question="?").answer == "Sunny in Paris"


async def test_agent_acall(direct_answers_lm, launched_runtime):
    module = _react("question -> answer", tools=[])
    agent = Durable(module, name=unique_name("async"))
    assert (await agent.acall(question="?")).answer == "Sunny in Paris"


def test_human_approval_is_persisted_and_resumes():
    calls: list[str] = []

    def write_file(path: str) -> str:
        """Write a file."""
        calls.append(path)
        return "ok"

    lm = KeyedLM(WRITE_ANSWERS)
    dspy.configure(lm=lm)
    module = _react("question -> answer", tools=[Human(write_file)])
    agent = Durable(module, name=unique_name("approve"))
    run = agent.start(question="write?")

    pending = wait_for_pending(run)
    assert len(pending) == 1
    request = pending[0]
    assert isinstance(request, ApprovalRequest)
    assert request.tool == "write_file"
    assert request.arguments == {"path": "x.txt"}
    assert request.id in [item.id for item in Human.pending()]

    run.approve(request.id)
    assert run.result().answer == "written"
    assert calls == ["x.txt"]


def test_rejected_tool_becomes_an_observation():
    calls: list[str] = []

    def write_file(path: str) -> str:
        """Write a file."""
        calls.append(path)
        return "ok"

    lm = KeyedLM(WRITE_ANSWERS)
    dspy.configure(lm=lm)
    module = _react("question -> answer", tools=[Human(write_file)])
    agent = Durable(module, name=unique_name("reject"))
    run = agent.start(question="write?")

    request = wait_for_pending(run)[0]
    run.reject(request.id, reason="not allowed")
    run.result()

    assert calls == []
    rejections = [
        event for event in run.events() if event.type == EventType.APPROVAL_RESOLVED
    ]
    assert rejections[0].data["response"] == {
        "approved": False,
        "reason": "not allowed",
    }


def test_human_question_is_answered_from_another_client():
    lm = KeyedLM(ASK_ANSWERS)
    dspy.configure(lm=lm)
    module = _react("task -> answer", tools=[Human.ask])
    agent = Durable(module, name=unique_name("ask"))
    run = agent.start(task="do it")

    request = wait_for_pending(run)[0]
    assert isinstance(request, QuestionRequest)
    assert request.question == "Which branch?"
    assert request.choices == ["main", "develop"]

    run.respond(request.id, "develop")
    assert run.result().answer == "used develop"


def test_interactive_ask_and_approve(monkeypatch):
    monkeypatch.setattr(human_module, "_can_prompt", lambda: True)
    answers = iter(["develop", "yes"])
    monkeypatch.setattr("builtins.input", lambda _prompt: next(answers))

    assert Human.ask("Which branch?", choices=["main", "develop"]) == "develop"
    assert Human.approve("Proceed?") is True


def test_interactive_rejection(monkeypatch):
    monkeypatch.setattr(human_module, "_can_prompt", lambda: True)
    monkeypatch.setattr("builtins.input", lambda _prompt: "n")
    assert Human.approve("Proceed?") is False


def test_human_requires_terminal_when_not_interactive(monkeypatch):
    monkeypatch.setattr(human_module, "_can_prompt", lambda: False)
    with pytest.raises(HumanInputRequired, match="human input required"):
        Human.ask("Which branch?")


def test_cancel_stops_a_waiting_run():
    lm = KeyedLM(WRITE_ANSWERS)
    dspy.configure(lm=lm)

    def write_file(path: str) -> str:
        return "ok"

    module = _react("question -> answer", tools=[Human(write_file)])
    agent = Durable(module, name=unique_name("cancel"))
    run = agent.start(question="write?")
    wait_for_pending(run)

    run.cancel()
    with pytest.raises(Exception):  # noqa: B017 - DBOS reports cancellation
        run.result()
    assert run.status() == "CANCELLED"


def test_operation_id_is_stable_inside_a_step():
    seen: list[str] = []

    def identify() -> str:
        """Record the durable operation ID."""
        seen.append(Durable.operation_id())
        return "ok"

    lm = KeyedLM(REACT_ANSWERS)
    dspy.configure(lm=lm)
    module = _react("question -> answer", tools=[identify])
    # Make the model call `identify` instead of `get_weather`.
    lm.answers = {
        "[[ ## answer ## ]]": {"reasoning": "r", "answer": "done"},
        "observation_0": {
            "next_thought": "done",
            "next_tool_name": "finish",
            "next_tool_args": {},
        },
        "next_tool_name": {
            "next_thought": "identify",
            "next_tool_name": "identify",
            "next_tool_args": {},
        },
    }
    agent = Durable(module, name=unique_name("operation"))
    run = agent.start(question="?")
    run.result()
    assert len(seen) == 1
    assert seen[0].startswith(run.id)


def test_start_and_enqueue_control_options():
    workflow_id = unique_name("explicit-run")

    @Durable.workflow(name=unique_name("control"), version="v2")
    def echo(*, value: int) -> int:
        return value

    assert echo.version == "v2"
    run = echo.start(workflow_id=workflow_id, timeout=5, value=1)
    assert run.id == workflow_id
    assert run.result() == 1

    @Durable.worker(name=unique_name("delayed"), queue=unique_name("delay-queue"))
    def delayed(*, value: int) -> int:
        return value

    queued = delayed.enqueue(
        workflow_id=unique_name("delayed-run"),
        delay=60,
        timeout=5,
        value=2,
    )
    assert queued.status() == "DELAYED"
    queued.cancel()

    dspy.configure(lm=KeyedLM(DIRECT_ANSWERS))
    agent = Durable(
        dspy.Predict("question -> answer"),
        name=unique_name("queued-agent"),
        queue=unique_name("agent-queue"),
    )
    assert (
        agent.start(
            workflow_id=unique_name("agent-start"),
            timeout=5,
            question="?",
        )
        .result()
        .answer
        == "Sunny in Paris"
    )
    agent_run = agent.enqueue(
        delay=60,
        timeout=5,
        workflow_id=unique_name("queued-agent-run"),
        question="?",
    )
    assert agent_run.status() == "DELAYED"
    agent_run.cancel()


def test_pause_and_resume_at_boundary():
    import time

    @Durable.workflow(name=unique_name("pausable"))
    def main() -> str:
        Durable.sleep(0.2)
        Durable.pause_point()
        return "ok"

    run = main.start()
    run.pause()
    time.sleep(0.4)
    assert run.is_active()
    run.resume()
    assert run.result(timeout=10) == "ok"
    types = [event.type for event in run.events()]
    assert EventType.RUN_PAUSED in types
    assert EventType.RUN_RESUMED in types


def test_run_timeout_and_list_runs():
    timeout_name = unique_name("timeout")

    @Durable.workflow(name=timeout_name)
    def blocked() -> str:
        return Human.ask("blocked?")

    run = blocked.start()
    request = wait_for_pending(run)[0]
    with pytest.raises(TimeoutError, match="did not finish"):
        run.result(timeout=0.01)
    run.respond(request.id, "done")
    assert run.result() == "done"

    runs = Durable.list_runs(name=f"dspy-agent:fn:{timeout_name}", limit=10)
    assert any(item.id == run.id for item in runs)


def test_async_predictor_is_checkpointed_in_async_workflow():
    dspy.configure(lm=KeyedLM(DIRECT_ANSWERS))
    module = dspy.Predict("question -> answer")
    agent = Durable(module, name=unique_name("async-predictor"))
    name = unique_name("async-workflow")

    @Durable.workflow(name=name)
    async def main(*, question: str) -> Any:
        return await module.acall(question=question)

    run = main.start(question="?")
    assert run.result().answer == "Sunny in Paris"
    names = [step["function_name"] for step in run.steps()]
    assert any(item.startswith(f"{agent.name}:llm:") for item in names)


def test_worker_runs_and_exposes_tools():
    @Durable.worker(name=unique_name("worker"))
    def add(a: int, b: int) -> int:
        """Add two numbers."""
        return a + b

    assert add(a=2, b=3) == 5

    worker = Worker(add)
    assert worker(a=2, b=3) == 5
    tools = Durable.worker_tools([worker])
    assert {tool.name for tool in tools} >= {
        "list_workers",
        "start_worker",
        "worker_status",
        "worker_result",
    }
    listed = next(tool for tool in tools if tool.name == "list_workers")
    assert listed() == [worker.name]


def test_agent_factory_builds_a_fresh_module_per_run():
    calls: list[int] = []

    @Durable.agent(name=unique_name("factory"), version="v1")
    def make_agent():
        calls.append(1)
        return dspy.Predict("question -> answer")

    assert len(calls) == 1
    assert make_agent.version == "v1"
    dspy.configure(lm=KeyedLM(DIRECT_ANSWERS))
    assert make_agent(question="?").answer == "Sunny in Paris"
    assert len(calls) == 2


def test_agent_factory_validation_and_recovery_list():
    from dspy_agent_tools import DurableAgent

    with pytest.raises(TypeError, match="requires"):
        DurableAgent()
    with pytest.raises(TypeError, match="either"):
        DurableAgent(
            dspy.Predict("question -> answer"),
            factory=lambda: dspy.Predict("question -> answer"),
        )
    with pytest.raises(TypeError, match="expected a dspy.Module"):
        Durable.agent(name=unique_name("bad-factory"))(
            lambda: 42  # ty: ignore[invalid-argument-type]
        )

    recovered: list[int] = []
    callback = lambda: recovered.append(1)

    @Durable.agent(name=unique_name("factory-recover"), recover=[callback])
    def make_agent():
        return dspy.Predict("question -> answer")

    dspy.configure(lm=KeyedLM(DIRECT_ANSWERS))
    assert make_agent(question="?").answer == "Sunny in Paris"
    assert recovered == [1]


def test_toolbox_dispatches_the_actual_tool():
    calls: list[tuple[int, int]] = []

    def add(a: int, b: int) -> int:
        """Add two numbers."""
        calls.append((a, b))
        return a + b

    toolbox = Toolbox([add], mode="search")
    call_tool = next(tool for tool in toolbox if tool.name == "call_tool")

    class Dispatch(dspy.Module):
        def __init__(self) -> None:
            super().__init__()
            self.tools = {"call_tool": call_tool}

        def forward(self, question: str) -> int:
            with pytest.raises(ValueError, match="Unknown tool"):
                self.tools["call_tool"](name="missing")
            return self.tools["call_tool"](name="ADD", arguments={"a": 2, "b": 3})

    agent = Durable(Dispatch(), name=unique_name("toolbox"))
    run = agent.start(question="?")
    assert run.result() == 5
    assert calls == [(2, 3)]
    names = [step["function_name"] for step in run.steps()]
    assert "add" in names
    assert "call_tool" not in names


def test_agent_factory_accepts_per_run_arguments():
    seen: list[tuple[str, int]] = []

    @Durable.agent(name=unique_name("factory-args"))
    def make_agent(ref: str, seed: int = 1):
        seen.append((ref, seed))
        return dspy.Predict("question -> answer")

    dspy.configure(lm=KeyedLM(DIRECT_ANSWERS))
    assert make_agent(ref="one", question="?").answer == "Sunny in Paris"
    assert make_agent(ref="two", seed=3, question="?").answer == "Sunny in Paris"
    assert seen == [("one", 1), ("two", 3)]
    with pytest.raises(AgentExecutionError, match="ref"):
        make_agent(question="?")


def test_agent_factory_can_fail_after_registration():
    calls: list[int] = []

    def factory():
        calls.append(1)
        return dspy.Predict("question -> answer") if len(calls) == 1 else 42

    agent = Durable.agent(name=unique_name("bad-later"))(factory)
    with pytest.raises(DurableError, match="factory returned"):
        agent(question="?")


def test_rlm_prepare_skips_missing_and_durable_helpers():
    durable = Durable.tool(lambda prompt: prompt)

    class FakeRLM(dspy.Module):
        def _prepare_execution_tools(self, budget: Any = None) -> dict[str, Any]:
            return {"llm_query": durable, "llm_query_batched": None}

    fake = FakeRLM()
    Durable(fake, name=unique_name("prepare-skip"))
    tools = fake._prepare_execution_tools()
    assert tools == {"llm_query": durable, "llm_query_batched": None}


def test_toolbox_dispatch_preserves_wrapped_targets():
    def human_target() -> str:
        """Human target."""
        return "human"

    def durable_target() -> str:
        """Durable target."""
        return "durable"

    toolbox = Toolbox(
        [
            Human(human_target, when=lambda: False),
            Durable.tool(durable_target),
        ],
        mode="search",
    )
    call_tool = next(tool for tool in toolbox if tool.name == "call_tool")

    class Dispatch(dspy.Module):
        def __init__(self) -> None:
            super().__init__()
            self.tools = {"call_tool": call_tool}

        def forward(self, question: str) -> list[str]:
            return [
                self.tools["call_tool"](name="human_target", arguments={}),
                self.tools["call_tool"](name="durable_target", arguments={}),
            ]

    agent = Durable(Dispatch(), name=unique_name("toolbox-wrapped"))
    assert agent(question="?") == ["human", "durable"]


def test_tool_retry_classifier_controls_attempts():
    attempts: list[int] = []

    @Durable.tool(retries=2, retry_on=lambda exc: isinstance(exc, ValueError))
    def flaky() -> str:
        attempts.append(1)
        if len(attempts) == 1:
            raise ValueError("retry me")
        return "ok"

    @Durable.workflow(name=unique_name("retry-classifier"))
    def main() -> str:
        return flaky()

    assert main() == "ok"
    assert len(attempts) == 2


def test_tool_recovery_hook_runs_at_workflow_start():
    recovered: list[int] = []

    @Durable.tool(recover=lambda: recovered.append(1))
    def lookup() -> str:
        """Look up a value."""
        return "ok"

    class Module(dspy.Module):
        def __init__(self) -> None:
            super().__init__()
            self.tools = {"lookup": dspy.Tool(lookup)}

        def forward(self, question: str) -> str:
            return self.tools["lookup"]()

    agent = Durable(Module(), name=unique_name("recovery-hook"))
    assert agent(question="?") == "ok"
    assert recovered == [1]


def test_worker_tools_start_child_workflow_from_agent():
    @Durable.worker(name=unique_name("child"), queue=unique_name("child-queue"))
    def add(a: int, b: int) -> int:
        """Add two numbers."""
        return a + b

    tools = {tool.name: tool for tool in Durable.worker_tools([Worker(add)])}
    start = tools["start_worker"]
    assert getattr(start.func, "__durable_workflow_tool__", False) is True

    class Orchestrator(dspy.Module):
        def __init__(self) -> None:
            super().__init__()
            self.tools = {"start_worker": start}

        def forward(self, question: str) -> str:
            return self.tools["start_worker"](name=add.name, inputs={"a": 2, "b": 3})

    agent = Durable(Orchestrator(), name=unique_name("orchestrator"))
    run = agent.start(question="?")
    child_id = run.result()
    assert not any(step["function_name"] == "start_worker" for step in run.steps())
    assert Run.get(child_id).result() == 5


def test_sleep_rejects_step_context():
    @Durable.step()
    def sleeper() -> None:
        Durable.sleep(0.001)

    @Durable.workflow(name=unique_name("sleep-step"))
    def main() -> None:
        sleeper()

    with pytest.raises(DurableError, match="workflow level"):
        main()


def test_workflow_and_step_decorators():
    @Durable.step()
    def increment(value: int) -> int:
        """Increment a value."""
        return value + 1

    assert increment(value=1) == 2  # outside a workflow: plain call

    @Durable.workflow(name=unique_name("decorated"))
    def main(*, value: int) -> int:
        return increment(value=value) * 2

    assert isinstance(main, DurableFunction)
    assert main(value=1) == 4

    run = main.start(value=2)
    assert run.result() == 6
    step = next(s for s in run.steps() if s["function_name"] == "increment")
    output = step["output"]
    assert output is not None
    assert output["input"]["kwargs"] == {"value": 2}
    assert output["output"] == 3

    with pytest.raises(DurableError, match="already exists"):
        Durable.workflow(lambda: None, name=main.name)


def test_workflow_and_step_decorators_without_parentheses():
    @Durable.step
    def double(value: int) -> int:
        return value * 2

    @Durable.workflow
    def bare(*, value: int) -> int:
        return double(value=value)

    assert bare(value=3) == 6


def test_worker_tools_reject_unknown_worker():
    @Durable.worker(name=unique_name("allowed"))
    def allowed() -> str:
        """Allowed worker."""
        return "ok"

    tools = Durable.worker_tools([Worker(allowed)])
    start = next(tool for tool in tools if tool.name == "start_worker")
    with pytest.raises(Exception, match="not in the allowlist"):
        start(name="other", inputs={})


def test_run_get_reconnects():
    lm = KeyedLM(DIRECT_ANSWERS)
    dspy.configure(lm=lm)
    module = _react("question -> answer", tools=[])
    agent = Durable(module, name=unique_name("reconnect"))
    run = agent.start(question="?")
    reconnect = Run.get(run.id)
    assert reconnect.result().answer == "Sunny in Paris"
    assert reconnect.status() == "SUCCESS"
    assert reconnect.steps()


def test_schedule_lifecycle():
    @Durable.worker(name=unique_name("tick"))
    def tick() -> str:
        """Tick."""
        return "ok"

    schedule = tick.schedule(cron="0 0 0 1 1 *", name=unique_name("schedule"))
    info = schedule.info()
    assert info["schedule_name"] == schedule.name
    assert schedule.trigger().result() == "ok"
    schedule.pause()
    assert schedule.info()["status"] == "PAUSED"
    schedule.resume()
    schedule.delete()
    with pytest.raises(Exception, match="no schedule"):
        schedule.info()


def test_schedule_registration_is_idempotent():
    @Durable.worker(name=unique_name("tick"))
    def tick() -> str:
        """Tick."""
        return "ok"

    name = unique_name("schedule")
    first = tick.schedule(cron="0 0 0 1 1 *", name=name)
    first.pause()

    again = tick.schedule(cron="0 0 0 1 1 *", name=name)
    assert again.name == name
    assert again.info()["status"] == "PAUSED"

    changed = tick.schedule(cron="0 0 0 2 1 *", name=name)
    info = changed.info()
    assert info["schedule"] == "0 0 0 2 1 *"
    # Updating a definition preserves the schedule ID, status, and last fire.
    assert info["status"] == "PAUSED"

    with pytest.raises(DurableError, match="already exists"):
        tick.schedule(cron="0 0 0 3 1 *", name=name, on_conflict="error")

    changed.delete()


def test_schedule_conflict_policies_and_owner():
    @Durable.worker(name=unique_name("tick"))
    def tick() -> str:
        """Tick."""
        return "ok"

    name = unique_name("schedule")
    first = tick.schedule(cron="0 0 0 1 1 *", name=name)
    ignored = tick.schedule(cron="0 0 0 9 1 *", name=name, on_conflict="ignore")
    assert ignored.info()["schedule"] == "0 0 0 1 1 *"

    with pytest.raises(DurableError, match="on_conflict"):
        tick.schedule(
            cron="0 0 0 1 1 *",
            name=name,
            on_conflict="bogus",  # ty: ignore[invalid-argument-type]
        )

    owned_name = f"{name}-owned"
    owned = tick.schedule(
        cron="0 0 0 1 1 *",
        name=owned_name,
        application_name="other-app",
    )
    same = tick.schedule(
        cron="0 0 0 1 1 *",
        name=owned_name,
        application_name="other-app",
    )
    assert same.name == owned_name
    ignored_owner = tick.schedule(
        cron="0 0 0 9 1 *",
        name=owned_name,
        application_name="other-app",
        on_conflict="ignore",
    )
    assert ignored_owner.name == owned_name
    with pytest.raises(DurableError, match="already exists"):
        tick.schedule(
            cron="0 0 0 1 1 *",
            name=owned_name,
            application_name="other-app",
            on_conflict="error",
        )
    with pytest.raises(DurableError, match="belongs to application"):
        tick.schedule(
            cron="0 0 0 1 1 *",
            name=owned_name,
            application_name="third-app",
        )
    with pytest.raises(DurableError, match="belongs to application"):
        tick.schedule(cron="0 0 0 1 1 *", name=owned_name)
    with pytest.raises(DurableError):
        tick.schedule(cron="not a cron", name=unique_name("bad-cron"))
    with pytest.raises(DurableError):
        Durable.apply_schedules(
            [
                {
                    "schedule_name": unique_name("bad-cron-apply"),
                    "workflow_fn": tick,
                    "schedule": "not a cron",
                }
            ]
        )

    owned.delete()
    first.delete()


def test_apply_schedules_and_schedule_runs():
    @Durable.worker(name=unique_name("apply-a"))
    def first(value: int = 1) -> int:
        """First."""
        return value

    @Durable.worker(name=unique_name("apply-b"))
    def second(value: int = 2) -> int:
        """Second."""
        return value

    first_name = unique_name("apply-schedule-a")
    second_name = unique_name("apply-schedule-b")
    schedules = Durable.apply_schedules(
        [
            {
                "schedule_name": first_name,
                "workflow_fn": first,
                "schedule": "0 0 0 1 1 *",
                "context": {"value": 7},
            },
            {
                "schedule_name": second_name,
                "workflow_fn": second,
                "schedule": "0 0 0 1 1 *",
                "context": {"value": 8},
            },
        ]
    )
    assert [schedule.name for schedule in schedules] == [first_name, second_name]
    run = Durable.trigger_schedule(first_name)
    assert run.result() == 7
    assert any(item.id == run.id for item in schedules[0].runs())
    assert any(
        item.id == run.id for item in Durable.list_runs(schedule_name=first_name)
    )
    assert Durable.client().get_schedule(first_name) is not None

    Durable.apply_schedules(
        [
            {
                "name": first_name,
                "workflow_fn": first,
                "cron": "0 0 0 2 1 *",
                "inputs": {"value": 9},
            }
        ]
    )
    assert Durable.get_schedule(first_name).info()["schedule"] == "0 0 0 2 1 *"
    Durable.pause_schedule(first_name)
    assert Durable.get_schedule(first_name).info()["status"] == "PAUSED"
    Durable.resume_schedule(first_name)
    assert Durable.get_schedule(first_name).info()["status"] == "ACTIVE"

    client_name = unique_name("client-schedule")
    Durable.apply_schedules(
        [
            {
                "schedule_name": client_name,
                "workflow_name": first._scheduled_workflow_name,
                "schedule": "0 0 0 1 1 *",
                "context": {"value": 3},
            }
        ]
    )
    assert Durable.get_schedule(client_name).trigger().result() == 3
    Durable.delete_schedule(client_name)

    Durable.delete_schedule(first_name)
    Durable.delete_schedule(second_name)


def test_create_schedule_dbos_workflow_and_function_styles():
    workflow_name = unique_name("dbos-periodic")
    seen: list[tuple[datetime, Any]] = []

    @DBOS.workflow(name=workflow_name)
    def periodic(scheduled_time: datetime, context: Any) -> Any:
        seen.append((scheduled_time, context))
        return context

    schedule_name = unique_name("dbos-schedule")
    schedule = Durable.create_schedule(
        schedule_name=schedule_name,
        workflow_fn=periodic,
        schedule="0 0 0 1 1 *",
        context={"message": "hello"},
        cron_timezone="America/New_York",
    )
    info = schedule.info()
    assert info["cron_timezone"] == "America/New_York"
    assert schedule.trigger().result() == {"message": "hello"}
    assert seen and isinstance(seen[0][0], datetime)
    with pytest.raises(DurableError, match="already exists"):
        Durable.create_schedule(
            schedule_name=schedule_name,
            workflow_fn=periodic,
            schedule="0 0 0 1 1 *",
        )
    schedule.delete()

    auto_name = unique_name("auto-backfill-schedule")
    auto_schedule = Durable.create_schedule(
        schedule_name=auto_name,
        workflow_fn=periodic,
        schedule="0 0 0 1 1 *",
        automatic_backfill=True,
    )
    assert auto_schedule.info()["automatic_backfill"] is True
    auto_schedule.delete()

    @Durable.workflow(name=unique_name("two-arg-scheduled"))
    def two_arg(scheduled_time: datetime, context: Any) -> Any:
        return {"scheduled_time": scheduled_time, "context": context}

    fn_schedule = two_arg.schedule(
        schedule="0 0 0 1 1 *",
        schedule_name=unique_name("two-arg-schedule"),
        context="plain context",
    )
    result = fn_schedule.trigger().result()
    assert result["context"] == "plain context"
    assert isinstance(result["scheduled_time"], datetime)
    fn_schedule.delete()

    @Durable.workflow(name=unique_name("async-scheduled"))
    async def async_two_arg(scheduled_time: datetime, context: Any) -> Any:
        return context

    async_schedule = async_two_arg.schedule(
        cron="0 0 0 1 1 *",
        name=unique_name("async-schedule"),
        context="async context",
    )
    assert async_schedule.trigger().result() == "async context"
    async_schedule.delete()

    @Durable.workflow(name=unique_name("injected-scheduled"))
    def injected(
        context: Any = None,
        scheduled_at: Any = None,
        scheduled_time: Any = None,
    ) -> Any:
        return {
            "context": context,
            "scheduled_at": scheduled_at,
            "scheduled_time": scheduled_time,
        }

    injected_schedule = injected.schedule(
        cron="0 0 0 1 1 *",
        name=unique_name("injected-schedule"),
    )
    injected_result = injected_schedule.trigger().result()
    assert injected_result["context"] == {}
    assert isinstance(injected_result["scheduled_at"], datetime)
    assert isinstance(injected_result["scheduled_time"], datetime)
    injected_schedule.delete()


def test_durable_object_method_scheduling_and_queue_partition():
    if not hasattr(DBOS, "durable_object"):
        pytest.skip("DBOS durable objects require DBOS 3.8+")
    from dbos import DurableObject

    object_name = unique_name("scheduled-object")
    object_id = unique_name("object-id")

    @Durable.durable_object(object_name)
    class Ticker(DurableObject):
        @DBOS.workflow()
        def tick(self, scheduled_time: datetime, context: Any) -> Any:
            count = self.state.get("count", 0) + 1
            self.state.set("count", count)
            return {"count": count, "context": context, "at": scheduled_time}

    ticker = Ticker.ref(object_id)
    queue = unique_name("ticker-mailbox")
    Durable.queue(queue, partition_concurrency=1)
    schedule_name = unique_name("ticker-schedule")
    schedules = Durable.apply_schedules(
        [
            {
                "schedule_name": schedule_name,
                "workflow_fn": ticker.tick,
                "schedule": "0 0 0 1 1 *",
                "context": "tick-context",
                "queue_name": queue,
                "queue_partition_key": object_id,
            }
        ]
    )
    info = schedules[0].info()
    assert info["object_name"] == object_name
    assert info["object_id"] == object_id
    assert info["queue_name"] == queue
    assert info["queue_partition_key"] == object_id
    result = schedules[0].trigger().result()
    assert result["context"] == "tick-context"
    assert isinstance(result["at"], datetime)
    assert ticker.state.get("count") == 1
    runs = Durable.list_runs(
        schedule_name=schedule_name, object_name=object_name, object_id=object_id
    )
    assert any(item.id for item in runs)
    Durable.backfill_schedule(
        schedule_name,
        datetime(2000, 1, 1, tzinfo=UTC),
        datetime(2000, 1, 1, 0, 0, 1, tzinfo=UTC),
    )
    direct_name = unique_name("ticker-direct-schedule")
    direct = Durable.schedule(
        ticker.tick,
        name=direct_name,
        cron="0 0 0 1 1 *",
        inputs={"direct": True},
    )
    assert direct.trigger().result()["context"] == {"direct": True}
    direct.delete()
    schedules[0].delete()


def test_schedule_aliases_and_validation():
    @Durable.worker(name=unique_name("alias-worker"))
    def tick(value: int = 1) -> int:
        """Tick."""
        return value

    name = unique_name("alias-schedule")
    schedule = tick.schedule(
        schedule="0 0 0 1 1 *",
        schedule_name=name,
        context={"value": 11},
        cron_timezone="UTC",
        queue_name=unique_name("alias-queue"),
    )
    assert schedule.info()["cron_timezone"] == "UTC"
    assert Durable.get_schedule(name).trigger().result() == 11
    plain = Durable.workflow(name=unique_name("no-queue-worker"), queue=None)(
        lambda value=1: value
    )
    with pytest.raises(DurableError, match="queue_partition_key"):
        plain.schedule(
            cron="0 0 0 1 1 *",
            name=unique_name("bad-partition"),
            queue_partition_key="partition",
        )
    with pytest.raises(DurableError, match="must be a mapping when inputs"):
        plain.schedule(
            cron="0 0 0 1 1 *",
            name=unique_name("scalar-and-inputs"),
            context="scalar",
            inputs={"value": 1},
        )
    assert Durable.apply_schedules([]) == []
    with pytest.raises(DurableError, match="not both"):
        tick.schedule(
            cron="0 0 0 1 1 *",
            schedule="0 0 0 2 1 *",
            name=unique_name("conflicting-cron"),
        )
    with pytest.raises(DurableError, match="unknown schedule option"):
        Durable.apply_schedules(
            [
                {
                    "schedule_name": unique_name("bad-option"),
                    "workflow_fn": tick,
                    "schedule": "0 0 0 1 1 *",
                    "bogus": True,
                }
            ]
        )
    with pytest.raises(DurableError, match="missing workflow_fn"):
        Durable.apply_schedules(
            [
                {
                    "schedule_name": unique_name("missing-target"),
                    "schedule": "0 0 0 1 1 *",
                }
            ]
        )
    with pytest.raises(DurableError, match="not both"):
        Durable.apply_schedules(
            [
                {
                    "schedule_name": unique_name("two-targets"),
                    "workflow_fn": tick,
                    "workflow_name": "other",
                    "schedule": "0 0 0 1 1 *",
                }
            ]
        )
    with pytest.raises(DurableError, match="mapping"):
        Durable.apply_schedules(
            [
                {
                    "schedule_name": unique_name("bad-context"),
                    "workflow_fn": Durable(
                        dspy.Predict("question -> answer"),
                        name=unique_name("ctx-agent"),
                    ),
                    "schedule": "0 0 0 1 1 *",
                    "context": "not-a-mapping",
                }
            ]
        )
    Durable.delete_schedule(name)


def test_dbos_api_passthrough():
    assert "list_workflows" in dir(Durable)
    assert callable(_dbos_api("list_queues"))
    with pytest.raises(AttributeError):
        _dbos_api("not_a_dbos_api")

    @Durable.workflow(name=unique_name("passthrough-wf"))
    def work(value: int = 1) -> dict[str, Any]:
        return {
            "value": value,
            "workflow_id": _dbos_api("workflow_id"),
            "step_id": _dbos_api("step_id"),
            "application_version": _dbos_api("application_version"),
        }

    run = work.start(value=5)
    result = run.result()
    assert result["value"] == 5
    assert result["workflow_id"] == run.id
    assert "application_version" in result

    status = _dbos_api("get_workflow_status")(run.id)
    assert status is not None and status.status == "SUCCESS"
    handle = _dbos_api("retrieve_workflow")(run.id)
    assert handle.get_result() == result
    workflows = _dbos_api("list_workflows")(
        workflow_ids=[run.id], load_input=False, load_output=False
    )
    assert [row.workflow_id for row in workflows] == [run.id]
    steps = _dbos_api("list_workflow_steps")(run.id)
    assert isinstance(steps, list)

    @Durable.workflow(name=unique_name("passthrough-events"))
    def emit_events() -> str:
        Durable.set_event("answer", 42)
        Durable.write_stream("notes", "hello")
        return _dbos_api("workflow_id")

    event_run = emit_events.start()
    event_id = event_run.result()
    events = _dbos_api("get_all_events")(event_id)
    assert events["answer"] == 42

    queue_name = unique_name("passthrough-queue")
    queue = _dbos_api("register_queue")(queue_name, partition_concurrency=1)
    assert getattr(queue, "name", None) == queue_name
    queues = _dbos_api("list_queues")()
    assert any(getattr(item, "name", None) == queue_name for item in queues)
    retrieved = _dbos_api("retrieve_queue")(queue_name)
    assert getattr(retrieved, "name", None) == queue_name
    _dbos_api("delete_queue")(queue_name)
    assert not any(
        getattr(item, "name", None) == queue_name for item in _dbos_api("list_queues")()
    )

    @Durable.workflow(name=unique_name("passthrough-slow"))
    def slow() -> int:
        Durable.sleep(5)
        return 1

    slow_run = slow.start()
    _dbos_api("cancel_workflows")([slow_run.id])
    _dbos_api("delete_workflows")([slow_run.id])
    assert _dbos_api("get_workflow_status")(slow_run.id) is None


def test_async_dbos_passthrough_and_schedules():
    @Durable.workflow(name=unique_name("async-passthrough-worker"))
    def task(value: int = 1) -> int:
        return value

    async def check() -> None:
        await Durable.sleep_async(0)
        runs = await _dbos_api("list_workflows_async")(
            load_input=False, load_output=False, limit=1
        )
        assert isinstance(runs, list)

        name = unique_name("async-passthrough-schedule")
        queue_name = unique_name("async-create-queue")
        schedule = await Durable.create_schedule_async(
            schedule_name=name,
            workflow_fn=task,
            schedule="0 0 0 1 1 *",
            context={"value": 12},
            queue_name=queue_name,
        )
        assert schedule.name == name
        with pytest.raises(DurableError, match="already exists"):
            await Durable.create_schedule_async(
                schedule_name=name,
                workflow_fn=task,
                schedule="0 0 0 1 1 *",
            )
        schedules = await Durable.list_schedules_async(status="ACTIVE")
        assert any(row["schedule_name"] == name for row in schedules)
        updated = await Durable.create_schedule_async(
            schedule_name=name,
            workflow_fn=task,
            schedule="0 0 0 3 1 *",
            context={"value": 12},
            on_conflict="replace",
        )
        assert updated.name == name
        client_name = unique_name("async-client-schedule")
        applied = await Durable.apply_schedules_async(
            [
                {
                    "schedule_name": client_name,
                    "workflow_name": task._scheduled_workflow_name,
                    "schedule": "0 0 0 1 1 *",
                    "context": {"value": 1},
                }
            ]
        )
        assert [item.name for item in applied] == [client_name]
        assert await Durable.apply_schedules_async([]) == []
        await Durable.delete_schedule_async(client_name)
        await Durable.pause_schedule_async(name)
        assert (await Durable.get_schedule_async(name)).info()["status"] == "PAUSED"
        await Durable.resume_schedule_async(name)
        apply_queue = unique_name("async-apply-queue")
        await Durable.apply_schedules_async(
            [
                {
                    "schedule_name": name,
                    "workflow_fn": task,
                    "schedule": "0 0 0 2 1 *",
                    "context": {"value": 13},
                    "queue_name": apply_queue,
                }
            ]
        )
        with pytest.raises(DurableError):
            await Durable.apply_schedules_async(
                [
                    {
                        "schedule_name": unique_name("bad-async-cron"),
                        "workflow_fn": task,
                        "schedule": "not a cron",
                    }
                ]
            )
        info = (await Durable.get_schedule_async(name)).info()
        assert info["schedule"] == "0 0 0 2 1 *"
        await Durable.delete_schedule_async(name)
        await _dbos_api("delete_queue_async")(queue_name)
        await _dbos_api("delete_queue_async")(apply_queue)

    asyncio.run(check())


async def test_async_tool_and_step_on_event_loop():
    async def double_async(value: int) -> int:
        return value * 2

    def double_sync(value: int) -> int:
        return value * 2

    assert (
        await Durable.tool(double_async)(2),
        await Durable.tool(double_sync)(2),  # ty: ignore[invalid-await]
    ) == (4, 4)


def test_durable_step_inside_foreign_async_workflow():
    Durable.launch()

    @Durable.step(name=unique_name("foreign-sync"))
    def sync_double(value: int) -> int:
        return value * 2

    @Durable.step(name=unique_name("foreign-async"))
    async def async_triple(value: int) -> int:
        return value * 3

    @DBOS.workflow(name=unique_name("foreign-async-flow"))
    async def host(value: int) -> int:
        return await sync_double(value) + await async_triple(value)  # ty: ignore[invalid-await]

    assert DBOS.start_workflow(host, 2).get_result() == 10


def test_async_managed_workflow_steps_and_failure():
    Durable.launch()

    @Durable.step(name=unique_name("managed-sync"))
    def sync_step(value: int) -> int:
        return value

    @Durable.step(name=unique_name("managed-async"))
    async def async_step(value: int) -> int:
        return value

    @Durable.step(name=unique_name("managed-boom"))
    async def boom() -> int:
        raise RuntimeError("boom")

    @Durable.workflow(name=unique_name("async-steps"))
    async def main(*, value: int) -> int:
        await Durable.asleep(0)
        return await sync_step(value) + await async_step(value)  # ty: ignore[invalid-await]

    run = main.start(value=3)
    assert run.result() == 6
    assert EventType.TOOL_COMPLETED in [event.type for event in run.events()]

    @Durable.workflow(name=unique_name("async-failing"))
    async def failing() -> int:
        return await boom()

    failed = failing.start()
    with pytest.raises(AgentExecutionError, match="RuntimeError: boom"):
        failed.result()
    assert EventType.TOOL_FAILED in [event.type for event in failed.events()]


def test_async_human_question_and_approval():
    Durable.launch()

    @Durable.workflow(name=unique_name("async-ask"))
    async def asker() -> str:
        return await Human.ask("Which color?", choices=["red", "blue"])

    run = asker.start()
    pending = wait_for_pending(run)
    assert pending[0].message == "Which color?"
    run.respond(pending[0].id, answer="blue")
    assert run.result() == "blue"

    def deploy(env: str) -> str:
        return f"deployed {env}"

    async def allow(*_args: Any, **_kwargs: Any) -> bool:
        return True

    @Durable.workflow(name=unique_name("async-approve"))
    async def gated() -> str:
        return await Human(deploy, when=allow)("prod")

    run2 = gated.start()
    pending2 = wait_for_pending(run2)
    pending2[0].approve()
    assert run2.result() == "deployed prod"

    @Durable.workflow(name=unique_name("async-reject"))
    async def rejected() -> object:
        return await Human(deploy)("prod")

    run3 = rejected.start()
    pending3 = wait_for_pending(run3)
    pending3[0].reject(reason="no")
    assert run3.result()["status"] == "rejected"

    @Durable.workflow(name=unique_name("async-skip"))
    async def skipped() -> object:
        return await Human(deploy, when=lambda *_a, **_k: False)("dev")

    assert skipped.start().result() == "deployed dev"

    @Durable.workflow(name=unique_name("async-approve-plain"))
    async def plain_approval() -> bool:
        return await Human.approve("ok?")

    run4 = plain_approval.start()
    pending4 = wait_for_pending(run4)
    pending4[0].approve()
    assert run4.result() is True


def test_async_human_timeout():
    Durable.launch()

    @Durable.workflow(name=unique_name("async-timeout"))
    async def ask() -> str:
        return await Human.ask("q", timeout=0)

    run = ask.start()
    with pytest.raises(AgentExecutionError, match="HumanTimeout"):
        run.result()


async def test_async_human_prompts_outside_workflow(monkeypatch):
    monkeypatch.setattr(human_module, "_can_prompt", lambda: True)

    monkeypatch.setattr("builtins.input", lambda _prompt: "y")
    assert await Human.approve("ok?") is True
    monkeypatch.setattr("builtins.input", lambda _prompt: "n")
    assert await Human.approve("ok?") is False
    monkeypatch.setattr("builtins.input", lambda _prompt: "blue")
    assert await Human.ask("color?") == "blue"


def test_async_durable_tool_with_approval():
    Durable.launch()

    @Durable.tool(approval=True)
    async def increment(value: int) -> int:
        return value + 1

    @Durable.workflow(name=unique_name("async-approval-tool"))
    async def main() -> int:
        return await increment(1)

    run = main.start()
    pending = wait_for_pending(run)
    pending[0].approve()
    assert run.result() == 2


async def test_async_pause_and_sleep_guards():
    Durable.launch()

    with pytest.raises(DurableError, match="pause_point_async"):
        Durable.pause_point()
    await Durable.asleep(0)

    @Durable.workflow(name=unique_name("async-sleep-guard"))
    async def bad_sleep() -> None:
        Durable.sleep(0)

    with pytest.raises(AgentExecutionError, match="asleep"):
        bad_sleep.start().result()

    @Durable.step(name=unique_name("async-asleep-in-step"))
    def step_sleep() -> None:
        asyncio.run(Durable.asleep(0))

    @Durable.workflow(name=unique_name("async-asleep-step-flow"))
    async def step_flow() -> None:
        await step_sleep()  # ty: ignore[invalid-await]

    with pytest.raises(AgentExecutionError, match="workflow level"):
        step_flow.start().result()


@pytest.fixture
def queued_agent(direct_answers_lm, launched_runtime):
    return Durable(
        dspy.Predict("question -> answer"),
        name=unique_name("async-enqueue"),
        queue=unique_name("async-agent-queue"),
    )


@pytest.fixture
def queued_worker(direct_answers_lm, launched_runtime):
    @Durable.worker(queue=unique_name("async-worker-queue"))
    def work(value: int) -> int:
        return value + 1

    return work


async def test_async_enqueue_for_agents_and_workers(queued_agent, queued_worker):
    assert (
        await queued_agent.aenqueue(question="?")
    ).result().answer == "Sunny in Paris"
    assert (await queued_worker.aenqueue(value=1)).result() == 2


def test_durable_step_inside_foreign_workflow():
    Durable.launch()

    @Durable.step(name=unique_name("foreign-step"))
    def double(value: int) -> int:
        """Double a value."""
        return value * 2

    @DBOS.workflow(name=unique_name("foreign-flow"))
    def host(value: int) -> int:
        return double(value)

    assert DBOS.start_workflow(host, 3).get_result() == 6


def test_conditional_tool_approval_outside_workflow(monkeypatch):
    monkeypatch.setattr(human_module, "_can_prompt", lambda: True)
    monkeypatch.setattr("builtins.input", lambda _prompt: "n")
    calls: list[str] = []

    def deploy(environment: str) -> str:
        """Deploy."""
        calls.append(environment)
        return f"deployed {environment}"

    guarded = Durable.tool(deploy, approval=lambda environment: environment == "prod")
    assert guarded(environment="dev") == "deployed dev"
    assert guarded(environment="prod")["status"] == "rejected"
    assert calls == ["dev"]


def test_human_tools_wraps_a_collection():
    def first() -> str:
        return "first"

    def second() -> str:
        return "second"

    wrapped = Human.tools([first, second], when=lambda: False)
    assert [item() for item in wrapped] == ["first", "second"]
    assert all(item.__name__ in {"first", "second"} for item in wrapped)


def test_tool_keyword_names_do_not_collide_with_wrapper_options():
    @Durable.tool
    def identify(name: str, retries: int, retry_on: str) -> tuple[str, int, str]:
        return name, retries, retry_on

    assert identify(name="Ada", retries=2, retry_on="failure") == ("Ada", 2, "failure")

    @Durable.workflow(name=unique_name("tool-keywords"))
    def workflow() -> tuple[str, int, str]:
        return identify(name="Ada", retries=2, retry_on="failure")

    assert workflow() == ("Ada", 2, "failure")


def test_factory_recovery_callbacks_belong_to_each_module():
    callbacks: list[Any] = []

    @Durable.agent(name=unique_name("factory-isolation"))
    def factory():
        def recover() -> None:
            pass

        callbacks.append(recover)

        @Durable.tool(recover=recover)
        def lookup() -> str:
            """Look up a value."""
            return "ok"

        class Module(dspy.Module):
            def __init__(self) -> None:
                super().__init__()
                self.tools = {"lookup": dspy.Tool(lookup)}

        return Module()

    first = factory._module_for_run()
    second = factory._module_for_run()
    assert vars(first)["__durable_recovery_callbacks__"] == [callbacks[-2]]
    assert vars(second)["__durable_recovery_callbacks__"] == [callbacks[-1]]


def test_worker_retries_are_rejected_instead_of_ignored():
    with pytest.raises(DurableError, match="workflow retries are not supported"):
        Durable.worker(lambda: None, name=unique_name("worker-retries"), retries=3)


def test_dspy_tool_keyword_names_do_not_collide():
    def identify(name: str, retries: int, retry_on: str) -> str:
        """Identify an item."""
        return f"{name}:{retries}:{retry_on}"

    wrapped = Durable.tool(dspy.Tool(identify))
    assert wrapped(name="Ada", retries=2, retry_on="failure") == "Ada:2:failure"


def test_unserializable_tool_result_fails_explicitly():
    import threading

    @Durable.tool
    def get_lock() -> Any:
        return threading.Lock()

    @Durable.workflow(name=unique_name("unserializable-output"))
    def workflow() -> Any:
        return get_lock()

    with pytest.raises(Exception, match="cannot serialize"):
        workflow()
