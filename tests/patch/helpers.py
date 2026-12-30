"""Shared signatures and helpers for the patch tests."""

from pathlib import Path
from typing import Any

import dspy

SKILLS = Path(__file__).parents[1] / "fixtures" / "skills"


class QA(dspy.Signature):
    question: str = dspy.InputField()
    answer: str = dspy.OutputField()


#: The tools DSPy's ReAct adds by itself: ``finish`` through 3.4, ``submit`` on 3.5+.
REACT_INTERNAL = frozenset(dspy.ReAct(QA, tools=[]).tools)


def react_instructions(agent: Any) -> str:
    return agent.react.signature.instructions


def rlm_instructions(agent: Any) -> str:
    action = getattr(agent.generate_action, "_orig", agent.generate_action)
    return action.signature.instructions
