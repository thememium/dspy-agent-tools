"""Shared runtime for durable tests.

DBOS owns a process-wide singleton, so every test in this directory shares one
SQLite system database and one launched runtime. Agent names are unique per
test because DBOS workflow names are global.
"""

from __future__ import annotations

import uuid
from collections.abc import Generator

import dspy
import pytest

from dspy_agent_tools import Durable

from .helpers import KeyedLM

_DIRECT_ANSWERS = {
    "[[ ## answer ## ]]": {"reasoning": "direct", "answer": "Sunny in Paris"},
    "next_tool_name": {
        "next_thought": "done",
        "next_tool_name": "finish",
        "next_tool_args": {},
    },
}


@pytest.fixture
def direct_answers_lm():
    lm = KeyedLM(_DIRECT_ANSWERS)
    dspy.configure(lm=lm)
    return lm


@pytest.fixture
def no_lm():
    dspy.configure(lm=None)


@pytest.fixture
def launched_runtime():
    Durable.launch()


@pytest.fixture(scope="session", autouse=True)
def durable_runtime(tmp_path_factory: pytest.TempPathFactory) -> Generator[str]:
    path = tmp_path_factory.mktemp("durable") / "db.sqlite"
    name = f"dt-{uuid.uuid4().hex[:10]}"
    Durable.configure(
        name=name,
        database_url=f"sqlite:///{path}",
        log_level="WARNING",
    )
    yield name
    Durable.shutdown()


def unique_name(prefix: str) -> str:
    return f"{prefix}-{uuid.uuid4().hex[:8]}"
