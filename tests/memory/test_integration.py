"""Integration tests against the real local LanceDB memory SDK."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace
from typing import Any, cast

import pytest

pytest.importorskip("dspy_lancedb_memory")

import dspy

from dspy_agent_tools import MemoryStore, Patch, Toolbox

from ..helpers import react_submit
from .helpers import by_name


class QA(dspy.Signature):
    question: str = dspy.InputField()
    answer: str = dspy.OutputField()


EMBEDDINGS = {
    "alpha project uses uv": [1.0, 0.0, 0.0],
    "alpha project uses uv always": [0.99, 0.01, 0.0],
    "beta project uses pip": [0.0, 1.0, 0.0],
    "alpha": [1.0, 0.0, 0.0],
    "beta": [0.0, 1.0, 0.0],
}


def _embed(text: str) -> list[float]:
    return EMBEDDINGS.get(text, [0.0, 0.0, 1.0])


def _make(
    tmp_path: Any,
    monkeypatch: pytest.MonkeyPatch,
    **kwargs: Any,
) -> MemoryStore:
    options: dict[str, Any] = {
        "user_id": "edward",
        "uri": str(tmp_path / "memory"),
        "table_name": "memories",
        "embedding_lm": SimpleNamespace(model="test-embedding-model"),
        "embedding_dim": 3,
        "use_reconciler": False,
    }
    options.update(kwargs)
    store = MemoryStore(**options)
    monkeypatch.setattr(type(store._backend), "_embed", staticmethod(_embed))
    return store


def test_real_store_round_trip(tmp_path, monkeypatch):
    store = _make(tmp_path, monkeypatch, mode="structured", allow_delete=True)

    saved = cast(Any, store.save("alpha project uses uv", metadata={"source": "chat"}))
    assert saved["id"]
    assert saved["content"] == "alpha project uses uv"

    got = cast(Any, store.get(saved["id"]))
    assert got["content"] == "alpha project uses uv"

    results = cast(Any, store.search("alpha", memory_type="semantic"))
    assert any(row["id"] == saved["id"] for row in results)

    listed = cast(Any, store.list_memories())
    assert [row["id"] for row in listed] == [saved["id"]]

    updated = cast(Any, store.update(saved["id"], "alpha project uses uv always"))
    assert updated["replaces_id"] == saved["id"]
    assert updated["content"] == "alpha project uses uv always"

    history = cast(Any, store.history(saved["id"]))
    assert [row["id"] for row in history] == [updated["id"], saved["id"]]

    deleted = cast(Any, store.delete(updated["id"]))
    assert deleted["deleted"] is True
    assert deleted["is_active"] is False
    assert cast(Any, store.search("alpha")) == []


def test_real_store_tools_work_sync_and_async(tmp_path, monkeypatch):
    store = _make(tmp_path, monkeypatch, mode="structured")
    tools = by_name(store)

    assert tools["memory_search"](query="alpha") == []

    async def run() -> Any:
        return await tools["memory_save"].acall(content="alpha project uses uv")

    result = asyncio.run(run())
    assert result["content"] == "alpha project uses uv"


def test_scope_and_user_isolation_with_real_store(tmp_path, monkeypatch):
    alpha = _make(
        tmp_path,
        monkeypatch,
        mode="structured",
        scope={"project": "alpha"},
        allow_delete=True,
    )
    beta = _make(
        tmp_path,
        monkeypatch,
        mode="structured",
        scope={"project": "beta"},
        allow_delete=True,
    )
    other_user = _make(
        tmp_path,
        monkeypatch,
        user_id="someone-else",
        mode="structured",
        scope={"project": "alpha"},
        allow_delete=True,
    )

    saved = cast(Any, alpha.save("alpha project uses uv", memory_type="semantic"))
    memory_id = saved["id"]

    assert cast(Any, beta.get(memory_id)) is None
    assert cast(Any, other_user.get(memory_id)) is None
    assert cast(Any, beta.update(memory_id, "hacked")) == {
        "error": "Memory not found",
        "memory_id": memory_id,
    }
    assert cast(Any, other_user.delete(memory_id)) == {
        "error": "Memory not found",
        "memory_id": memory_id,
    }
    assert cast(Any, alpha.get(memory_id))["content"] == "alpha project uses uv"
    assert cast(Any, beta.list_memories()) == []
    assert cast(Any, other_user.list_memories()) == []


def test_global_store_omits_user_id_and_is_isolated_from_user_stores(
    tmp_path, monkeypatch
):
    global_a = _make(tmp_path, monkeypatch, user_id=None, mode="structured")
    saved = cast(Any, global_a.save("alpha project uses uv"))
    memory_id = saved["id"]

    global_b = _make(tmp_path, monkeypatch, user_id=None, mode="structured")
    scoped = _make(tmp_path, monkeypatch, user_id="edward", mode="structured")

    assert global_b.user_id is None
    assert cast(Any, global_b.get(memory_id))["content"] == "alpha project uses uv"
    assert [row["id"] for row in cast(Any, global_b.search("alpha"))] == [memory_id]
    assert [row["id"] for row in cast(Any, global_b.list_memories())] == [memory_id]
    assert cast(Any, scoped.get(memory_id)) is None
    assert cast(Any, scoped.search("alpha")) == []
    assert cast(Any, scoped.list_memories()) == []


def test_read_only_store_exposes_read_tools_and_uses_existing_data(
    tmp_path, monkeypatch
):
    writer = _make(tmp_path, monkeypatch, mode="structured")
    saved = cast(Any, writer.save("alpha project uses uv"))

    readonly = _make(tmp_path, monkeypatch, mode="structured", read_only=True)
    assert [tool.name for tool in readonly] == [
        "memory_search",
        "memory_get",
        "memory_list",
        "memory_history",
    ]
    assert cast(Any, readonly.get(saved["id"]))["content"] == "alpha project uses uv"
    # Application-directed use is still possible through the bound store.
    assert len(readonly.store.list_memories()) == 1


def test_dimension_mismatch_refuses_to_drop_data(tmp_path, monkeypatch):
    store = _make(tmp_path, monkeypatch, mode="structured")
    saved = cast(Any, store.save("alpha project uses uv"))

    with pytest.raises(ValueError, match="vector dimension"):
        MemoryStore(
            user_id="edward",
            uri=str(tmp_path / "memory"),
            table_name="memories",
            embedding_lm=SimpleNamespace(model="test-embedding-model"),
            embedding_dim=2,
        )

    assert cast(Any, store.get(saved["id"]))["content"] == "alpha project uses uv"


def test_patch_toolbox_and_sandbox_integration(tmp_path, monkeypatch):
    store = _make(tmp_path, monkeypatch, mode="structured", name_prefix="kb")
    agent = dspy.ReAct(QA, tools=[])

    Patch(agent, tools=store)

    names = set(cast(Any, agent.tools))
    assert "kb_search" in names
    instructions = cast(Any, agent.react.signature).instructions
    assert "## Persistent Memory" in instructions

    box = Toolbox(store)
    assert {tool.name for tool in box} == set(by_name(store))

    from dspy_agent_tools import Sandbox

    sandboxed = Sandbox(store, sandbox=object(), path=tmp_path)
    assert sandboxed.host_tools == frozenset(by_name(store))


def test_real_extract_uses_sdk_extraction(tmp_path, monkeypatch):
    from dspy_lancedb_memory import store as sdk_store
    from dspy_lancedb_memory.models import MemoryItem

    store = _make(tmp_path, monkeypatch, mode="structured", use_reconciler=False)

    class DummyExtractor:
        def __init__(self, signature=None):
            self.signature = signature

        def __call__(self, messages):
            assert messages == [{"role": "user", "content": "I learned to run ty."}]
            return type(
                "Prediction",
                (),
                {
                    "memories": [
                        MemoryItem(content="Lesson from chat", type="lesson"),
                    ]
                },
            )()

    monkeypatch.setattr(sdk_store, "MemoryExtractor", DummyExtractor)

    results = cast(Any, store.extract("I learned to run ty."))

    assert len(results) == 1
    assert results[0]["content"] == "Lesson from chat"
    assert results[0]["memory_type"] == "lesson"


def test_infer_inputs_from_history_ignores_non_mapping_entries():
    from dspy_agent_tools.memory.tools import _infer_inputs_from_history

    result = SimpleNamespace(history=SimpleNamespace(messages=[object()]))
    assert _infer_inputs_from_history(result, ["question"]) == {}


def test_remember_run_uses_dspy_signature_and_prediction(tmp_path, monkeypatch):
    from dspy_lancedb_memory import store as sdk_store
    from dspy_lancedb_memory.models import MemoryItem

    store = _make(tmp_path, monkeypatch, mode="structured", use_reconciler=False)
    captured: dict[str, Any] = {}

    class DummyExtractor:
        def __init__(self, signature=None):
            self.signature = signature

        def __call__(self, messages):
            captured["messages"] = messages
            return SimpleNamespace(
                memories=[MemoryItem(content="Lesson from run", type="lesson")]
            )

    monkeypatch.setattr(sdk_store, "MemoryExtractor", DummyExtractor)

    class QA(dspy.Signature):
        question: str = dspy.InputField()
        answer: str = dspy.OutputField()

    program = dspy.Predict(QA)
    from dspy.utils.dummies import DummyLM

    with dspy.context(
        lm=DummyLM([{"answer": "Use uv instead of pip."}]),
        trace=[],
    ):
        result = program(question="Which package manager should I use?")
        records = cast(Any, store.remember_run(program, result))

    assert captured["messages"] == [
        {"role": "user", "content": "question: Which package manager should I use?"},
        {"role": "assistant", "content": "answer: Use uv instead of pip."},
    ]
    assert records[0]["content"] == "Lesson from run"


def test_remember_run_infers_react_inputs_from_trace(tmp_path, monkeypatch):
    from dspy.utils.dummies import DummyLM
    from dspy_lancedb_memory import store as sdk_store
    from dspy_lancedb_memory.models import MemoryItem

    store = _make(tmp_path, monkeypatch, mode="structured", use_reconciler=False)
    captured: list[Any] = []

    class DummyExtractor:
        def __init__(self, signature=None):
            self.signature = signature

        def __call__(self, messages):
            captured.append(messages)
            return SimpleNamespace(
                memories=[MemoryItem(content="React lesson", type="lesson")]
            )

    monkeypatch.setattr(sdk_store, "MemoryExtractor", DummyExtractor)
    lm = DummyLM([react_submit(answer="final answer")])

    with dspy.context(lm=lm, trace=[]):
        agent = dspy.ReAct(QA, tools=[])
        result = agent(question="What should we remember?")
        records = cast(Any, store.remember_run(agent, result))

    assert captured == [
        [
            {"role": "user", "content": "question: What should we remember?"},
            {"role": "assistant", "content": "answer: final answer"},
        ]
    ]
    assert records[0]["content"] == "React lesson"
