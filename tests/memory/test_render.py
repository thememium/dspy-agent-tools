"""Tests for dspy_agent_tools.memory.render."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

from dspy_agent_tools.memory.render import (
    deleted_text,
    not_found_text,
    record_data,
    records_data,
    render_history,
    render_record,
    render_records,
)

from .helpers import FakeRecord


class _LegacyModel:
    def dict(self) -> Any:
        return {"id": "legacy", "content": "old-style"}


class _DumpModel:
    def model_dump(self, mode: str = "python") -> dict[str, Any]:
        assert mode == "json"
        return {"id": "dump", "content": "new-style"}


def test_record_data_converts_supported_shapes():
    assert record_data({"id": "dict", "content": "x"}) == {
        "id": "dict",
        "content": "x",
    }
    assert record_data(_DumpModel()) == {"id": "dump", "content": "new-style"}
    assert record_data(_LegacyModel()) == {"id": "legacy", "content": "old-style"}
    assert record_data(SimpleNamespace(id="vars")) == {"id": "vars"}


def test_records_data_converts_sequences():
    records = [{"id": "a"}, FakeRecord(id="b", content="B")]

    data = records_data(records)

    assert [item["id"] for item in data] == ["a", "b"]


def test_render_records_empty_and_singular():
    assert render_records([]) == "No memories found."
    assert render_records([], heading="Extracted", empty="Nothing.") == "Nothing."

    text = render_records([FakeRecord(id="a", content="A", memory_type="preference")])

    assert text.startswith("Found 1 memory\n\n")
    assert "[1] preference" in text
    assert "ID: a" in text
    assert "A" in text
    assert "relevance" not in text


def test_render_records_formats_scores_links_and_none_content():
    records = [
        FakeRecord(
            id="a",
            content="alpha",
            memory_type="procedural",
            relevance_score=0.94,
            replaces_id="old",
        ),
        FakeRecord(
            id="b",
            content=None,
            memory_type="",
            relevance_score=True,
        ),
        FakeRecord(id="c", content="gamma", relevance_score="bad"),
    ]

    text = render_records(records)

    assert text.startswith("Found 3 memories\n\n")
    assert "[1] procedural | relevance: 0.94" in text
    assert "Replaces: old" in text
    assert "[2] memory" in text
    assert "[3] semantic" in text
    assert "relevance: 0.94" in text
    assert "relevance: True" not in text
    assert "relevance: bad" not in text
    assert text.count("ID: ") == 3


def test_render_record_includes_optional_sections():
    record = FakeRecord(
        id="a",
        content="alpha",
        memory_type="procedural",
        metadata={"source": "chat"},
        scope={"project": "demo"},
        relevance_score=0.5,
        replaces_id="old",
        is_active=False,
    )

    text = render_record(record)

    assert text.splitlines() == [
        "Type: procedural",
        "ID: a",
        "Relevance: 0.50",
        "alpha",
        'Metadata: {"source": "chat"}',
        'Scope: {"project": "demo"}',
        "Replaces: old",
        "Status: inactive",
    ]


def test_render_record_omits_empty_optional_sections():
    text = render_record({"id": "x", "content": "hello"})

    assert text == "Type: memory\nID: x\nhello"


def test_render_history_empty_and_versions():
    assert render_history([], "missing") == "No memory history found for missing."

    records = [
        FakeRecord(id="new", content="new", is_active=True, replaces_id="old"),
        {"id": "old", "content": "old", "memory_type": "semantic", "is_active": False},
    ]

    text = render_history(records, "new")

    assert text.startswith("History for new (2 versions)\n\n")
    assert "[1] semantic | active" in text
    assert "[2] semantic | inactive" in text
    assert "Replaces: old" in text


def test_render_history_omits_missing_status():
    text = render_history(
        [{"id": "old", "content": "old", "memory_type": "semantic"}], "old"
    )

    assert "[1] semantic\nID: old\nold" in text
    assert "active" not in text


def test_not_found_and_deleted_text():
    assert not_found_text("abc") == "Memory not found: abc"
    assert deleted_text("abc") == "Deleted memory abc"
