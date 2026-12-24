"""Fakes for testing the memory adapter without a database or an LLM."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

from dspy_agent_tools import MemoryStore


class FakeRecord:
    def __init__(
        self,
        *,
        id: str,
        content: Any,
        memory_type: str = "semantic",
        user_id: str = "edward",
        session_id: str = "",
        conversation_id: str = "",
        metadata: dict[str, Any] | None = None,
        scope: dict[str, Any] | None = None,
        relevance_score: Any = None,
        replaces_id: str | None = None,
        is_active: bool = True,
    ) -> None:
        self.id = id
        self.content = content
        self.memory_type = memory_type
        self.user_id = user_id
        self.session_id = session_id
        self.conversation_id = conversation_id
        self.metadata = metadata or {}
        self.scope = scope or {}
        self.relevance_score = relevance_score
        self.replaces_id = replaces_id
        self.is_active = is_active
        self.created_at = "2026-01-01T00:00:00+00:00"
        self.updated_at = "2026-01-01T00:00:00+00:00"

    def model_dump(self, mode: str = "python") -> dict[str, Any]:
        assert mode == "json"
        return {
            "id": self.id,
            "content": self.content,
            "memory_type": self.memory_type,
            "user_id": self.user_id,
            "session_id": self.session_id,
            "conversation_id": self.conversation_id,
            "metadata": dict(self.metadata),
            "scope": dict(self.scope),
            "relevance_score": self.relevance_score,
            "replaces_id": self.replaces_id,
            "is_active": self.is_active,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
        }


class FakeBoundStore:
    def __init__(self, backend: FakeBackend, bound: dict[str, Any]) -> None:
        self.backend = backend
        self.bound = bound
        self.calls: list[tuple[str, dict[str, Any]]] = []

    def search_memories(self, **kwargs: Any) -> list[Any]:
        self.calls.append(("search_memories", kwargs))
        return list(self.backend.search_results)

    def list_memories(self, **kwargs: Any) -> list[Any]:
        self.calls.append(("list_memories", kwargs))
        return list(self.backend.list_results)

    def upsert_memory(self, **kwargs: Any) -> Any:
        self.calls.append(("upsert_memory", kwargs))
        return self.backend.saved_record

    def upsert_memories(self, **kwargs: Any) -> list[Any]:
        self.calls.append(("upsert_memories", kwargs))
        return list(self.backend.extract_results)


class FakeBackend:
    def __init__(self) -> None:
        self.records: dict[str, FakeRecord] = {}
        self.search_results: list[FakeRecord] = []
        self.list_results: list[FakeRecord] = []
        self.extract_results: list[FakeRecord] = []
        self.saved_record = FakeRecord(id="saved-1", content="saved")
        self.history_override: list[Any] | None = None
        self.bound: FakeBoundStore | None = None
        self.bound_args: dict[str, Any] = {}
        self.updated: list[tuple[str, str]] = []
        self.deleted: list[str] = []
        self.update_creates_replacement = True

    def with_scope(self, **kwargs: Any) -> FakeBoundStore:
        self.bound_args = kwargs
        self.bound = FakeBoundStore(self, kwargs)
        return self.bound

    def get_memory(
        self, *, memory_id: str, include_inactive: bool = False
    ) -> FakeRecord | None:
        record = self.records.get(memory_id)
        if record is None:
            return None
        if not include_inactive and not record.is_active:
            return None
        return record

    def update_memory(self, *, memory_id: str, content: str) -> None:
        self.updated.append((memory_id, content))
        if not self.update_creates_replacement:
            return
        old = self.records.get(memory_id)
        if old is None:
            return
        replacement = FakeRecord(
            id=f"{memory_id}-next",
            content=content,
            memory_type=old.memory_type,
            user_id=old.user_id,
            session_id=old.session_id,
            conversation_id=old.conversation_id,
            metadata=dict(old.metadata),
            scope=dict(old.scope),
            replaces_id=memory_id,
        )
        old.is_active = False
        self.records[replacement.id] = replacement

    def get_memory_history(self, *, memory_id: str) -> list[Any]:
        if self.history_override is not None:
            return list(self.history_override)
        chain_ids: list[str] = []
        current: str | None = memory_id
        while current and current in self.records and current not in chain_ids:
            chain_ids.append(current)
            current = self.records[current].replaces_id
        changed = True
        while changed:
            changed = False
            known = set(chain_ids)
            for record_id, record in self.records.items():
                if record_id not in known and record.replaces_id in known:
                    chain_ids.insert(0, record_id)
                    changed = True
        return [self.records[record_id] for record_id in chain_ids]

    def delete_memory(self, *, memory_id: str) -> None:
        self.deleted.append(memory_id)
        record = self.records.get(memory_id)
        if record is not None:
            record.is_active = False


def build_memory(
    monkeypatch: Any,
    *,
    reranker: Any = None,
    backend: FakeBackend | None = None,
    **kwargs: Any,
) -> tuple[MemoryStore, FakeBackend, dict[str, Any]]:
    backend = backend or FakeBackend()
    captured: dict[str, Any] = {}

    def fake_create_backend(**config: Any) -> tuple[FakeBackend, Any]:
        captured.update(config)
        return backend, reranker

    monkeypatch.setattr(
        "dspy_agent_tools.memory.tools.create_backend", fake_create_backend
    )
    options: dict[str, Any] = {
        "user_id": "edward",
        "embedding_lm": SimpleNamespace(model="embed-lm"),
    }
    options.update(kwargs)
    return MemoryStore(**options), backend, captured


def by_name(tools: Any) -> dict[str, Any]:
    return {tool.name: tool for tool in tools}
