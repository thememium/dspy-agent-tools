"""Tests for dspy_agent_tools.memory.store."""

from __future__ import annotations

import sys
from types import SimpleNamespace
from typing import Any

import pytest

from dspy_agent_tools.memory import store as memory_store
from dspy_agent_tools.memory.store import (
    _build_reranker,
    _field,
    _load_sdk,
    create_backend,
    memory_owns,
    normalize_scope,
    scope_matches,
)


class _ScopeModel:
    def model_dump(self, mode: str = "python") -> dict[str, Any]:
        assert mode == "json"
        return {"tenant": "acme"}


class _BadDumpModel:
    def model_dump(self, mode: str = "python") -> list[int]:
        assert mode == "json"
        return [1]


class _ToDictModel:
    def to_dict(self) -> dict[str, Any]:
        return {"region": "us"}


def test_load_sdk_imports_and_reports_install_hint(monkeypatch):
    Store, Reranker = _load_sdk()

    assert Store.__name__ == "LanceDSPyMemoryStore"
    assert Reranker.__name__ == "LiteLLMReranker"

    monkeypatch.setitem(sys.modules, "dspy_lancedb_memory.store", None)
    with pytest.raises(ImportError, match="dspy-lancedb-memory"):
        _load_sdk()


def test_normalize_scope_accepts_none_mapping_and_models():
    assert normalize_scope(None) == {}
    assert normalize_scope({"a": 1}) == {"a": 1}
    assert normalize_scope(_ScopeModel()) == {"tenant": "acme"}
    assert normalize_scope(_ToDictModel()) == {"region": "us"}


def test_normalize_scope_rejects_invalid_values():
    with pytest.raises(TypeError, match="mapping or pydantic model"):
        normalize_scope(object())
    with pytest.raises(TypeError, match="mapping or pydantic model"):
        normalize_scope(_BadDumpModel())
    with pytest.raises(ValueError, match="non-empty strings"):
        normalize_scope({"": 1})
    with pytest.raises(ValueError, match="non-empty strings"):
        normalize_scope({1: 1})
    with pytest.raises(TypeError, match="JSON-serializable"):
        normalize_scope({"bad": {1, 2}})


def test_build_reranker_none_string_instance_and_lm():
    class Reranker:
        def __init__(self, **kwargs: Any) -> None:
            self.kwargs = kwargs

    assert _build_reranker(Reranker, None) is None
    assert _build_reranker(Reranker, "cohere/rerank").kwargs == {
        "model": "cohere/rerank",
        "column": "content",
    }

    existing = SimpleNamespace(rerank_vector=lambda: None)
    assert _build_reranker(Reranker, existing) is existing

    lm = SimpleNamespace(
        model="openrouter/cohere/rerank",
        kwargs={"api_base": "http://base", "api_key": "secret"},
    )
    built = _build_reranker(Reranker, lm)
    assert built.kwargs == {
        "model": "openrouter/cohere/rerank",
        "column": "content",
        "api_base": "http://base",
        "api_key": "secret",
    }

    plain = SimpleNamespace(model="plain-model", kwargs={"api_base": "", "api_key": ""})
    assert _build_reranker(Reranker, plain).kwargs == {
        "model": "plain-model",
        "column": "content",
    }
    assert _build_reranker(Reranker, SimpleNamespace(model="m")).kwargs == {
        "model": "m",
        "column": "content",
    }
    assert _build_reranker(
        Reranker, SimpleNamespace(model="m", kwargs="bad")
    ).kwargs == {
        "model": "m",
        "column": "content",
    }


def test_build_reranker_rejects_invalid_configuration():
    class Reranker:
        pass

    with pytest.raises(ValueError, match="must not be empty"):
        _build_reranker(Reranker, "   ")
    with pytest.raises(TypeError, match="model string"):
        _build_reranker(Reranker, object())
    with pytest.raises(TypeError, match="model string"):
        _build_reranker(Reranker, SimpleNamespace(model=123))


def test_create_backend_uses_per_instance_configuration(monkeypatch):
    calls: dict[str, Any] = {}

    class Store:
        def __init__(self, **kwargs: Any) -> None:
            calls.update(kwargs)

    class Reranker:
        def __init__(self, **kwargs: Any) -> None:
            calls["reranker_kwargs"] = kwargs

    monkeypatch.setattr(memory_store, "_load_sdk", lambda: (Store, Reranker))

    backend, reranker = create_backend(
        uri="db",
        table_name="mem",
        extraction_lm="extract",
        embedding_lm="embed",
        embedding_dim=3,
        reranker_lm="cohere/rerank",
        rerank_limit_multiplier=7,
    )

    assert isinstance(backend, Store)
    assert reranker is not None
    assert calls["uri"] == "db"
    assert calls["table_name"] == "mem"
    assert calls["extraction_lm"] == "extract"
    assert calls["embedding_lm"] == "embed"
    assert calls["embedding_dim"] == 3
    assert calls["rerank_limit_multiplier"] == 7
    assert calls["reranker"] is reranker
    assert calls["reranker_kwargs"] == {"model": "cohere/rerank", "column": "content"}


def test_scope_matches_nested_lists_and_scalars():
    assert scope_matches({}, {})
    assert scope_matches({"tenant": "a"}, {"tenant": "a"})
    assert not scope_matches({"tenant": "a"}, {"tenant": "b"})
    assert not scope_matches({}, {"tenant": "a"})
    assert not scope_matches({"tenant": "a"}, {"other": "a"})

    assert scope_matches({"nested": {"a": 1, "b": 2}}, {"nested": {"a": 1}})
    assert not scope_matches({"nested": {"a": 1}}, {"nested": {"b": 2}})
    assert not scope_matches({"nested": "flat"}, {"nested": {"a": 1}})
    assert scope_matches({"env": "prod"}, {"env": ["prod", "stage"]})
    assert scope_matches({"env": "prod"}, {"env": ("prod",)})
    assert scope_matches({"env": "prod"}, {"env": {"prod"}})
    assert not scope_matches({"env": "dev"}, {"env": ["prod"]})


def test_field_reads_mappings_and_objects():
    assert _field({"id": "x"}, "id") == "x"
    assert _field({"id": "x"}, "missing", "default") == "default"
    assert _field(SimpleNamespace(id="y"), "id") == "y"
    assert _field(SimpleNamespace(), "missing", "default") == "default"


def test_memory_owns_checks_every_bound_dimension():
    record = {
        "user_id": "edward",
        "session_id": "s1",
        "conversation_id": "c1",
        "scope": {"project": "alpha", "nested": {"a": 1}},
    }

    assert memory_owns(
        record,
        user_id="edward",
        session_id="",
        conversation_id="",
        scope={},
    )
    assert memory_owns(
        record,
        user_id="edward",
        session_id="s1",
        conversation_id="c1",
        scope={"project": "alpha"},
    )
    assert not memory_owns(
        record, user_id="other", session_id="", conversation_id="", scope={}
    )
    assert not memory_owns(
        record, user_id="edward", session_id="s2", conversation_id="", scope={}
    )
    assert not memory_owns(
        record, user_id="edward", session_id="", conversation_id="c2", scope={}
    )
    assert not memory_owns(
        record,
        user_id="edward",
        session_id="",
        conversation_id="",
        scope={"project": "beta"},
    )
    assert not memory_owns(
        {"user_id": "edward", "scope": "flat"},
        user_id="edward",
        session_id="",
        conversation_id="",
        scope={"project": "alpha"},
    )
    assert not memory_owns(
        {"user_id": "edward", "scope": {"project": "alpha"}},
        user_id="edward",
        session_id="",
        conversation_id="",
        scope={"project": {"nested": 1}},
    )
    assert memory_owns(
        {"user_id": "edward"},
        user_id="edward",
        session_id="",
        conversation_id="",
        scope={},
    )
