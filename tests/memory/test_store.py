"""Tests for dspy_agent_tools.memory.store."""

from __future__ import annotations

import sys
from types import SimpleNamespace
from typing import Any

import pytest

from dspy_agent_tools.memory import store as memory_store
from dspy_agent_tools.memory.store import (
    _build_reranker,
    _embedding_key,
    _extraction_key,
    _field,
    _freeze,
    _load_sdk,
    _reranker_key,
    _uri_key,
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


@pytest.fixture(autouse=True)
def _clear_backend_cache():
    memory_store._clear_backend_cache()
    yield
    memory_store._clear_backend_cache()


def test_create_backend_reuses_per_storage_and_model_config(monkeypatch):
    calls: list[dict[str, Any]] = []

    class Store:
        def __init__(self, **kwargs: Any) -> None:
            calls.append(kwargs)

    class Reranker:
        def __init__(self, **kwargs: Any) -> None:
            self.kwargs = kwargs

    monkeypatch.setattr(memory_store, "_load_sdk", lambda: (Store, Reranker))
    embedding = SimpleNamespace(
        model="embed", kwargs={"api_base": "http://base", "api_key": "secret"}
    )

    first = create_backend(
        uri="db",
        table_name="mem",
        extraction_lm="extract",
        embedding_lm=embedding,
        embedding_dim=3,
        reranker_lm=None,
        rerank_limit_multiplier=10,
    )
    second = create_backend(
        uri="db",
        table_name="mem",
        extraction_lm="extract",
        embedding_lm=SimpleNamespace(
            model="embed", kwargs={"api_base": "http://base", "api_key": "secret"}
        ),
        embedding_dim=3,
        reranker_lm=None,
        rerank_limit_multiplier=10,
    )
    assert first[0] is second[0]
    assert len(calls) == 1

    other = create_backend(
        uri="db",
        table_name="mem",
        extraction_lm="extract",
        embedding_lm=SimpleNamespace(model="other-embed"),
        embedding_dim=3,
        reranker_lm=None,
        rerank_limit_multiplier=10,
    )
    assert other[0] is not first[0]
    assert len(calls) == 2


def test_memory_stores_share_backend_but_keep_dynamic_scope(monkeypatch):
    from dspy_agent_tools import MemoryStore

    class Backend:
        def __init__(self, **kwargs: Any) -> None:
            self.kwargs = kwargs

        def with_scope(self, **kwargs: Any) -> Any:
            return SimpleNamespace(backend=self, **kwargs)

    class Reranker:
        pass

    monkeypatch.setattr(memory_store, "_load_sdk", lambda: (Backend, Reranker))
    alpha = MemoryStore(
        user_id="alpha",
        uri="db",
        table_name="mem",
        embedding_lm=SimpleNamespace(model="embed"),
        embedding_dim=3,
        scope={"project": "alpha"},
        session_id="s1",
        limit=5,
    )
    beta = MemoryStore(
        user_id="beta",
        uri="db",
        table_name="mem",
        embedding_lm=SimpleNamespace(model="embed"),
        embedding_dim=3,
        scope={"project": "beta"},
        session_id="s2",
        limit=10,
    )

    assert alpha._backend is beta._backend
    assert alpha.store is not beta.store
    assert alpha.store.user_id == "alpha"
    assert beta.store.user_id == "beta"
    assert alpha.store.session_id == "s1"
    assert beta.store.session_id == "s2"
    assert alpha.store.scope == {"project": "alpha"}
    assert beta.store.scope == {"project": "beta"}
    assert alpha.limit == 5
    assert beta.limit == 10


def test_late_extraction_lm_rebinds_without_mutating_shared_backend(monkeypatch):
    import dspy

    from dspy_agent_tools import MemoryStore

    created: list[Any] = []

    class Backend:
        def __init__(self, **kwargs: Any) -> None:
            self.kwargs = kwargs
            self._extraction_lm = kwargs["extraction_lm"]
            created.append(self)

        def with_scope(self, **kwargs: Any) -> Any:
            return SimpleNamespace(backend=self, **kwargs)

    class Reranker:
        pass

    monkeypatch.setattr(memory_store, "_load_sdk", lambda: (Backend, Reranker))
    with dspy.context(lm=None):
        alpha = MemoryStore(
            user_id="alpha",
            uri="db",
            table_name="mem",
            embedding_lm=SimpleNamespace(model="embed"),
            embedding_dim=3,
        )
        beta = MemoryStore(
            user_id="beta",
            uri="db",
            table_name="mem",
            embedding_lm=SimpleNamespace(model="embed"),
            embedding_dim=3,
        )
    assert alpha._backend is beta._backend
    original = alpha._backend

    lm = object()
    with dspy.context(lm=lm):
        alpha._refresh_extraction_lm()

    assert original._extraction_lm is None
    assert beta._backend is original
    assert alpha._backend is not original
    assert alpha._backend._extraction_lm is lm
    assert len(created) == 2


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


def test_freeze_handles_containers_and_unhashable_values():
    class Unhashable:
        __hash__ = None  # type: ignore[assignment]

    obj = Unhashable()
    assert _freeze([1, (2, 3)]) == (1, (2, 3))
    assert _freeze({2, 1}) == ("1", "2")
    assert _freeze({"a": [1]}) == (("a", (1,)),)
    assert _freeze(obj) == repr(obj)
    assert _freeze(5) == 5


def test_model_keys_handle_objects_and_callbacks():
    assert _embedding_key(None) is None
    bad_embedding = SimpleNamespace(model=123)
    assert _embedding_key(bad_embedding) == ("object", id(bad_embedding))

    callbacks = SimpleNamespace(model="m", callbacks=["cb"])
    assert _extraction_key(callbacks) == ("object", id(callbacks))
    with_kwargs = SimpleNamespace(model="m", kwargs={"api_base": "base"})
    assert _extraction_key(with_kwargs) == ("lm", "m", (("api_base", "base"),))
    plain_extract = SimpleNamespace(model="m", kwargs="bad")
    assert _extraction_key(plain_extract) == ("lm", "m", None)
    assert _extraction_key(SimpleNamespace(model="m")) == ("lm", "m", None)

    existing = SimpleNamespace(rerank_vector=lambda: None)
    assert _reranker_key(existing) == ("object", id(existing))
    bad_reranker = SimpleNamespace(model=123)
    assert _reranker_key(bad_reranker) == ("object", id(bad_reranker))
    lm = SimpleNamespace(model="m", kwargs={"api_base": "base", "api_key": "key"})
    assert _reranker_key(lm) == ("lm", "m", "base", "key")
    assert _reranker_key(SimpleNamespace(model="m")) == ("lm", "m", None, None)
    assert _reranker_key(SimpleNamespace(model="m", kwargs="bad")) == (
        "lm",
        "m",
        None,
        None,
    )


def test_uri_key_normalizes_paths_and_passes_uris():
    from pathlib import Path

    assert _uri_key("s3://bucket/table") == "s3://bucket/table"
    assert _uri_key("relative-db") == str(Path("relative-db").resolve())
    assert _uri_key(Path("relative-db")) == str(Path("relative-db").resolve())
    assert _uri_key(42) == repr(42)


def test_create_backend_returns_entry_inserted_concurrently(monkeypatch):
    existing_backend = object()
    existing = (existing_backend, None)

    class RacingCache(dict):
        def __init__(self) -> None:
            super().__init__()
            self.lookups = 0

        def get(self, key: Any, default: Any = None) -> Any:
            self.lookups += 1
            return None if self.lookups == 1 else existing

        def move_to_end(self, key: Any) -> None:
            pass

    class Store:
        def __init__(self, **kwargs: Any) -> None:
            pass

    class Reranker:
        pass

    monkeypatch.setattr(memory_store, "_load_sdk", lambda: (Store, Reranker))
    monkeypatch.setattr(memory_store, "_BACKEND_CACHE", RacingCache())

    result = create_backend(
        uri="db",
        table_name="mem",
        extraction_lm=None,
        embedding_lm=None,
        embedding_dim=None,
        reranker_lm=None,
        rerank_limit_multiplier=10,
    )
    assert result is existing


def test_create_backend_evicts_oldest_past_cache_limit(monkeypatch):
    class Store:
        def __init__(self, **kwargs: Any) -> None:
            pass

    class Reranker:
        pass

    monkeypatch.setattr(memory_store, "_load_sdk", lambda: (Store, Reranker))
    monkeypatch.setattr(memory_store, "_BACKEND_CACHE_MAX", 1)

    first = create_backend(
        uri="db",
        table_name="one",
        extraction_lm=None,
        embedding_lm=None,
        embedding_dim=None,
        reranker_lm=None,
        rerank_limit_multiplier=10,
    )
    second = create_backend(
        uri="db",
        table_name="two",
        extraction_lm=None,
        embedding_lm=None,
        embedding_dim=None,
        reranker_lm=None,
        rerank_limit_multiplier=10,
    )
    assert first[0] is not second[0]
    assert len(memory_store._BACKEND_CACHE) == 1
