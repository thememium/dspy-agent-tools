"""Tests for dspy_agent_tools.memory.tools."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any, cast

import pytest

from dspy_agent_tools import MemoryStore
from dspy_agent_tools.memory import MemoryStore as ExportedMemoryStore
from dspy_agent_tools.memory.tools import _format_value, _resolve_embedding_lm

from .helpers import FakeRecord, build_memory, by_name

DEFAULT_TOOLS = [
    "memory_search",
    "memory_get",
    "memory_list",
    "memory_save",
    "memory_update",
    "memory_history",
]


def test_package_export_is_same_class():
    assert ExportedMemoryStore is MemoryStore


class TestConstruction:
    def test_default_tool_surface_and_configuration(self, monkeypatch):
        reranker = object()
        extraction_lm = SimpleNamespace(model="extract-lm")
        embedding_lm = SimpleNamespace(model="embed-lm")
        store, backend, captured = build_memory(
            monkeypatch,
            uri="db",
            table_name="facts",
            extraction_lm=extraction_lm,
            embedding_lm=embedding_lm,
            embedding_dim=3,
            reranker_lm="cohere/rerank",
            reranker=reranker,
            session_id="session-1",
            conversation_id="conv-1",
            scope={"project": "alpha"},
            query_type="vector",
            limit=8,
            rerank_limit_multiplier=4,
            min_relevance_score=0.2,
            refine_factor=2,
            similarity_threshold=0.7,
            skip_threshold=0.9,
            use_reconciler=False,
            mode="structured",
            name_prefix="user_memory",
        )

        assert [tool.name for tool in store] == [
            f"user_memory_{suffix}"
            for suffix in (
                "search",
                "get",
                "list",
                "save",
                "update",
                "history",
            )
        ]
        assert captured == {
            "uri": "db",
            "table_name": "facts",
            "extraction_lm": extraction_lm,
            "embedding_lm": embedding_lm,
            "embedding_dim": 3,
            "reranker_lm": "cohere/rerank",
            "rerank_limit_multiplier": 4,
        }
        assert backend.bound_args == {
            "user_id": "edward",
            "session_id": "session-1",
            "conversation_id": "conv-1",
            "scope": {"project": "alpha"},
        }
        assert store.store is backend.bound
        assert store.user_id == "edward"
        assert store.session_id == "session-1"
        assert store.conversation_id == "conv-1"
        assert store.scope == {"project": "alpha"}
        assert store.uri == "db"
        assert store.table_name == "facts"
        assert store.mode == "structured"
        assert store.name_prefix == "user_memory"
        assert store.limit == 8
        assert store.query_type == "vector"
        assert store.use_reranker is True
        assert store.reranker is reranker
        assert store.rerank_limit_multiplier == 4
        assert store.min_relevance_score == 0.2
        assert store.refine_factor == 2
        assert store.similarity_threshold == 0.7
        assert store.skip_threshold == 0.9
        assert store.use_reconciler is False
        assert store.read_only is False
        assert store.allow_extract is False
        assert store.allow_delete is False

    def test_user_id_is_optional_and_defaults_to_global_scope(self, monkeypatch):
        store, backend, _ = build_memory(monkeypatch, user_id=None)

        assert store.user_id is None
        assert backend.bound_args["user_id"] == "__global__"

    def test_model_strings_become_dspy_lm(self, monkeypatch):
        store, _, captured = build_memory(
            monkeypatch,
            extraction_lm="openrouter/openai/gpt-oss-120b",
            embedding_lm="openrouter/openai/text-embedding-3-small",
        )

        assert captured["extraction_lm"].model == "openrouter/openai/gpt-oss-120b"
        assert (
            captured["embedding_lm"].model == "openrouter/openai/text-embedding-3-small"
        )
        assert store.extraction_lm is captured["extraction_lm"]
        with pytest.raises(ValueError, match="embedding_lm"):
            build_memory(monkeypatch, embedding_lm="   ")
        with pytest.raises(ValueError, match="extraction_lm"):
            build_memory(monkeypatch, extraction_lm="")

    def test_openrouter_embeddings_use_openai_compatible_endpoint(self, monkeypatch):
        monkeypatch.setenv("OPENROUTER_API_KEY", "or-key")
        _, _, captured = build_memory(
            monkeypatch,
            embedding_lm="openrouter/openai/text-embedding-3-small",
        )

        embedding_lm = captured["embedding_lm"]
        assert embedding_lm.model == "openrouter/openai/text-embedding-3-small"
        assert embedding_lm.kwargs["api_base"] == "https://openrouter.ai/api/v1"
        assert embedding_lm.kwargs["api_key"] == "or-key"

    def test_missing_embedding_lm_raises(self, monkeypatch):
        with pytest.raises(ValueError, match="embedding_lm is required"):
            build_memory(monkeypatch, embedding_lm=None)

    def test_explicit_openrouter_embedding_lm_gets_missing_endpoint(self, monkeypatch):
        import dspy

        monkeypatch.setenv("OPENROUTER_API_KEY", "or-key")
        lm = dspy.LM("openrouter/openai/text-embedding-3-small")
        _, _, captured = build_memory(monkeypatch, embedding_lm=lm)

        resolved = captured["embedding_lm"]
        assert resolved is not lm
        assert resolved.model == lm.model
        assert resolved.kwargs["api_base"] == "https://openrouter.ai/api/v1"
        assert resolved.kwargs["api_key"] == "or-key"
        assert "api_base" not in lm.kwargs

    def test_non_openrouter_embedding_string_has_no_endpoint_options(self, monkeypatch):
        monkeypatch.delenv("OPENROUTER_API_BASE", raising=False)
        monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
        _, _, captured = build_memory(
            monkeypatch,
            embedding_lm="openai/text-embedding-3-small",
        )

        kwargs = captured["embedding_lm"].kwargs
        assert "api_base" not in kwargs
        assert "api_key" not in kwargs

    def test_explicit_openrouter_lm_keeps_its_own_endpoint_and_key(self, monkeypatch):
        class FakeLM:
            def __init__(self, model, kwargs):
                self.model = model
                self.kwargs = dict(kwargs)

            def copy(self, **kwargs):
                return FakeLM(self.model, {**self.kwargs, **kwargs})

        monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
        with_api_base = FakeLM(
            "openrouter/openai/text-embedding-3-small",
            {"api_base": "https://custom/v1"},
        )
        assert _resolve_embedding_lm(with_api_base) is with_api_base

        monkeypatch.setenv("OPENROUTER_API_KEY", "or-key")
        resolved = _resolve_embedding_lm(with_api_base)
        assert resolved is not with_api_base
        assert resolved.kwargs == {
            "api_base": "https://custom/v1",
            "api_key": "or-key",
        }

        with_base_url = FakeLM(
            "openrouter/openai/text-embedding-3-small",
            {"base_url": "https://proxy/v1"},
        )
        resolved = _resolve_embedding_lm(with_base_url)
        assert resolved.kwargs == {
            "base_url": "https://proxy/v1",
            "api_base": "https://proxy/v1",
            "api_key": "or-key",
        }

        with_api_key = FakeLM(
            "openrouter/openai/text-embedding-3-small",
            {"api_key": "own-key"},
        )
        resolved = _resolve_embedding_lm(with_api_key)
        assert resolved.kwargs == {
            "api_key": "own-key",
            "api_base": "https://openrouter.ai/api/v1",
        }

        without_copy = SimpleNamespace(
            model="openrouter/openai/text-embedding-3-small", kwargs={}
        )
        assert _resolve_embedding_lm(without_copy) is without_copy

    def test_tool_schemas_have_expected_parameters(self, monkeypatch):
        store, _, _ = build_memory(monkeypatch, mode="structured", allow_extract=True)
        tools = by_name(store)

        assert list(tools["memory_search"].args) == [
            "query",
            "memory_type",
            "limit",
            "metadata_filter",
        ]
        assert list(tools["memory_get"].args) == ["memory_id"]
        assert list(tools["memory_list"].args) == [
            "memory_type",
            "limit",
            "metadata_filter",
        ]
        assert list(tools["memory_save"].args) == [
            "content",
            "memory_type",
            "metadata",
        ]
        assert list(tools["memory_extract"].args) == [
            "text",
            "memory_type",
            "metadata",
        ]
        assert list(tools["memory_update"].args) == ["memory_id", "content"]
        assert list(tools["memory_history"].args) == ["memory_id"]
        assert "Search persistent memories" in str(tools["memory_search"].desc)

    def test_extract_is_opt_in(self, monkeypatch):
        default, _, _ = build_memory(monkeypatch)
        assert "memory_extract" not in by_name(default)
        assert [tool.name for tool in default] == DEFAULT_TOOLS

        opted_in, _, _ = build_memory(monkeypatch, allow_extract=True)
        assert "memory_extract" in by_name(opted_in)

    def test_delete_is_opt_in(self, monkeypatch):
        store, _, _ = build_memory(monkeypatch, allow_delete=True)

        assert [tool.name for tool in store][-1] == "memory_delete"
        assert len(store) == len(DEFAULT_TOOLS) + 1

    def test_read_only_omits_every_write_tool(self, monkeypatch):
        store, _, _ = build_memory(monkeypatch, read_only=True, allow_delete=True)

        assert [tool.name for tool in store] == [
            "memory_search",
            "memory_get",
            "memory_list",
            "memory_history",
        ]

    def test_empty_prefix_uses_bare_names(self, monkeypatch):
        store, _, _ = build_memory(monkeypatch, name_prefix="")

        assert [tool.name for tool in store] == [
            "search",
            "get",
            "list",
            "save",
            "update",
            "history",
        ]

    def test_use_reranker_defaults_follow_configuration(self, monkeypatch):
        without, _, _ = build_memory(monkeypatch)
        assert without.use_reranker is False

        reranker = object()
        default, _, _ = build_memory(monkeypatch, reranker=reranker)
        assert default.use_reranker is True

        disabled, _, _ = build_memory(
            monkeypatch, reranker=reranker, use_reranker=False
        )
        assert disabled.use_reranker is False

        enabled, _, _ = build_memory(monkeypatch, use_reranker=True)
        assert enabled.use_reranker is True

    def test_default_extraction_lm_uses_active_dspy_lm(self, monkeypatch):
        import dspy

        lm = object()
        with dspy.context(lm=lm):
            store, _, captured = build_memory(monkeypatch)

        assert captured["extraction_lm"] is lm
        assert store.extraction_lm is lm

    def test_default_extraction_lm_resolves_a_late_dspy_configure(self, monkeypatch):
        import dspy

        with dspy.context(lm=None):
            store, backend, captured = build_memory(monkeypatch, mode="structured")
        assert store.extraction_lm is None
        assert captured["extraction_lm"] is None

        lm = object()
        with dspy.context(lm=lm):
            store.extract("remember this")

        assert store.extraction_lm is lm
        assert captured["extraction_lm"] is lm
        assert not hasattr(backend, "_extraction_lm")

    def test_explicit_extraction_lm_is_not_overridden(self, monkeypatch):
        import dspy

        explicit = object()
        store, backend, _ = build_memory(
            monkeypatch, mode="structured", extraction_lm=explicit
        )

        with dspy.context(lm=object()):
            store.save("remember this")

        assert store.extraction_lm is explicit
        assert not hasattr(backend, "_extraction_lm")

    def test_scope_model_is_normalized(self, monkeypatch):
        class ScopeModel:
            def model_dump(self, mode: str = "python") -> dict[str, Any]:
                assert mode == "json"
                return {"tenant": "acme"}

        store, backend, _ = build_memory(monkeypatch, scope=ScopeModel())

        assert store.scope == {"tenant": "acme"}
        assert backend.bound_args["scope"] == {"tenant": "acme"}

    def test_rejects_invalid_configuration(self, monkeypatch):
        with pytest.raises(ValueError, match="user_id"):
            build_memory(monkeypatch, user_id="")
        with pytest.raises(ValueError, match="user_id"):
            build_memory(monkeypatch, user_id=123)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="Unknown mode"):
            build_memory(monkeypatch, mode="tools")  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="Unknown query_type"):
            build_memory(monkeypatch, query_type="sql")  # type: ignore[arg-type]
        for limit in (0, -1, True, "5"):
            with pytest.raises(ValueError, match="limit"):
                build_memory(monkeypatch, limit=limit)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="rerank_limit_multiplier"):
            build_memory(monkeypatch, rerank_limit_multiplier=0)
        with pytest.raises(ValueError, match="embedding_dim"):
            build_memory(monkeypatch, embedding_dim=0)
        with pytest.raises(ValueError, match="refine_factor"):
            build_memory(monkeypatch, refine_factor=0)
        with pytest.raises(ValueError, match="similarity_threshold"):
            build_memory(monkeypatch, similarity_threshold=1.1)
        with pytest.raises(ValueError, match="skip_threshold"):
            build_memory(monkeypatch, skip_threshold=-0.1)
        with pytest.raises(ValueError, match="min_relevance_score"):
            build_memory(monkeypatch, min_relevance_score=-0.1)
        with pytest.raises(ValueError, match="uri"):
            build_memory(monkeypatch, uri="")
        with pytest.raises(ValueError, match="table_name"):
            build_memory(monkeypatch, table_name="")
        with pytest.raises(TypeError, match="name_prefix"):
            build_memory(monkeypatch, name_prefix=123)
        with pytest.raises(ValueError, match="valid Python identifiers"):
            build_memory(monkeypatch, name_prefix="sk-")
        with pytest.raises(TypeError, match="scope must be"):
            build_memory(monkeypatch, scope=object())


class TestSearch:
    def test_default_mode_returns_structured_records(self, monkeypatch):
        store, backend, _ = build_memory(monkeypatch)
        backend.search_results = [FakeRecord(id="a", content="alpha")]
        backend.records["a"] = backend.search_results[0]

        assert store.mode == "structured"
        result = cast(Any, store.search("alpha"))
        assert isinstance(result, list)
        assert result[0]["id"] == "a"
        assert isinstance(store.get("a"), dict)

    def test_code_mode_returns_records_and_passes_options(self, monkeypatch):
        store, backend, _ = build_memory(
            monkeypatch,
            mode="structured",
            limit=7,
            query_type="hybrid",
            use_reranker=True,
            min_relevance_score=0.3,
            refine_factor=3,
        )
        backend.search_results = [
            FakeRecord(id="a", content="alpha", relevance_score=0.9)
        ]

        result = cast(
            Any,
            store.search(
                "alpha",
                memory_type="procedural",
                limit=2,
                metadata_filter={"source": "chat"},
            ),
        )

        assert result[0]["id"] == "a"
        assert result[0]["relevance_score"] == 0.9
        assert backend.bound is not None
        assert backend.bound.calls == [
            (
                "search_memories",
                {
                    "query": "alpha",
                    "memory_type": "procedural",
                    "limit": 2,
                    "metadata_filter": {"source": "chat"},
                    "query_type": "hybrid",
                    "use_reranker": True,
                    "min_relevance_score": 0.3,
                    "refine_factor": 3,
                },
            )
        ]

    def test_default_limit_comes_from_constructor(self, monkeypatch):
        store, backend, _ = build_memory(monkeypatch, mode="structured", limit=9)

        assert store.search("alpha") == []
        assert backend.bound is not None
        assert backend.bound.calls[0][1]["limit"] == 9

    def test_string_mode_returns_readable_text(self, monkeypatch):
        store, backend, _ = build_memory(monkeypatch, mode="string")
        backend.search_results = [
            FakeRecord(
                id="a39d",
                content="Use DBOS durable workflows for long-running agents.",
                memory_type="procedural",
                relevance_score=0.94,
            ),
            FakeRecord(
                id="b671",
                content="Prefer lightweight wrappers and minimal dependencies.",
                memory_type="preference",
                relevance_score=0.89,
            ),
        ]

        text = cast(Any, store.search("durable workflows"))

        assert text.startswith("Found 2 memories\n\n")
        assert "[1] procedural | relevance: 0.94" in text
        assert "ID: a39d" in text
        assert "[2] preference | relevance: 0.89" in text

    def test_empty_results(self, monkeypatch):
        structured_store, _, _ = build_memory(monkeypatch, mode="structured")
        string_store, _, _ = build_memory(monkeypatch, mode="string")

        assert structured_store.search("missing") == []
        assert string_store.search("missing") == "No memories found."

    def test_validates_query_filter_and_limit(self, monkeypatch):
        store, _, _ = build_memory(monkeypatch)

        with pytest.raises(ValueError, match="query"):
            store.search("")
        with pytest.raises(TypeError, match="metadata_filter"):
            store.search("q", metadata_filter=cast(Any, ["bad"]))
        with pytest.raises(ValueError, match="limit"):
            store.search("q", limit=0)
        with pytest.raises(ValueError, match="limit"):
            store.search("q", limit=True)  # type: ignore[arg-type]

    async def test_tool_works_from_event_loop(self, monkeypatch):
        store, backend, _ = build_memory(monkeypatch, mode="structured")
        backend.search_results = [FakeRecord(id="a", content="alpha")]
        tool = by_name(store)["memory_search"]

        result = await tool.acall(query="alpha")

        assert result[0]["id"] == "a"

    def test_tool_works_from_sync_code(self, monkeypatch):
        store, backend, _ = build_memory(monkeypatch, mode="structured")
        backend.search_results = [FakeRecord(id="a", content="alpha")]

        result = by_name(store)["memory_search"](query="alpha")

        assert result[0]["id"] == "a"


class TestToolInvocation:
    def test_every_tool_wrapper_delegates(self, monkeypatch):
        store, backend, _ = build_memory(
            monkeypatch, mode="structured", allow_extract=True, allow_delete=True
        )
        backend.records["m1"] = FakeRecord(id="m1", content="alpha")
        backend.list_results = [FakeRecord(id="m1", content="alpha")]
        backend.extract_results = [FakeRecord(id="m2", content="beta")]
        backend.search_results = [FakeRecord(id="m1", content="alpha")]
        tools = by_name(store)

        assert tools["memory_get"](memory_id="m1")["id"] == "m1"
        assert tools["memory_save"](content="delta")["id"] == "saved-1"
        assert tools["memory_list"]()[0]["id"] == "m1"
        assert tools["memory_extract"](text="beta")[0]["id"] == "m2"
        assert tools["memory_update"](memory_id="m1", content="new")["id"] == "m1-next"
        assert tools["memory_history"](memory_id="m1-next")[0]["id"] == "m1-next"

        # the original id is inactive now, so recreate one for delete
        backend.records["m3"] = FakeRecord(id="m3", content="gamma")
        assert tools["memory_delete"](memory_id="m3")["deleted"] is True


class TestGet:
    def test_returns_owned_record_in_both_modes(self, monkeypatch):
        structured_store, backend, _ = build_memory(monkeypatch, mode="structured")
        string_store, _, _ = build_memory(monkeypatch, mode="string", backend=backend)
        record = FakeRecord(
            id="m1",
            content="alpha",
            scope={"project": "alpha"},
            metadata={"source": "chat"},
        )
        backend.records["m1"] = record

        code_result = cast(Any, structured_store.get("m1"))
        search_result = string_store.get("m1")

        assert code_result["id"] == "m1"
        assert isinstance(search_result, str)
        assert "ID: m1" in search_result
        assert "alpha" in search_result
        assert 'Scope: {"project": "alpha"}' in search_result

    def test_missing_and_not_owned_records(self, monkeypatch):
        structured_store, backend, _ = build_memory(
            monkeypatch, mode="structured", scope={"project": "alpha"}
        )
        string_store, _, _ = build_memory(
            monkeypatch, mode="string", scope={"project": "alpha"}, backend=backend
        )
        backend.records["other"] = FakeRecord(
            id="other",
            content="secret",
            scope={"project": "beta"},
        )

        assert structured_store.get("missing") is None
        assert structured_store.get("other") is None
        assert string_store.get("missing") == "Memory not found: missing"
        assert string_store.get("other") == "Memory not found: other"

    def test_invalid_id(self, monkeypatch):
        store, _, _ = build_memory(monkeypatch)

        with pytest.raises(ValueError, match="memory_id"):
            store.get("")
        with pytest.raises(ValueError, match="memory_id"):
            store.get("   ")


class TestList:
    def test_code_and_search_modes(self, monkeypatch):
        structured_store, backend, _ = build_memory(monkeypatch, mode="structured")
        string_store, _, _ = build_memory(monkeypatch, mode="string", backend=backend)
        backend.list_results = [FakeRecord(id="a", content="alpha")]

        records = cast(
            Any,
            structured_store.list_memories(
                memory_type="semantic", limit=5, metadata_filter={"tag": "x"}
            ),
        )
        text = string_store.list_memories()

        assert records[0]["id"] == "a"
        assert isinstance(text, str)
        assert "Found 1 memory" in text
        assert "ID: a" in text
        assert structured_store.store.calls[0] == (
            "list_memories",
            {
                "memory_type": "semantic",
                "limit": 5,
                "metadata_filter": {"tag": "x"},
            },
        )

    def test_default_limit_and_validation(self, monkeypatch):
        store, backend, _ = build_memory(monkeypatch, mode="structured")

        assert store.list_memories() == []
        assert backend.bound is not None
        assert backend.bound.calls[0][1]["limit"] == 20
        with pytest.raises(TypeError, match="metadata_filter"):
            store.list_memories(metadata_filter=cast(Any, "bad"))
        with pytest.raises(ValueError, match="limit"):
            store.list_memories(limit=0)
        with pytest.raises(ValueError, match="limit"):
            store.list_memories(limit=True)


class TestSaveAndExtract:
    def test_save_code_mode_passes_reconciliation_options(self, monkeypatch):
        store, backend, _ = build_memory(
            monkeypatch,
            mode="structured",
            similarity_threshold=0.7,
            skip_threshold=0.9,
            use_reconciler=False,
        )

        result = cast(
            Any,
            store.save(
                "Remember this",
                memory_type="preference",
                metadata={"source": "chat"},
            ),
        )

        assert result["id"] == "saved-1"
        assert backend.bound is not None
        assert backend.bound.calls == [
            (
                "upsert_memory",
                {
                    "content": "Remember this",
                    "memory_type": "preference",
                    "metadata": {"source": "chat"},
                    "similarity_threshold": 0.7,
                    "skip_threshold": 0.9,
                    "use_reconciler": False,
                },
            )
        ]

    def test_save_search_mode_defaults(self, monkeypatch):
        store, backend, _ = build_memory(monkeypatch, mode="string")

        result = store.save("Remember this")

        assert isinstance(result, str)
        assert "saved-1" in result
        assert backend.bound is not None
        assert backend.bound.calls[0][1]["memory_type"] == "semantic"
        assert backend.bound.calls[0][1]["metadata"] is None
        assert backend.bound.calls[0][1]["use_reconciler"] is False

    def test_extract_code_and_search_mode(self, monkeypatch):
        structured_store, backend, _ = build_memory(
            monkeypatch,
            mode="structured",
            similarity_threshold=0.7,
            skip_threshold=0.9,
            use_reconciler=False,
        )
        string_store, _, _ = build_memory(monkeypatch, mode="string", backend=backend)
        backend.extract_results = [
            FakeRecord(id="e1", content="one", memory_type="lesson")
        ]

        records = cast(
            Any,
            structured_store.extract(
                "long text",
                memory_type="lesson",
                metadata={"source": "turn"},
            ),
        )
        text = string_store.extract("long text")

        assert records[0]["id"] == "e1"
        assert isinstance(text, str)
        assert text.startswith("Extracted 1 memory\n\n")
        assert "ID: e1" in text
        assert structured_store.store.calls[0] == (
            "upsert_memories",
            {
                "contents": [{"role": "user", "content": "long text"}],
                "extract": True,
                "memory_type": "lesson",
                "metadata": {"source": "turn"},
                "similarity_threshold": 0.7,
                "skip_threshold": 0.9,
                "use_reconciler": False,
            },
        )

    def test_extract_empty_results_text(self, monkeypatch):
        store, _, _ = build_memory(monkeypatch, mode="string")

        assert store.extract("nothing useful") == "No memories extracted."

    def test_write_validation(self, monkeypatch):
        store, _, _ = build_memory(monkeypatch)

        with pytest.raises(ValueError, match="content"):
            store.save("")
        with pytest.raises(TypeError, match="metadata"):
            store.save("x", metadata=cast(Any, ["bad"]))
        with pytest.raises(ValueError, match="text"):
            store.extract("")
        with pytest.raises(TypeError, match="metadata"):
            store.extract("x", metadata=cast(Any, "bad"))

    def test_read_only_blocks_writes(self, monkeypatch):
        store, _, _ = build_memory(monkeypatch, read_only=True)

        with pytest.raises(PermissionError, match="read-only"):
            store.save("x")
        with pytest.raises(PermissionError, match="read-only"):
            store.extract("x")
        with pytest.raises(PermissionError, match="read-only"):
            store.update("id", "x")
        with pytest.raises(PermissionError, match="read-only"):
            store.delete("id")


class _FakeSignature:
    def __init__(
        self,
        input_fields: dict[str, Any] | None = None,
        output_fields: dict[str, Any] | None = None,
    ) -> None:
        self.input_fields = (
            input_fields if input_fields is not None else {"question": None}
        )
        self.output_fields = (
            output_fields if output_fields is not None else {"answer": None}
        )


class _FakeProgram:
    def __init__(self, signature: _FakeSignature) -> None:
        self.signature = signature


class TestRememberRun:
    def test_formats_signature_fields_as_user_and_assistant_turns(self, monkeypatch):
        store, backend, _ = build_memory(
            monkeypatch,
            mode="structured",
            use_reconciler=False,
        )
        program = _FakeProgram(
            _FakeSignature(
                {"question": None, "context": None},
                {"answer": None, "reason": None},
            )
        )
        result = {
            "answer": "Use uv.",
            "reason": {"files": ["pyproject.toml"], "ok": True},
        }

        records = cast(
            Any,
            store.remember_run(
                program,
                result,
                question="Which package manager?",
                context=None,
                memory_type="lesson",
                metadata={"source": "run"},
            ),
        )

        assert records == []
        assert backend.bound is not None
        assert backend.bound.calls[0] == (
            "upsert_memories",
            {
                "contents": [
                    {
                        "role": "user",
                        "content": "question: Which package manager?\ncontext: None",
                    },
                    {
                        "role": "assistant",
                        "content": 'answer: Use uv.\nreason: {"files": ["pyproject.toml"], "ok": true}',
                    },
                ],
                "extract": True,
                "memory_type": "lesson",
                "metadata": {"source": "run"},
                "similarity_threshold": 0.85,
                "skip_threshold": 0.85,
                "use_reconciler": False,
            },
        )

    def test_accepts_inputs_mapping_and_signature_directly(self, monkeypatch):
        store, backend, _ = build_memory(monkeypatch, mode="structured")
        signature = _FakeSignature()

        assert (
            cast(
                Any,
                store.remember_run(signature, {"answer": "yes"}, {"question": "ok"}),
            )
            == []
        )
        assert backend.bound is not None
        assert backend.bound.calls[0][1]["contents"] == [
            {"role": "user", "content": "question: ok"},
            {"role": "assistant", "content": "answer: yes"},
        ]

    def test_result_shapes(self, monkeypatch):
        store, backend, _ = build_memory(monkeypatch, mode="structured")
        signature = _FakeSignature()

        store.remember_run(
            signature,
            SimpleNamespace(answer="attrs"),
            question="q",
        )
        store.remember_run(
            signature,
            SimpleNamespace(toDict=lambda: {"answer": "toDict"}),
            question="q",
        )
        store.remember_run(
            signature,
            SimpleNamespace(model_dump=lambda: {"answer": "model_dump"}),
            question="q",
        )
        store.remember_run(signature, "scalar", question="q")

        assert backend.bound is not None
        contents = [call[1]["contents"][1]["content"] for call in backend.bound.calls]
        assert contents == [
            "answer: attrs",
            "answer: toDict",
            "answer: model_dump",
            "answer: scalar",
        ]

    def test_empty_and_partial_signature_fields(self, monkeypatch):
        store, backend, _ = build_memory(monkeypatch, mode="structured")

        store.remember_run(
            _FakeSignature({}, {"answer": None}),
            {"answer": "only output"},
        )
        store.remember_run(
            _FakeSignature({"question": None}, {}),
            {},
            question="only input",
        )
        with pytest.raises(ValueError, match="at least one field"):
            store.remember_run(_FakeSignature({}, {}), {})

        assert backend.bound is not None
        assert backend.bound.calls[0][1]["contents"] == [
            {"role": "assistant", "content": "answer: only output"}
        ]
        assert backend.bound.calls[1][1]["contents"] == [
            {"role": "user", "content": "question: only input"}
        ]

    def test_search_mode_rendering(self, monkeypatch):
        store, backend, _ = build_memory(monkeypatch, mode="string")
        backend.extract_results = [FakeRecord(id="r1", content="lesson")]

        result = store.remember_run(_FakeSignature(), {"answer": "yes"}, question="ok")

        assert isinstance(result, str)
        assert "Extracted 1 memory" in result
        assert "ID: r1" in result

    def test_validation_and_read_only(self, monkeypatch):
        store, backend, _ = build_memory(monkeypatch, mode="structured")
        readonly, _, _ = build_memory(monkeypatch, read_only=True)

        with pytest.raises(TypeError, match="DSPy program or signature"):
            store.remember_run(object(), {"answer": "x"}, question="q")
        with pytest.raises(TypeError, match="inputs must be a mapping"):
            store.remember_run(
                _FakeSignature(),
                {"answer": "x"},
                cast(Any, "bad"),
            )
        with pytest.raises(ValueError, match="Missing input values"):
            store.remember_run(_FakeSignature(), {"answer": "x"})
        with pytest.raises(ValueError, match="missing signature output fields"):
            store.remember_run(_FakeSignature(), {"wrong": "x"}, question="q")
        with pytest.raises(ValueError, match="missing signature output fields"):
            store.remember_run(_FakeSignature(), None, question="q")
        with pytest.raises(TypeError, match="metadata"):
            store.remember_run(
                _FakeSignature(),
                {"answer": "x"},
                question="q",
                metadata=cast(Any, "bad"),
            )
        with pytest.raises(PermissionError, match="read-only"):
            readonly.remember_run(_FakeSignature(), {"answer": "x"}, question="q")
        assert backend.bound is not None
        assert backend.bound.calls == []

    def test_inputs_mapping_overrides_keyword_values(self, monkeypatch):
        store, backend, _ = build_memory(monkeypatch, mode="structured")

        store.remember_run(
            _FakeSignature({"a": None, "b": None}, {"out": None}),
            {"out": "x"},
            {"a": "mapped"},
            a="kw",
            b="kw-b",
        )

        assert backend.bound is not None
        assert backend.bound.calls[0][1]["contents"][0]["content"] == (
            "a: mapped\nb: kw-b"
        )

    def test_infers_missing_inputs_from_dspy_trace(self, monkeypatch):
        import dspy

        store, backend, _ = build_memory(monkeypatch, mode="structured")
        signature = _FakeSignature(
            {"question": None, "context": None},
            {"answer": None},
        )
        trace = [
            (
                None,
                {
                    "question": "from trace",
                    "context": "ctx",
                    "trajectory": "ignored",
                },
                SimpleNamespace(answer="final"),
            ),
            (None, {"question": "stale", "context": "stale"}, {"answer": "other"}),
            (None, {"question": "q", "context": "c"}, {"wrong": "answer"}),
            (None, "not-a-mapping", {"answer": "final"}),
            ("too-short",),
            "malformed",
        ]

        with dspy.context(trace=trace):
            store.remember_run(signature, {"answer": "final"})

        assert backend.bound is not None
        assert backend.bound.calls[0][1]["contents"][0]["content"] == (
            "question: from trace\ncontext: ctx"
        )

    def test_trace_inference_merges_with_explicit_inputs_and_handles_gaps(
        self, monkeypatch
    ):
        import dspy

        store, backend, _ = build_memory(monkeypatch, mode="structured")
        signature = _FakeSignature(
            {"question": None, "context": None},
            {"answer": None},
        )
        trace = [
            (
                None,
                {"question": "old question", "context": "trace context"},
                {"answer": "final"},
            )
        ]

        with dspy.context(trace=trace):
            store.remember_run(signature, {"answer": "final"}, question="explicit")

        assert backend.bound is not None
        assert backend.bound.calls[0][1]["contents"][0]["content"] == (
            "question: explicit\ncontext: trace context"
        )

        with (
            dspy.context(trace=[(None, {"question": "q"}, {"answer": "final"})]),
            pytest.raises(ValueError, match="Missing input values.*context"),
        ):
            store.remember_run(
                signature,
                {"answer": "final"},
                question="explicit",
            )

    def test_trace_inference_is_skipped_when_trace_is_missing(self, monkeypatch):
        import dspy

        store, _, _ = build_memory(monkeypatch, mode="structured")
        signature = _FakeSignature()

        with (
            dspy.context(trace=None),
            pytest.raises(ValueError, match="Missing input values"),
        ):
            store.remember_run(signature, {"answer": "final"})

        with (
            dspy.context(trace=[]),
            pytest.raises(ValueError, match="Missing input values"),
        ):
            store.remember_run(signature, {"answer": "final"})


def test_format_value_handles_scalars_containers_and_cycles():
    assert _format_value("text") == "text"
    assert _format_value(None) == "None"
    assert _format_value(True) == "True"
    assert _format_value(3) == "3"
    assert _format_value({"b": 2, "a": 1}) == '{"a": 1, "b": 2}'
    circular: list[Any] = []
    circular.append(circular)
    assert _format_value(circular) == str(circular)


class TestUpdate:
    def test_code_mode_updates_and_returns_replacement(self, monkeypatch):
        store, backend, _ = build_memory(
            monkeypatch,
            mode="structured",
            scope={"project": "alpha"},
        )
        backend.records["m1"] = FakeRecord(
            id="m1",
            content="old",
            scope={"project": "alpha"},
        )

        result = cast(Any, store.update("m1", "new"))

        assert backend.updated == [("m1", "new")]
        assert result["id"] == "m1-next"
        assert result["content"] == "new"
        assert result["replaces_id"] == "m1"

    def test_search_mode_update(self, monkeypatch):
        store, backend, _ = build_memory(monkeypatch, mode="string")
        backend.records["m1"] = FakeRecord(id="m1", content="old")

        result = store.update("m1", "new")

        assert isinstance(result, str)
        assert "new" in result
        assert "Replaces: m1" in result

    def test_missing_or_unowned_returns_error_without_writing(self, monkeypatch):
        structured_store, backend, _ = build_memory(
            monkeypatch, mode="structured", scope={"project": "alpha"}
        )
        string_store, _, _ = build_memory(
            monkeypatch, mode="string", scope={"project": "alpha"}, backend=backend
        )
        backend.records["other"] = FakeRecord(
            id="other",
            content="secret",
            scope={"project": "beta"},
        )

        code_result = structured_store.update("other", "changed")
        search_result = string_store.update("missing", "changed")

        assert code_result == {"error": "Memory not found", "memory_id": "other"}
        assert search_result == "Memory not found: missing"
        assert backend.updated == []
        assert backend.records["other"].content == "secret"

    def test_falls_back_when_replacement_history_is_unavailable(self, monkeypatch):
        store, backend, _ = build_memory(monkeypatch, mode="structured")
        existing = FakeRecord(id="m1", content="old")
        backend.records["m1"] = existing
        backend.update_creates_replacement = False
        backend.history_override = []

        assert cast(Any, store.update("m1", "new"))["id"] == "m1"

        inactive = FakeRecord(id="m2", content="old", is_active=False)
        backend.records["m2"] = FakeRecord(id="m2", content="old")
        backend.history_override = [inactive]

        assert cast(Any, store.update("m2", "new"))["is_active"] is False
        assert backend.history_override[0].is_active is False

    def test_validation(self, monkeypatch):
        store, _, _ = build_memory(monkeypatch)

        with pytest.raises(ValueError, match="memory_id"):
            store.update("", "new")
        with pytest.raises(ValueError, match="content"):
            store.update("m1", "")


class TestHistory:
    def test_returns_owned_versions_only(self, monkeypatch):
        store, backend, _ = build_memory(
            monkeypatch, mode="structured", scope={"project": "alpha"}
        )
        target = FakeRecord(
            id="m1",
            content="old",
            is_active=False,
            scope={"project": "alpha"},
        )
        newer = FakeRecord(
            id="m2",
            content="new",
            replaces_id="m1",
            scope={"project": "alpha"},
        )
        foreign = FakeRecord(
            id="m3",
            content="secret",
            scope={"project": "beta"},
        )
        backend.records["m1"] = target
        backend.history_override = [newer, target, foreign]

        result = cast(Any, store.history("m1"))

        assert [record["id"] for record in result] == ["m2", "m1"]

    def test_search_mode_formats_history(self, monkeypatch):
        store, backend, _ = build_memory(monkeypatch, mode="string")
        backend.records["m1"] = FakeRecord(id="m1", content="old", is_active=False)
        backend.history_override = [
            FakeRecord(id="m2", content="new", replaces_id="m1"),
            FakeRecord(id="m1", content="old", is_active=False),
        ]

        text = store.history("m1")

        assert isinstance(text, str)
        assert text.startswith("History for m1 (2 versions)")
        assert "| active" in text
        assert "| inactive" in text
        assert "Replaces: m1" in text

    def test_missing_or_unowned_returns_empty(self, monkeypatch):
        structured_store, backend, _ = build_memory(
            monkeypatch, mode="structured", scope={"project": "alpha"}
        )
        string_store, _, _ = build_memory(
            monkeypatch, mode="string", scope={"project": "alpha"}, backend=backend
        )
        backend.records["other"] = FakeRecord(
            id="other",
            content="secret",
            scope={"project": "beta"},
        )

        assert structured_store.history("missing") == []
        assert structured_store.history("other") == []
        assert string_store.history("missing") == "No memory history found for missing."

    def test_validation(self, monkeypatch):
        store, _, _ = build_memory(monkeypatch)

        with pytest.raises(ValueError, match="memory_id"):
            store.history("")


class TestDelete:
    def test_code_mode_deactivates_and_returns_status(self, monkeypatch):
        store, backend, _ = build_memory(
            monkeypatch, mode="structured", allow_delete=True
        )
        backend.records["m1"] = FakeRecord(id="m1", content="alpha")

        result = cast(Any, store.delete("m1"))

        assert backend.deleted == ["m1"]
        assert result["id"] == "m1"
        assert result["is_active"] is False
        assert result["deleted"] is True

    def test_search_mode_returns_message(self, monkeypatch):
        store, backend, _ = build_memory(monkeypatch, mode="string", allow_delete=True)
        backend.records["m1"] = FakeRecord(id="m1", content="alpha")

        assert store.delete("m1") == "Deleted memory m1"

    def test_missing_or_unowned_returns_error(self, monkeypatch):
        structured_store, backend, _ = build_memory(
            monkeypatch,
            mode="structured",
            allow_delete=True,
            scope={"project": "alpha"},
        )
        string_store, _, _ = build_memory(
            monkeypatch,
            mode="string",
            allow_delete=True,
            scope={"project": "alpha"},
            backend=backend,
        )
        backend.records["other"] = FakeRecord(
            id="other",
            content="secret",
            scope={"project": "beta"},
        )

        assert structured_store.delete("other") == {
            "error": "Memory not found",
            "memory_id": "other",
        }
        assert string_store.delete("missing") == "Memory not found: missing"
        assert backend.deleted == []
        assert backend.records["other"].is_active is True

    def test_permissions_and_validation(self, monkeypatch):
        disabled, _, _ = build_memory(monkeypatch)
        allowed, _, _ = build_memory(monkeypatch, allow_delete=True)
        read_only, _, _ = build_memory(monkeypatch, read_only=True, allow_delete=True)

        with pytest.raises(PermissionError, match="Deletion is disabled"):
            disabled.delete("m1")
        with pytest.raises(PermissionError, match="read-only"):
            read_only.delete("m1")
        with pytest.raises(ValueError, match="memory_id"):
            allowed.delete("")

    def test_tool_delete_callable(self, monkeypatch):
        store, backend, _ = build_memory(
            monkeypatch, mode="structured", allow_delete=True
        )
        backend.records["m1"] = FakeRecord(id="m1", content="alpha")

        result = by_name(store)["memory_delete"](memory_id="m1")

        assert result["deleted"] is True
        assert backend.deleted == ["m1"]
