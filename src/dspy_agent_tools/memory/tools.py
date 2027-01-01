"""DSPy tool list over a ``dspy-lancedb-memory`` store."""

from __future__ import annotations

import json
import os
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any, Literal

from ..spec import tool
from ..utils.call import dual
from ..utils.dspy import load_tool
from .render import (
    deleted_text,
    not_found_text,
    record_data,
    records_data,
    render_history,
    render_record,
    render_records,
)
from .store import create_backend, memory_owns, normalize_scope

if TYPE_CHECKING:
    from dspy import Tool

_MODES = ("structured", "string")
_GLOBAL_USER_ID = "__global__"
_QUERY_TYPES = ("vector", "hybrid")

_LOAD_TOOL_MESSAGE = (
    "dspy_agent_tools.MemoryStore requires DSPy. "
    "Install it with: uv add 'dspy-agent-tools[memory]'"
)

_TOOL_SUFFIXES = (
    "search",
    "get",
    "list",
    "save",
    "extract",
    "update",
    "history",
    "delete",
)

_SEARCH_DESC = (
    "Search persistent memories for relevant facts, preferences, decisions, "
    "procedures, or past events. Returns ranked memories with IDs, types, and "
    "relevance scores. Use memory_get for one ID, memory_update to correct an "
    "existing memory, or memory_save to store new knowledge."
)
_GET_DESC = (
    "Retrieve one memory by ID, including its content, metadata, scope, and "
    "version link. Returns not-found when the ID is absent or outside this "
    "store's scope."
)
_LIST_DESC = (
    "List stored memories without a semantic query. Optionally filter by "
    "memory_type or metadata. Use memory_search when you have a query."
)
_SAVE_DESC = (
    "Remember one durable fact, preference, decision, procedure, lesson, or "
    "artifact reference. Deduplicates against similar existing memories, "
    "updating or skipping duplicates instead of creating contradictions."
)
_EXTRACT_DESC = (
    "Extract and reconcile multiple durable memories from text or a "
    "conversation turn. Prefer this over repeated saves when summarizing a "
    "long interaction."
)
_UPDATE_DESC = (
    "Correct an existing memory's content while preserving its previous "
    "version in history. Requires an ID from memory_search or memory_list."
)
_HISTORY_DESC = (
    "Return the version history for a memory ID, including superseded and "
    "inactive versions."
)
_DELETE_DESC = (
    "Deactivate one memory by ID so it is no longer returned by search or "
    "list. History is preserved."
)


def _format_value(value: Any) -> str:
    if isinstance(value, str):
        return value
    if value is None or isinstance(value, (bool, int, float)):
        return str(value)
    try:
        return json.dumps(value, ensure_ascii=False, sort_keys=True, default=str)
    except (TypeError, ValueError):
        return str(value)


def _signature_fields(program: Any) -> tuple[list[str], list[str]]:
    signature = getattr(program, "signature", None)
    if signature is None:
        signature = program
    input_fields = getattr(signature, "input_fields", None)
    output_fields = getattr(signature, "output_fields", None)
    if not isinstance(input_fields, Mapping) or not isinstance(output_fields, Mapping):
        raise TypeError(
            "remember_run() needs a DSPy program or signature exposing "
            "input_fields and output_fields"
        )
    return list(input_fields), list(output_fields)


def _merge_inputs(
    inputs: Mapping[str, Any] | None,
    input_values: Mapping[str, Any],
) -> dict[str, Any]:
    if inputs is not None and not isinstance(inputs, Mapping):
        raise TypeError("inputs must be a mapping or None")
    values = dict(input_values)
    if inputs:
        values.update(inputs)
    return values


def _infer_inputs_from_history(
    result: Any, input_names: Sequence[str]
) -> dict[str, Any]:
    """Recover original inputs recorded on a DSPy 3.5+ ReAct ``History``."""
    history = getattr(result, "history", None)
    messages = getattr(history, "messages", None)
    if not isinstance(messages, Sequence) or isinstance(messages, (str, bytes)):
        return {}
    first = messages[0] if messages else None
    if not isinstance(first, Mapping):
        return {}
    return {name: first[name] for name in input_names if name in first}


def _infer_inputs_from_trace(
    input_names: Sequence[str],
    output_names: Sequence[str],
    result_values: Mapping[str, Any],
) -> dict[str, Any]:
    """Best-effort input recovery from the latest matching ``dspy.settings.trace``."""
    import dspy

    trace = getattr(dspy.settings, "trace", None)
    if not isinstance(trace, Sequence) or isinstance(trace, (str, bytes)):
        return {}
    for entry in reversed(trace):
        if not isinstance(entry, tuple) or len(entry) != 3:
            continue
        _, inputs, prediction = entry
        if not isinstance(inputs, Mapping):
            continue
        try:
            predicted = _result_values(prediction, output_names)
        except ValueError:
            continue
        if any(
            name in result_values
            and name in predicted
            and predicted[name] != result_values[name]
            for name in output_names
        ):
            continue
        matched = {name: inputs[name] for name in input_names if name in inputs}
        if matched:
            return matched
    return {}


def _result_values(result: Any, output_names: Sequence[str]) -> dict[str, Any]:
    values: dict[str, Any] = {}
    if isinstance(result, Mapping):
        values.update(result)
    elif result is not None:
        for method_name in ("toDict", "model_dump"):
            method = getattr(result, method_name, None)
            if callable(method):
                dumped = method()
                if isinstance(dumped, Mapping):
                    values.update(dumped)
                break
        for name in output_names:
            if name not in values and hasattr(result, name):
                values[name] = getattr(result, name)
        if len(output_names) == 1 and not any(name in values for name in output_names):
            values[output_names[0]] = result
    missing = [name for name in output_names if name not in values]
    if missing:
        raise ValueError(
            "Result is missing signature output fields: " + ", ".join(missing)
        )
    return values


def _field_text(names: Sequence[str], values: Mapping[str, Any]) -> str:
    return "\n".join(f"{name}: {_format_value(values[name])}" for name in names)


def _resolve_lm(value: Any, name: str) -> Any:
    """Build a ``dspy.LM`` when a model string is passed instead of an LM."""
    if not isinstance(value, str):
        return value
    model = value.strip()
    if not model:
        raise ValueError(f"{name} must be a non-empty model string")
    import dspy

    return dspy.LM(model)


_OPENROUTER_API_BASE = "https://openrouter.ai/api/v1"


def _embedding_endpoint(model: str) -> dict[str, Any]:
    """Return OpenAI-compatible endpoint options for supported providers."""
    if not model.startswith("openrouter/"):
        return {}
    options: dict[str, Any] = {
        "api_base": os.getenv("OPENROUTER_API_BASE") or _OPENROUTER_API_BASE
    }
    api_key = os.getenv("OPENROUTER_API_KEY")
    if api_key:
        options["api_key"] = api_key
    return options


def _resolve_embedding_lm(value: Any) -> Any:
    """Resolve an embedding LM and route OpenRouter via its OpenAI-compatible endpoint.

    DSPy 3.5+ rejects hosted embedding models whose provider prefix is not
    ``openai/`` or ``azure/``. The memory SDK rewrites a model to ``openai/<id>``
    when ``api_base`` is set, so OpenRouter models need its base URL.
    """
    if value is None:
        raise ValueError("embedding_lm is required")
    if isinstance(value, str):
        model = value.strip()
        if not model:
            raise ValueError("embedding_lm must be a non-empty model string")
        import dspy

        return dspy.LM(model, **_embedding_endpoint(model))
    model = getattr(value, "model", None)
    if not isinstance(model, str) or not model.startswith("openrouter/"):
        return value
    options = _embedding_endpoint(model)
    lm_kwargs = getattr(value, "kwargs", None)
    if isinstance(lm_kwargs, Mapping):
        if lm_kwargs.get("api_base"):
            options.pop("api_base", None)
        elif lm_kwargs.get("base_url"):
            options["api_base"] = lm_kwargs["base_url"]
        if lm_kwargs.get("api_key"):
            options.pop("api_key", None)
    if not options:
        return value
    copy = getattr(value, "copy", None)
    if not callable(copy):
        return value
    return copy(**options)


def _tool_names(name_prefix: Any) -> dict[str, str]:
    if not isinstance(name_prefix, str):
        raise TypeError("name_prefix must be a string")
    if any(
        not (f"{name_prefix}_{suffix}" if name_prefix else suffix).isidentifier()
        for suffix in _TOOL_SUFFIXES
    ):
        raise ValueError(
            "name_prefix must form valid Python identifiers for every tool name; "
            f"got {name_prefix!r}"
        )
    return {
        suffix: f"{name_prefix}_{suffix}" if name_prefix else suffix
        for suffix in _TOOL_SUFFIXES
    }


class MemoryStore(list):
    """List of ``dspy.Tool`` objects backed by one persistent memory store.

    One instance binds storage, embedding/extraction models, ownership, scope,
    and search defaults so tools never ask the agent for those values. It
    behaves like a normal list: pass it to ``tools=``, concatenate it with
    other tool collections, or unpack it. The bound SDK remains available on
    :attr:`store` for application-directed extraction outside agent calls.

    Args:
        user_id: Owner of every read and write. When ``None``, the store uses
            one shared global scope; pass an ID to isolate per-user memories.
        uri: LanceDB directory or URI. Defaults to ``".lancedb"``.
        table_name: LanceDB table name. Defaults to ``"memories"``.
        extraction_lm: Model string or DSPy LM used by extraction and
            reconciliation. ``None`` uses the active DSPy LM at call time.
        embedding_lm: Model string or DSPy embedding LM; required.
            Raises ``ValueError`` when omitted.
        embedding_dim: Vector dimension. ``None`` infers it from an existing
            table or an embedding probe.
        reranker_lm: Reranker model string, ``dspy.LM``, or LanceDB
            ``Reranker``. ``None`` disables reranking.
        session_id: Optional session filter and ownership dimension.
        conversation_id: Optional conversation filter and ownership dimension.
        scope: Custom ownership/query dimensions, for example
            ``{"agent": "coding-agent", "project": "dspy-agent-tools"}``.
        query_type: ``"hybrid"`` (default) combines vector and full-text
            search; ``"vector"`` uses vector search only.
        limit: Default search result limit (default ``5``).
        use_reranker: Enable reranking on search. ``None`` enables it only when
            ``reranker_lm`` is configured.
        rerank_limit_multiplier: Extra candidates fetched before reranking.
        min_relevance_score: Minimum relevance score for search results, or
            ``None`` to use the SDK default for the query type.
        refine_factor: Optional LanceDB vector refine factor.
        similarity_threshold: Semantic similarity needed to reconcile a write
            as an update of an existing memory.
        skip_threshold: Similarity at or above which a write is treated as an
            already-known duplicate.
        use_reconciler: Use LLM reconciliation during semantic upserts.
            Defaults to ``False`` so ``memory_save`` works without an
            extraction LM; the agent can call ``memory_extract`` explicitly.
        mode: ``"structured"`` (default) returns JSON-safe dicts;
            ``"string"`` returns readable text for ``dspy.ReAct``.
        name_prefix: Prefix for tool names. Defaults to ``"memory"``, producing
            ``memory_search`` and siblings.
        read_only: Omit save, extract, update, and delete tools.
        allow_extract: Add ``memory_extract``. Defaults to ``False`` because
            the agent can extract facts itself and pass them to
            ``memory_save``; opt in for server-side LLM extraction.
        allow_delete: Add ``memory_delete`` (requires ``read_only=False``).
    """

    def __init__(
        self,
        *,
        user_id: str | None = None,
        uri: str = ".lancedb",
        table_name: str = "memories",
        extraction_lm: Any = None,
        embedding_lm: Any = None,
        embedding_dim: int | None = None,
        reranker_lm: Any = None,
        session_id: str | None = None,
        conversation_id: str | None = None,
        scope: Any = None,
        query_type: Literal["vector", "hybrid"] = "hybrid",
        limit: int = 5,
        use_reranker: bool | None = None,
        rerank_limit_multiplier: int = 10,
        min_relevance_score: float | None = None,
        refine_factor: int | None = None,
        similarity_threshold: float = 0.85,
        skip_threshold: float = 0.85,
        use_reconciler: bool = False,
        mode: Literal["structured", "string"] = "structured",
        name_prefix: str = "memory",
        read_only: bool = False,
        allow_extract: bool = False,
        allow_delete: bool = False,
    ) -> None:
        if user_id is None:
            owner_id = _GLOBAL_USER_ID
        elif not isinstance(user_id, str) or not user_id.strip():
            raise ValueError("user_id must be a non-empty string or None")
        else:
            owner_id = user_id
        if mode not in _MODES:
            raise ValueError(f"Unknown mode {mode!r}: expected 'search' or 'code'")
        if query_type not in _QUERY_TYPES:
            raise ValueError(
                f"Unknown query_type {query_type!r}: expected 'vector' or 'hybrid'"
            )
        if not isinstance(limit, int) or isinstance(limit, bool) or limit < 1:
            raise ValueError("limit must be an integer >= 1")
        if rerank_limit_multiplier < 1:
            raise ValueError("rerank_limit_multiplier must be >= 1")
        if embedding_dim is not None and embedding_dim < 1:
            raise ValueError("embedding_dim must be >= 1")
        if refine_factor is not None and refine_factor < 1:
            raise ValueError("refine_factor must be >= 1")
        for name, threshold in (
            ("similarity_threshold", similarity_threshold),
            ("skip_threshold", skip_threshold),
        ):
            if not 0.0 <= threshold <= 1.0:
                raise ValueError(f"{name} must be between 0 and 1")
        if min_relevance_score is not None and not 0.0 <= min_relevance_score <= 1.0:
            raise ValueError("min_relevance_score must be between 0 and 1")
        if not uri:
            raise ValueError("uri must be a non-empty string")
        if not table_name:
            raise ValueError("table_name must be a non-empty string")

        names = _tool_names(name_prefix)
        tool_cls = load_tool(_LOAD_TOOL_MESSAGE)
        resolved_scope = normalize_scope(scope)
        extraction_lm = _resolve_lm(extraction_lm, "extraction_lm")
        embedding_lm = _resolve_embedding_lm(embedding_lm)
        extraction_lm_explicit = extraction_lm is not None
        if extraction_lm is None:
            import dspy

            extraction_lm = getattr(dspy.settings, "lm", None)

        self.user_id = user_id
        self._owner_id = owner_id
        self.session_id = session_id or ""
        self.conversation_id = conversation_id or ""
        self.scope = resolved_scope
        self.uri = uri
        self.table_name = table_name
        self.extraction_lm = extraction_lm
        self._extraction_lm_explicit = extraction_lm_explicit
        self._embedding_lm = embedding_lm
        self._embedding_dim = embedding_dim
        self._reranker_lm = reranker_lm
        self.rerank_limit_multiplier = rerank_limit_multiplier
        _, reranker = self._bind_backend()
        self.use_reranker = (
            reranker is not None if use_reranker is None else bool(use_reranker)
        )
        self.mode = mode
        self.name_prefix = name_prefix
        self.limit = limit
        self.query_type = query_type
        self.min_relevance_score = min_relevance_score
        self.refine_factor = refine_factor
        self.similarity_threshold = similarity_threshold
        self.skip_threshold = skip_threshold
        self.use_reconciler = use_reconciler
        self.read_only = read_only
        self.allow_extract = allow_extract
        self.allow_delete = allow_delete

        tools = _build_tools(
            self,
            names=names,
            tool_cls=tool_cls,
        )
        super().__init__(tools)

    # -- scope and validation helpers --------------------------------------

    def _owns(self, memory: Any) -> bool:
        return memory_owns(
            memory,
            user_id=self._owner_id,
            session_id=self.session_id,
            conversation_id=self.conversation_id,
            scope=self.scope,
        )

    def _owned_memory(self, memory_id: str) -> Any | None:
        memory = self._backend.get_memory(memory_id=memory_id)
        if memory is None or not self._owns(memory):
            return None
        return memory

    def _bind_backend(self) -> tuple[Any, Any]:
        """Bind this instance to the shared backend for its config and scope."""
        backend, reranker = create_backend(
            uri=self.uri,
            table_name=self.table_name,
            extraction_lm=self.extraction_lm,
            embedding_lm=self._embedding_lm,
            embedding_dim=self._embedding_dim,
            reranker_lm=self._reranker_lm,
            rerank_limit_multiplier=self.rerank_limit_multiplier,
        )
        self._backend = backend
        self.reranker = reranker
        self.store = backend.with_scope(
            user_id=self._owner_id,
            session_id=self.session_id,
            conversation_id=self.conversation_id,
            scope=self.scope,
        )
        return backend, reranker

    def _refresh_extraction_lm(self) -> None:
        """Resolve a late ``dspy.configure(lm=...)`` when none was passed.

        Rebinds to the cached backend for the new LM instead of mutating a
        shared backend, so stores with different extraction LMs stay isolated.
        """
        if self._extraction_lm_explicit:
            return
        import dspy

        current = getattr(dspy.settings, "lm", None)
        if current is not None and current is not self.extraction_lm:
            self.extraction_lm = current
            self._bind_backend()

    @staticmethod
    def _memory_id(memory_id: str) -> str:
        if not isinstance(memory_id, str) or not memory_id.strip():
            raise ValueError("memory_id must be a non-empty string")
        return memory_id

    @staticmethod
    def _nonempty(value: str, name: str) -> str:
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{name} must be a non-empty string")
        return value

    @staticmethod
    def _metadata(value: Any, name: str = "metadata") -> None:
        if value is not None and not isinstance(value, dict):
            raise TypeError(f"{name} must be a dict or None")

    @staticmethod
    def _resolve_limit(limit: Any, default: int) -> int:
        if limit is None:
            return default
        if not isinstance(limit, int) or isinstance(limit, bool) or limit < 1:
            raise ValueError("limit must be an integer >= 1")
        return limit

    def _ensure_writable(self) -> None:
        if self.read_only:
            raise PermissionError("MemoryStore is read-only")

    def _ensure_deletable(self) -> None:
        self._ensure_writable()
        if not self.allow_delete:
            raise PermissionError(
                "Deletion is disabled; construct MemoryStore(allow_delete=True) "
                "to enable it"
            )

    def _not_found(self, memory_id: str) -> Any:
        if self.mode == "structured":
            return {"error": "Memory not found", "memory_id": memory_id}
        return not_found_text(memory_id)

    # -- rendering helpers -------------------------------------------------

    def _render_records(
        self,
        records: Sequence[Any],
        *,
        heading: str = "Found",
        empty: str = "No memories found.",
    ) -> list[dict[str, Any]] | str:
        if self.mode == "structured":
            return records_data(records)
        return render_records(records, heading=heading, empty=empty)

    def _render_record(self, record: Any) -> dict[str, Any] | str:
        if self.mode == "structured":
            return record_data(record)
        return render_record(record)

    # -- tool operations ---------------------------------------------------

    def search(
        self,
        query: str,
        memory_type: str | None = None,
        limit: int | None = None,
        metadata_filter: dict[str, Any] | None = None,
    ) -> list[dict[str, Any]] | str:
        """Search persistent memories for relevant information."""
        self._nonempty(query, "query")
        self._metadata(metadata_filter, "metadata_filter")
        resolved_limit = self._resolve_limit(limit, self.limit)
        records = self.store.search_memories(
            query=query,
            memory_type=memory_type,
            limit=resolved_limit,
            metadata_filter=metadata_filter,
            query_type=self.query_type,
            use_reranker=self.use_reranker,
            min_relevance_score=self.min_relevance_score,
            refine_factor=self.refine_factor,
        )
        return self._render_records(records)

    def get(self, memory_id: str) -> dict[str, Any] | str | None:
        """Retrieve a specific memory."""
        memory_id = self._memory_id(memory_id)
        memory = self._owned_memory(memory_id)
        if memory is None:
            if self.mode == "structured":
                return None
            return not_found_text(memory_id)
        return self._render_record(memory)

    def list_memories(
        self,
        memory_type: str | None = None,
        limit: int = 20,
        metadata_filter: dict[str, Any] | None = None,
    ) -> list[dict[str, Any]] | str:
        """List existing memories without a semantic query."""
        self._metadata(metadata_filter, "metadata_filter")
        resolved_limit = self._resolve_limit(limit, 20)
        records = self.store.list_memories(
            memory_type=memory_type,
            limit=resolved_limit,
            metadata_filter=metadata_filter,
        )
        return self._render_records(records)

    def save(
        self,
        content: str,
        memory_type: str = "semantic",
        metadata: dict[str, Any] | None = None,
    ) -> dict[str, Any] | str:
        """Save or reconcile a durable memory."""
        self._ensure_writable()
        self._nonempty(content, "content")
        self._metadata(metadata)
        self._refresh_extraction_lm()
        record = self.store.upsert_memory(
            content=content,
            memory_type=memory_type,
            metadata=metadata,
            similarity_threshold=self.similarity_threshold,
            skip_threshold=self.skip_threshold,
            use_reconciler=self.use_reconciler,
        )
        return self._render_record(record)

    def _extract_contents(
        self,
        contents: list[dict[str, str]],
        *,
        memory_type: str | None,
        metadata: dict[str, Any] | None,
    ) -> list[dict[str, Any]] | str:
        self._refresh_extraction_lm()
        records = self.store.upsert_memories(
            contents=contents,
            extract=True,
            memory_type=memory_type,
            metadata=metadata,
            similarity_threshold=self.similarity_threshold,
            skip_threshold=self.skip_threshold,
            use_reconciler=self.use_reconciler,
        )
        return self._render_records(
            records,
            heading="Extracted",
            empty="No memories extracted.",
        )

    def extract(
        self,
        text: str,
        memory_type: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> list[dict[str, Any]] | str:
        """Extract and reconcile multiple memories from text."""
        self._ensure_writable()
        self._nonempty(text, "text")
        self._metadata(metadata)
        return self._extract_contents(
            [{"role": "user", "content": text}],
            memory_type=memory_type,
            metadata=metadata,
        )

    def remember_run(
        self,
        program: Any,
        result: Any,
        inputs: Mapping[str, Any] | None = None,
        *,
        memory_type: str | None = None,
        metadata: dict[str, Any] | None = None,
        **input_values: Any,
    ) -> list[dict[str, Any]] | str:
        """Extract memories from one DSPy program result and its inputs.

        ``program`` is a DSPy module or predictor with a ``signature`` (or a
        signature class itself). Input values are supplied as a mapping or as
        keyword arguments matching the signature's input fields. ``result`` may
        be a ``dspy.Prediction``, a mapping, an object exposing the output
        fields, or a scalar for a single-output signature.

        The wrapper formats signature input fields as the user turn and output
        fields as the assistant turn, then runs the same ``extract=True``
        reconciliation path as :meth:`extract`.
        """
        self._ensure_writable()
        self._metadata(metadata)
        input_names, output_names = _signature_fields(program)
        output_values = _result_values(result, output_names)
        provided = _merge_inputs(inputs, input_values)
        missing = [name for name in input_names if name not in provided]
        if missing:
            inferred = _infer_inputs_from_history(result, input_names)
            if not all(name in inferred for name in missing):
                traced = _infer_inputs_from_trace(
                    input_names,
                    output_names,
                    output_values,
                )
                for name, value in traced.items():
                    inferred.setdefault(name, value)
            for name in missing:
                if name in inferred:
                    provided[name] = inferred[name]
        still_missing = [name for name in input_names if name not in provided]
        if still_missing:
            raise ValueError(
                "Missing input values for signature fields: " + ", ".join(still_missing)
            )
        values = provided
        contents: list[dict[str, str]] = []
        if input_names:
            contents.append(
                {"role": "user", "content": _field_text(input_names, values)}
            )
        if output_names:
            contents.append(
                {
                    "role": "assistant",
                    "content": _field_text(output_names, output_values),
                }
            )
        if not contents:
            raise ValueError("remember_run() needs a signature with at least one field")
        return self._extract_contents(
            contents,
            memory_type=memory_type,
            metadata=metadata,
        )

    def update(self, memory_id: str, content: str) -> dict[str, Any] | str:
        """Correct an existing memory while preserving history."""
        self._ensure_writable()
        memory_id = self._memory_id(memory_id)
        self._nonempty(content, "content")
        existing = self._owned_memory(memory_id)
        if existing is None:
            return self._not_found(memory_id)
        self._backend.update_memory(memory_id=memory_id, content=content)
        history = self._backend.get_memory_history(memory_id=memory_id)
        updated = next(
            (
                memory
                for memory in history
                if self._owns(memory) and record_data(memory).get("is_active", True)
            ),
            None,
        )
        if updated is None:
            updated = next(
                (memory for memory in history if self._owns(memory)), existing
            )
        return self._render_record(updated)

    def history(self, memory_id: str) -> list[dict[str, Any]] | str:
        """Retrieve previous versions of a memory."""
        memory_id = self._memory_id(memory_id)
        target = self._backend.get_memory(memory_id=memory_id, include_inactive=True)
        records = (
            [
                memory
                for memory in self._backend.get_memory_history(memory_id=memory_id)
                if self._owns(memory)
            ]
            if target is not None and self._owns(target)
            else []
        )
        if self.mode == "structured":
            return records_data(records)
        return render_history(records, memory_id)

    def delete(self, memory_id: str) -> dict[str, Any] | str:
        """Deactivate a memory that should no longer be recalled."""
        self._ensure_deletable()
        memory_id = self._memory_id(memory_id)
        existing = self._owned_memory(memory_id)
        if existing is None:
            return self._not_found(memory_id)
        self._backend.delete_memory(memory_id=memory_id)
        if self.mode == "structured":
            data = record_data(existing)
            data["is_active"] = False
            data["deleted"] = True
            return data
        return deleted_text(memory_id)


def _build_tools(
    store: MemoryStore,
    *,
    names: Mapping[str, str],
    tool_cls: type[Tool],
) -> list[Tool]:
    @tool(read_only=True, speculative=True)
    @dual
    def search_tool(
        query: str,
        memory_type: str | None = None,
        limit: int | None = None,
        metadata_filter: dict[str, Any] | None = None,
    ) -> Any:
        """Search persistent memories for relevant information."""
        return store.search(
            query=query,
            memory_type=memory_type,
            limit=limit,
            metadata_filter=metadata_filter,
        )

    @tool(read_only=True, speculative=True)
    @dual
    def get_tool(memory_id: str) -> Any:
        """Retrieve a specific memory."""
        return store.get(memory_id)

    @tool(read_only=True, speculative=True)
    @dual
    def list_tool(
        memory_type: str | None = None,
        limit: int = 20,
        metadata_filter: dict[str, Any] | None = None,
    ) -> Any:
        """List existing memories without a semantic query."""
        return store.list_memories(
            memory_type=memory_type,
            limit=limit,
            metadata_filter=metadata_filter,
        )

    @dual
    def save_tool(
        content: str,
        memory_type: str = "semantic",
        metadata: dict[str, Any] | None = None,
    ) -> Any:
        """Save or reconcile a durable memory."""
        return store.save(
            content=content,
            memory_type=memory_type,
            metadata=metadata,
        )

    @dual
    def extract_tool(
        text: str,
        memory_type: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> Any:
        """Extract and reconcile multiple memories from text."""
        return store.extract(
            text=text,
            memory_type=memory_type,
            metadata=metadata,
        )

    @dual
    def update_tool(memory_id: str, content: str) -> Any:
        """Correct an existing memory while preserving history."""
        return store.update(memory_id=memory_id, content=content)

    @tool(read_only=True, speculative=True)
    @dual
    def history_tool(memory_id: str) -> Any:
        """Retrieve previous versions of a memory."""
        return store.history(memory_id)

    @dual
    def delete_tool(memory_id: str) -> Any:
        """Deactivate a memory that should no longer be recalled."""
        return store.delete(memory_id)

    tools: list[Tool] = [
        tool_cls(search_tool, name=names["search"], desc=_SEARCH_DESC),
        tool_cls(get_tool, name=names["get"], desc=_GET_DESC),
        tool_cls(list_tool, name=names["list"], desc=_LIST_DESC),
    ]
    if not store.read_only:
        tools.append(tool_cls(save_tool, name=names["save"], desc=_SAVE_DESC))
        if store.allow_extract:
            tools.append(
                tool_cls(extract_tool, name=names["extract"], desc=_EXTRACT_DESC)
            )
        tools.append(tool_cls(update_tool, name=names["update"], desc=_UPDATE_DESC))
    tools.append(tool_cls(history_tool, name=names["history"], desc=_HISTORY_DESC))
    if not store.read_only and store.allow_delete:
        tools.append(tool_cls(delete_tool, name=names["delete"], desc=_DELETE_DESC))
    return tools
