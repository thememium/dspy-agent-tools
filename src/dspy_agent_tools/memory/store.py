"""Per-instance backend construction and scope checks for memory tools.

``dspy-lancedb-memory`` is an optional dependency: it is imported only when a
:class:`~dspy_agent_tools.MemoryStore` is constructed, so the core package
imports and runs without LanceDB, PyArrow, or the SDK.
"""

from __future__ import annotations

import json
import os
import threading
from collections import OrderedDict
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from dspy_lancedb_memory import LanceDSPyMemoryStore

_INSTALL_MESSAGE = (
    "dspy_agent_tools.MemoryStore requires dspy-lancedb-memory. "
    "Install it with: uv add 'dspy-agent-tools[memory]'"
)

_BACKEND_CACHE_MAX = 128
_BACKEND_CACHE: OrderedDict[tuple[Any, ...], tuple[Any, Any]] = OrderedDict()
_BACKEND_CACHE_LOCK = threading.Lock()


def _clear_backend_cache() -> None:
    """Drop cached backends; intended for tests and long-lived reconfiguration."""
    with _BACKEND_CACHE_LOCK:
        _BACKEND_CACHE.clear()


def _freeze(value: Any) -> Any:
    if isinstance(value, Mapping):
        return tuple(sorted((str(key), _freeze(item)) for key, item in value.items()))
    if isinstance(value, (list, tuple)):
        return tuple(_freeze(item) for item in value)
    if isinstance(value, (set, frozenset)):
        return tuple(sorted(repr(item) for item in value))
    try:
        hash(value)
    except TypeError:
        return repr(value)
    return value


def _embedding_key(embedding_lm: Any) -> Any:
    """Key for the inputs the SDK reads from an embedding LM."""
    if embedding_lm is None:
        return None
    if isinstance(embedding_lm, str):
        return ("model", embedding_lm.strip())
    model = getattr(embedding_lm, "model", None)
    if not isinstance(model, str):
        return ("object", id(embedding_lm))
    kwargs = getattr(embedding_lm, "kwargs", None)
    if isinstance(kwargs, Mapping):
        return (
            "lm",
            model,
            kwargs.get("api_base") or None,
            kwargs.get("api_key") or None,
        )
    return ("lm", model, None, None)


def _extraction_key(extraction_lm: Any) -> Any:
    """Key for the extraction LM stored on the backend."""
    if extraction_lm is None:
        return None
    if isinstance(extraction_lm, str):
        return ("model", extraction_lm.strip())
    model = getattr(extraction_lm, "model", None)
    if not isinstance(model, str):
        return ("object", id(extraction_lm))
    if getattr(extraction_lm, "callbacks", None):
        return ("object", id(extraction_lm))
    kwargs = getattr(extraction_lm, "kwargs", None)
    if isinstance(kwargs, Mapping):
        return ("lm", model, _freeze(kwargs))
    return ("lm", model, None)


def _reranker_key(reranker_lm: Any) -> Any:
    """Key for the reranker configuration read by ``_build_reranker``."""
    if reranker_lm is None:
        return None
    if isinstance(reranker_lm, str):
        return ("model", reranker_lm.strip())
    if callable(getattr(reranker_lm, "rerank_vector", None)):
        return ("object", id(reranker_lm))
    model = getattr(reranker_lm, "model", None)
    if not isinstance(model, str):
        return ("object", id(reranker_lm))
    kwargs = getattr(reranker_lm, "kwargs", None)
    if isinstance(kwargs, Mapping):
        return (
            "lm",
            model,
            kwargs.get("api_base") or None,
            kwargs.get("api_key") or None,
        )
    return ("lm", model, None, None)


def _uri_key(uri: Any) -> str:
    """Normalize local relative paths so cwd changes cannot reuse a backend."""
    try:
        text = os.fspath(uri)
    except TypeError:
        return repr(uri)
    if "://" in text:
        return text
    return os.path.abspath(text)


def _load_sdk() -> tuple[type[LanceDSPyMemoryStore], Any]:
    """Import the memory SDK on first use, or raise the install hint."""
    try:
        from dspy_lancedb_memory.reranking import LiteLLMReranker
        from dspy_lancedb_memory.store import LanceDSPyMemoryStore as Store
    except ImportError as exc:
        raise ImportError(_INSTALL_MESSAGE) from exc
    return Store, LiteLLMReranker


def normalize_scope(scope: Any) -> dict[str, Any]:
    """Return a JSON-serializable copy of a scope mapping or model."""
    if scope is None:
        return {}
    if isinstance(scope, Mapping):
        data: Any = dict(scope)
    else:
        model_dump = getattr(scope, "model_dump", None)
        to_dict = getattr(scope, "to_dict", None)
        if callable(model_dump):
            data = model_dump(mode="json")
        elif callable(to_dict):
            data = to_dict()
        else:
            raise TypeError("scope must be a mapping or pydantic model")
    if not isinstance(data, Mapping):
        raise TypeError("scope must be a mapping or pydantic model")
    if any(not isinstance(key, str) or not key for key in data):
        raise ValueError("scope keys must be non-empty strings")
    result = dict(data)
    try:
        json.dumps(result)
    except (TypeError, ValueError) as exc:
        raise TypeError("scope values must be JSON-serializable") from exc
    return result


def _build_reranker(reranker_cls: Any, reranker_lm: Any) -> Any:
    """Create a per-instance reranker without touching global SDK config."""
    if reranker_lm is None:
        return None
    if isinstance(reranker_lm, str):
        model = reranker_lm.strip()
        if not model:
            raise ValueError("reranker_lm must not be empty")
        return reranker_cls(model=model, column="content")
    if callable(getattr(reranker_lm, "rerank_vector", None)):
        return reranker_lm
    model = getattr(reranker_lm, "model", None)
    if not isinstance(model, str) or not model:
        raise TypeError(
            "reranker_lm must be a model string, a dspy.LM, or a LanceDB Reranker"
        )
    kwargs: dict[str, Any] = {}
    lm_kwargs = getattr(reranker_lm, "kwargs", None)
    if isinstance(lm_kwargs, Mapping):
        if lm_kwargs.get("api_base"):
            kwargs["api_base"] = lm_kwargs["api_base"]
        if lm_kwargs.get("api_key"):
            kwargs["api_key"] = lm_kwargs["api_key"]
    return reranker_cls(model=model, column="content", **kwargs)


def create_backend(
    *,
    uri: str,
    table_name: str,
    extraction_lm: Any,
    embedding_lm: Any,
    embedding_dim: int | None,
    reranker_lm: Any,
    rerank_limit_multiplier: int,
) -> tuple[Any, Any]:
    """Return a backend and reranker for one storage/model configuration.

    Backends are cached per process by everything they read at construction:
    URI, table, embedding model, extraction model, reranker, dimension, and
    schema-affecting options. Ownership dimensions (``user_id``, session,
    conversation, scope) and tool/search defaults stay per :class:`MemoryStore`
    instance via ``with_scope`` and adapter attributes, so they never belong in
    the cache key.
    """
    store_cls, reranker_cls = _load_sdk()
    key = (
        store_cls,
        reranker_cls,
        _uri_key(uri),
        table_name,
        _extraction_key(extraction_lm),
        _embedding_key(embedding_lm),
        embedding_dim,
        _reranker_key(reranker_lm),
        rerank_limit_multiplier,
    )
    with _BACKEND_CACHE_LOCK:
        cached = _BACKEND_CACHE.get(key)
        if cached is not None:
            _BACKEND_CACHE.move_to_end(key)
            return cached
    reranker = _build_reranker(reranker_cls, reranker_lm)
    backend = store_cls(
        uri=uri,
        table_name=table_name,
        extraction_lm=extraction_lm,
        embedding_lm=embedding_lm,
        embedding_dim=embedding_dim,
        reranker=reranker,
        rerank_limit_multiplier=rerank_limit_multiplier,
    )
    entry = (backend, reranker)
    with _BACKEND_CACHE_LOCK:
        existing = _BACKEND_CACHE.get(key)
        if existing is not None:
            _BACKEND_CACHE.move_to_end(key)
            return existing
        _BACKEND_CACHE[key] = entry
        while len(_BACKEND_CACHE) > _BACKEND_CACHE_MAX:
            _BACKEND_CACHE.popitem(last=False)
    return entry


def _value_matches(actual: Any, expected: Any) -> bool:
    if isinstance(expected, Mapping):
        if not isinstance(actual, Mapping):
            return False
        return all(
            key in actual and _value_matches(actual[key], value)
            for key, value in expected.items()
        )
    if isinstance(expected, (list, tuple, set)):
        return actual in expected
    return actual == expected


def scope_matches(actual: Mapping[str, Any], expected: Mapping[str, Any]) -> bool:
    """Whether ``actual`` satisfies every bound dimension in ``expected``."""
    if not expected:
        return True
    return all(
        key in actual and _value_matches(actual[key], value)
        for key, value in expected.items()
    )


def _field(memory: Any, name: str, default: Any = None) -> Any:
    if isinstance(memory, Mapping):
        return memory.get(name, default)
    return getattr(memory, name, default)


def memory_owns(
    memory: Any,
    *,
    user_id: str,
    session_id: str,
    conversation_id: str,
    scope: Mapping[str, Any],
) -> bool:
    """Whether a record belongs to this store's bound ownership."""
    if _field(memory, "user_id") != user_id:
        return False
    if session_id and _field(memory, "session_id", "") != session_id:
        return False
    if conversation_id and _field(memory, "conversation_id", "") != conversation_id:
        return False
    memory_scope = _field(memory, "scope", {}) or {}
    if not isinstance(memory_scope, Mapping):
        return False
    return scope_matches(memory_scope, scope)
