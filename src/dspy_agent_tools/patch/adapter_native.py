"""Keep adapter native-function-calling policy consistent with the LM.

DSPy 3.5 gates the native tool-call prompt path on ``lm.supports_function_calling``
inside ``Adapter._call_preprocess``, but history rendering and adapter response
format planning read ``adapter.use_native_function_calling`` directly.  With
adapter defaults (``XMLAdapter(use_native_function_calling=True)``) on an LM
that cannot do native tool calling, history is replayed as native
``tool_call``/``tool_result`` messages while the prompt still asks for text XML
``<tool_calls>`` — a mixed protocol that makes models emit malformed envelopes.

Run each adapter call on a shallow copy whose flag reflects what the call will
actually use: native only when the LM supports function calling.
"""

from __future__ import annotations

import copy
import functools
from typing import Any

_INSTALLED = False


def _native_supported(lm: Any, lm_kwargs: dict[str, Any]) -> bool:
    try:
        from dspy.clients.capabilities import planning_scope
    except ImportError:  # pragma: no cover - older DSPy without capability planning
        return bool(getattr(lm, "supports_function_calling", False))
    with planning_scope(lm, lm_kwargs):
        return bool(getattr(lm, "supports_function_calling", False))


def _has_tool_calls_output(signature: Any) -> bool:
    from dspy.adapters.types.tool import ToolCalls

    return any(
        field.annotation == ToolCalls
        for field in getattr(signature, "output_fields", {}).values()
    )


def _gated_adapter(adapter: Any, lm: Any, lm_kwargs: Any, signature: Any = None) -> Any:
    if not getattr(adapter, "use_native_function_calling", False):
        return adapter
    if lm is None or not isinstance(lm_kwargs, dict):
        return adapter
    if signature is not None and not _has_tool_calls_output(signature):
        return adapter
    if _native_supported(lm, lm_kwargs):
        return adapter
    clone = copy.copy(adapter)
    clone.use_native_function_calling = False
    return clone


def _call_lm_kwargs(
    args: tuple[Any, ...], kwargs: dict[str, Any]
) -> tuple[Any, Any, Any]:
    lm = args[0] if args else kwargs.get("lm")
    lm_kwargs = args[1] if len(args) > 1 else kwargs.get("lm_kwargs")
    signature = args[2] if len(args) > 2 else kwargs.get("signature")
    return lm, lm_kwargs, signature


def _wrap_sync(original: Any) -> Any:
    @functools.wraps(original)
    def call(self: Any, *args: Any, **kwargs: Any) -> Any:
        lm, lm_kwargs, signature = _call_lm_kwargs(args, kwargs)
        gated = _gated_adapter(self, lm, lm_kwargs, signature)
        return original(gated, *args, **kwargs)

    return call


def _wrap_async(original: Any) -> Any:
    @functools.wraps(original)
    async def call(self: Any, *args: Any, **kwargs: Any) -> Any:
        lm, lm_kwargs, signature = _call_lm_kwargs(args, kwargs)
        gated = _gated_adapter(self, lm, lm_kwargs, signature)
        return await original(gated, *args, **kwargs)

    return call


def install_adapter_native_compat() -> None:
    """Patch DSPy's base adapter call once to gate native tool mode by LM support."""
    global _INSTALLED
    if _INSTALLED:
        return
    try:
        from dspy.adapters.base import Adapter
    except ImportError:  # pragma: no cover - dspy is a required dependency
        return
    for attr, wrap in (("__call__", _wrap_sync), ("acall", _wrap_async)):
        original = getattr(Adapter, attr, None)
        if original is None or getattr(
            original, "__dspy_agent_tools_native_gate__", False
        ):
            continue
        wrapped = wrap(original)
        wrapped.__dspy_agent_tools_native_gate__ = True
        setattr(Adapter, attr, wrapped)
    _INSTALLED = True
