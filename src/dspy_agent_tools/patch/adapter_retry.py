"""Retry DSPy adapter calls once when the LM returns an empty response.

Some providers occasionally finish a request with no visible text and no native
tool calls (for example a reasoning model that emits only reasoning parts).
DSPy turns that into ``AdapterParseError("The LM returned an empty or null
response.")``.  Retry the LM call inside the base adapter call, covering both
the streaming predictor and its non-streaming fallback, without retrying
ordinary parse failures.
"""

from __future__ import annotations

import functools
import logging
from contextvars import ContextVar
from typing import Any

_EMPTY_RESPONSE_MESSAGE = "The LM returned an empty or null response."
_EMPTY_RESPONSE_RETRIES = 1
_RETRY_ACTIVE: ContextVar[bool] = ContextVar(
    "dspy_agent_tools_empty_response_retry", default=False
)
_INSTALLED = False
logger = logging.getLogger("dspy_agent_tools.patch.adapter_retry")


def _wrap(original: Any, parse_error: type[BaseException], *, is_async: bool) -> Any:
    def is_empty(exc: BaseException) -> bool:
        return isinstance(exc, parse_error) and _EMPTY_RESPONSE_MESSAGE in str(exc)

    if is_async:

        @functools.wraps(original)
        async def call(self: Any, *args: Any, **kwargs: Any) -> Any:
            for attempt in range(_EMPTY_RESPONSE_RETRIES + 1):
                try:
                    return await original(self, *args, **kwargs)
                except parse_error as exc:
                    if attempt >= _EMPTY_RESPONSE_RETRIES or not is_empty(exc):
                        raise
                    logger.warning(
                        "Empty LM response; retrying (%d/%d)",
                        attempt + 1,
                        _EMPTY_RESPONSE_RETRIES,
                    )

        return call

    @functools.wraps(original)
    def call(self: Any, *args: Any, **kwargs: Any) -> Any:
        for attempt in range(_EMPTY_RESPONSE_RETRIES + 1):
            try:
                return original(self, *args, **kwargs)
            except parse_error as exc:
                if attempt >= _EMPTY_RESPONSE_RETRIES or not is_empty(exc):
                    raise
                logger.warning(
                    "Empty LM response; retrying (%d/%d)",
                    attempt + 1,
                    _EMPTY_RESPONSE_RETRIES,
                )

    return call


def install_adapter_empty_response_retry() -> None:
    """Patch DSPy's base adapter call once to retry empty LM responses."""
    global _INSTALLED
    if _INSTALLED:
        return
    try:
        from dspy.adapters.base import Adapter
        from dspy.utils.exceptions import AdapterParseError
    except ImportError:  # pragma: no cover - dspy is a required dependency
        return
    for attr, is_async in (("__call__", False), ("acall", True)):
        original = getattr(Adapter, attr, None)
        if original is None or getattr(
            original, "__dspy_agent_tools_empty_retry__", False
        ):
            continue
        wrapped = _wrap(original, AdapterParseError, is_async=is_async)
        wrapped.__dspy_agent_tools_empty_retry__ = True
        setattr(Adapter, attr, wrapped)
    _INSTALLED = True
