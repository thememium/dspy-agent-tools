"""Attach durable payload data to the active OpenTelemetry span."""

from __future__ import annotations

import json
from typing import Any


def _attribute_value(value: Any) -> Any:
    if isinstance(value, str):
        return value
    if isinstance(value, (bool, int, float)):
        return value
    if isinstance(value, bytes):
        return f"<bytes:{len(value)}>"
    try:
        return json.dumps(
            value,
            ensure_ascii=False,
            separators=(",", ":"),
            default=str,
        )
    except (TypeError, ValueError):
        return str(value)


def set_span_attributes(**attributes: Any) -> None:
    """Set input/output attributes on the current span when tracing is active.

    OpenTelemetry is optional. When no provider is installed, the current span
    is non-recording, or the API is unavailable, this is a no-op. Structured
    values are serialized as JSON; strings and scalars are stored verbatim.
    """
    try:
        from opentelemetry import trace
    except ImportError:  # pragma: no cover - OpenTelemetry is optional
        return
    span = trace.get_current_span()
    if span is None or not span.is_recording():
        return
    for key, value in attributes.items():
        if value is not None:
            span.set_attribute(key, _attribute_value(value))
