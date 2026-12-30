"""OpenTelemetry spans for plain DSPy modules, LMs, and tools.

Importing :mod:`dspy_agent_tools` installs a DSPy callback that emits spans
whenever an OpenTelemetry ``TracerProvider`` is configured, for example by
``dspy_agent_tools.otel()``. No durable wrapper is required.
"""

from __future__ import annotations

import contextvars
import json
from importlib.util import find_spec
from typing import Any

INSTRUMENTATION_NAME = "dspy_agent_tools"

_CURRENT_SPANS: contextvars.ContextVar[dict[str, tuple[Any, Any, Any]] | None] = (
    contextvars.ContextVar("dspy_agent_tools_current_spans", default=None)
)
_INSTALLED = False
_CALLBACK: Any = None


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


def _configured_tracer() -> tuple[Any, Any, Any] | None:
    try:
        from opentelemetry import context as otel_context
        from opentelemetry import trace as otel_trace
    except ImportError:
        return None
    provider = otel_trace.get_tracer_provider()
    proxy_type = getattr(otel_trace, "ProxyTracerProvider", None)
    if proxy_type is not None and isinstance(provider, proxy_type):
        return None
    return otel_trace, otel_context, otel_trace.get_tracer(INSTRUMENTATION_NAME)


def _module_name(instance: Any) -> str:
    return type(instance).__name__ or "module"


def _lm_name(instance: Any) -> str:
    model = getattr(instance, "model", None)
    return str(model) if model else type(instance).__name__


def _tool_name(instance: Any) -> str:
    name = getattr(instance, "name", None)
    if name:
        return str(name)
    func = getattr(instance, "func", None)
    return str(getattr(func, "__name__", None) or type(instance).__name__)


def _build_callback() -> Any:
    from dspy.utils.callback import BaseCallback

    class _DspyTracingCallback(BaseCallback):
        def _start(
            self,
            call_id: str,
            span_name: str,
            kind: str,
            instance_name: str,
            inputs: dict[str, Any],
        ) -> None:
            configured = _configured_tracer()
            if configured is None:
                return
            otel_trace, otel_context, tracer = configured
            attributes = {
                "dspy.kind": kind,
                "dspy.name": instance_name,
                "input": _attribute_value(inputs),
            }
            span = tracer.start_span(span_name, attributes=attributes)
            token = otel_context.attach(otel_trace.set_span_in_context(span))
            spans = dict(_CURRENT_SPANS.get() or {})
            spans[call_id] = (span, token, otel_context)
            _CURRENT_SPANS.set(spans)

        def _end(
            self,
            call_id: str,
            outputs: Any | None,
            exception: BaseException | None,
        ) -> None:
            spans = dict(_CURRENT_SPANS.get() or {})
            entry = spans.pop(call_id, None)
            if entry is None:
                return
            _CURRENT_SPANS.set(spans)
            span, token, otel_context = entry
            try:
                if exception is not None:
                    from opentelemetry.trace import Status, StatusCode

                    span.record_exception(exception)
                    span.set_status(Status(StatusCode.ERROR, str(exception)))
                elif outputs is not None:
                    span.set_attribute("output", _attribute_value(outputs))
            finally:
                otel_context.detach(token)
                span.end()

        def on_module_start(
            self, call_id: str, instance: Any, inputs: dict[str, Any]
        ) -> None:
            name = _module_name(instance)
            self._start(call_id, f"dspy.module.{name}", "module", name, inputs)

        def on_module_end(
            self,
            call_id: str,
            outputs: Any | None,
            exception: BaseException | None = None,
        ) -> None:
            self._end(call_id, outputs, exception)

        def on_lm_start(
            self, call_id: str, instance: Any, inputs: dict[str, Any]
        ) -> None:
            name = _lm_name(instance)
            self._start(call_id, f"dspy.lm.{name}", "lm", name, inputs)

        def on_lm_end(
            self,
            call_id: str,
            outputs: Any | None,
            exception: BaseException | None = None,
        ) -> None:
            self._end(call_id, outputs, exception)

        def on_tool_start(
            self, call_id: str, instance: Any, inputs: dict[str, Any]
        ) -> None:
            name = _tool_name(instance)
            self._start(call_id, f"dspy.tool.{name}", "tool", name, inputs)

        def on_tool_end(
            self,
            call_id: str,
            outputs: Any | None,
            exception: BaseException | None = None,
        ) -> None:
            self._end(call_id, outputs, exception)

    return _DspyTracingCallback()


def install_tracing() -> None:
    """Install the DSPy callback once when OpenTelemetry is available."""
    global _INSTALLED, _CALLBACK
    if _INSTALLED or find_spec("opentelemetry") is None:
        return
    try:
        import dspy
        import dspy.utils.callback as callback_module
    except ImportError:  # pragma: no cover - dspy is a required dependency
        return
    callback = _build_callback()
    _CALLBACK = callback
    register = getattr(callback_module, "register_callback", None)
    if register is not None:
        register(callback)
    else:  # DSPy < 3.5: no process-wide callback registry yet.
        existing = list(dspy.settings.get("callbacks", []))
        if callback not in existing:
            dspy.settings.configure(callbacks=[*existing, callback])
    _INSTALLED = True
