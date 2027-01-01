"""OpenTelemetry instrumentation for plain DSPy calls."""

from __future__ import annotations

import pytest

pytest.importorskip("opentelemetry.sdk.trace")

import dspy
from opentelemetry import trace
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.trace import StatusCode

import dspy_agent_tools  # noqa: F401  # installs the DSPy tracing callback
from dspy_agent_tools.tracing import install_tracing


@pytest.fixture(scope="module")
def exporter():
    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    trace.set_tracer_provider(provider)
    yield exporter
    exporter.clear()


@pytest.fixture(autouse=True)
def clear_spans(exporter):
    exporter.clear()
    yield
    exporter.clear()


class _Inner(dspy.Module):
    def forward(self, question: str) -> dspy.Prediction:
        return dspy.Prediction(answer="inner")


class _Outer(dspy.Module):
    def __init__(self) -> None:
        super().__init__()
        self.inner = _Inner()

    def forward(self, question: str) -> dspy.Prediction:
        return self.inner(question=question)


def _span(exporter, name):
    spans = [span for span in exporter.get_finished_spans() if span.name == name]
    assert len(spans) == 1, [span.name for span in exporter.get_finished_spans()]
    return spans[0]


def test_plain_module_emits_nested_spans(exporter):
    _Outer()(question="hi")

    outer = _span(exporter, "dspy.module._Outer")
    inner = _span(exporter, "dspy.module._Inner")
    assert outer.attributes["dspy.kind"] == "module"
    assert outer.attributes["dspy.name"] == "_Outer"
    assert '"question":"hi"' in outer.attributes["input"]
    assert inner.parent.span_id == outer.context.span_id


def test_module_exception_marks_span_error(exporter):
    class _Broken(dspy.Module):
        def forward(self, question: str) -> dspy.Prediction:
            raise ValueError("boom")

    with pytest.raises(ValueError, match="boom"):
        _Broken()(question="hi")

    span = _span(exporter, "dspy.module._Broken")
    assert span.status.status_code == StatusCode.ERROR


def test_tool_call_emits_span(exporter):
    tool = dspy.Tool(lambda value: value + 1, name="increment")
    assert tool(value=1) == 2

    span = _span(exporter, "dspy.tool.increment")
    assert span.attributes["dspy.kind"] == "tool"
    assert span.attributes["dspy.name"] == "increment"


def test_install_tracing_is_idempotent():
    install_tracing()
    install_tracing()


def test_attribute_value_handles_bytes_and_unserializable_values():

    from dspy_agent_tools import tracing

    assert tracing._attribute_value("text") == "text"
    assert tracing._attribute_value(b"abc") == "<bytes:3>"
    value = {object(): 1}
    assert tracing._attribute_value(value) == str(value)


def test_configured_tracer_returns_none_without_opentelemetry(monkeypatch):
    import sys

    from dspy_agent_tools import tracing

    monkeypatch.setitem(sys.modules, "opentelemetry", None)
    assert tracing._configured_tracer() is None


def test_tool_name_falls_back_to_function_then_class_name():
    from types import SimpleNamespace

    from dspy_agent_tools import tracing

    def named() -> None:
        pass

    assert tracing._tool_name(SimpleNamespace(name="x")) == "x"
    assert tracing._tool_name(SimpleNamespace(func=named)) == "named"

    class NoName:
        pass

    assert tracing._tool_name(NoName()) == "NoName"


def test_install_tracing_falls_back_to_settings_callbacks(monkeypatch):
    from types import SimpleNamespace

    import dspy
    import dspy.utils.callback as callback_module

    from dspy_agent_tools import tracing

    monkeypatch.setattr(tracing, "_INSTALLED", False)
    monkeypatch.delattr(callback_module, "register_callback", raising=False)
    configured: list[dict[str, object]] = []
    fake_settings = SimpleNamespace(
        get=lambda key, default=None: [] if key == "callbacks" else default,
        configure=lambda **kwargs: configured.append(kwargs),
    )
    monkeypatch.setattr(dspy, "settings", fake_settings)
    tracing.install_tracing()
    assert configured == [{"callbacks": [tracing._CALLBACK]}]
    assert tracing._INSTALLED is True


def test_install_tracing_registers_callback(monkeypatch):
    import dspy.utils.callback as callback_module

    from dspy_agent_tools import tracing

    registered = []
    monkeypatch.setattr(tracing, "_INSTALLED", False)
    monkeypatch.setattr(
        callback_module,
        "register_callback",
        lambda cb: registered.append(cb),
        raising=False,
    )
    tracing.install_tracing()
    assert len(registered) == 1
    assert tracing._INSTALLED is True
