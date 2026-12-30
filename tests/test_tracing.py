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
