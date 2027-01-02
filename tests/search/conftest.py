"""Fixtures shared by the search tests."""

import sys

import pytest

from dspy_agent_tools.search import engine as engine_module

from .fakes import FakeDDGS, FakeDdgsEnginesModule, FakeDdgsModule


@pytest.fixture
def fake_ddgs(monkeypatch):
    FakeDDGS.calls = []
    FakeDDGS.timeouts = []
    module = FakeDdgsModule("ddgs")
    engines = FakeDdgsEnginesModule("ddgs.engines")
    module.engines = engines
    module.__path__ = []
    monkeypatch.setitem(sys.modules, "ddgs", module)
    monkeypatch.setitem(sys.modules, "ddgs.engines", engines)
    return FakeDDGS


@pytest.fixture
def no_backoff(monkeypatch):
    monkeypatch.setattr(engine_module, "_pause", lambda *_args: None)
