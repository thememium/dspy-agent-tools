"""Tests for engine resolution, failover, retry pauses, and the search budget."""

import sys
import time

import pytest

from dspy_agent_tools.search import engine as engine_module
from dspy_agent_tools.search.config import NEWS_ENGINES, SEARCH_ENGINES
from dspy_agent_tools.search.engine import (
    _available_engines,
    _normalize_region,
    _normalize_safesearch,
    _pause,
    _resolve_engines,
    _search,
)


@pytest.mark.parametrize(
    ("region", "expected"),
    [(None, "us-en"), ("wt-wt", "us-en"), ("US-EN", "us-en"), ("de-de", "de-de")],
)
def test_region_is_normalized_for_the_engines(region, expected):
    assert _normalize_region(region) == expected


@pytest.mark.parametrize(
    ("safesearch", "expected"),
    [
        ("on", "on"),
        ("MODERATE", "moderate"),
        (" off ", "off"),
        ("strict", "moderate"),
        ("", "moderate"),
        (None, "moderate"),
    ],
)
def test_safesearch_is_normalized_for_the_engines(safesearch, expected):
    assert _normalize_safesearch(safesearch) == expected


def test_available_engines_uses_installed_ddgs_registry(fake_ddgs):
    assert _available_engines("text") == SEARCH_ENGINES
    assert _available_engines("news") == NEWS_ENGINES


def test_available_engines_without_registry_falls_back(monkeypatch):
    monkeypatch.setitem(sys.modules, "ddgs.engines", None)
    assert _available_engines("text") == ()


def test_resolve_engines_skips_disabled_and_appends_new_engines(monkeypatch):
    monkeypatch.setattr(
        engine_module,
        "_available_engines",
        lambda kind: ("duckduckgo", "yahoo", "new", "another"),
    )
    assert _resolve_engines("text", (" YAHOO ", "brave", "duckduckgo", "yahoo")) == (
        "yahoo",
        "duckduckgo",
        "another",
        "new",
    )


def test_resolve_engines_falls_back_to_all_available(monkeypatch):
    monkeypatch.setattr(
        engine_module,
        "_available_engines",
        lambda kind: ("yahoo", "duckduckgo"),
    )
    assert _resolve_engines("text", ("brave",)) == ("duckduckgo", "yahoo")


def test_resolve_engines_without_registry_uses_preferred_names(monkeypatch):
    monkeypatch.setattr(engine_module, "_available_engines", lambda kind: ())
    assert _resolve_engines("text", ("yahoo", "duckduckgo")) == (
        "yahoo",
        "duckduckgo",
    )


class TestPause:
    @pytest.fixture
    def slept(self, monkeypatch):
        calls = []
        monkeypatch.setattr(time, "sleep", calls.append)
        return calls

    def test_sleeps_while_budget_allows(self, monkeypatch, slept):
        monkeypatch.setattr(time, "monotonic", lambda: 100.0)
        _pause(0.5, 101.0)
        assert slept == [0.5]

    def test_skips_sleep_when_budget_is_too_tight(self, monkeypatch, slept):
        # Sleeping would land exactly on the deadline, leaving no time to retry.
        monkeypatch.setattr(time, "monotonic", lambda: 100.5)
        _pause(0.5, 101.0)
        assert slept == []

    def test_zero_delay_never_sleeps(self, monkeypatch, slept):
        monkeypatch.setattr(time, "monotonic", lambda: 100.0)
        _pause(0.0, 101.0)
        assert slept == []


def _search_budget(**overrides):
    kwargs = {
        "max_results": 5,
        "region": None,
        "timelimit": None,
        "engines": ("a", "b"),
        "timeout": 8.0,
        "attempts": 2,
        "passes": 2,
        "budget": 10.0,
        "backoff": 0.5,
    }
    kwargs.update(overrides)
    return kwargs


class TestSearchBudget:
    def test_no_attempt_when_budget_is_under_one_second(self, monkeypatch, no_backoff):
        engines = []

        def record(*args, **kwargs):
            engines.append(args[5])
            return []

        monkeypatch.setattr(engine_module, "_search_engine", record)
        monkeypatch.setattr(time, "monotonic", lambda: 0.0)
        result = _search("text", "q", **_search_budget(budget=0.5))
        assert engines == []
        assert result == ([], "search was not attempted (after 0 attempt(s))", 0, 0)

    def test_pass_stops_once_the_deadline_is_near(self, monkeypatch, no_backoff):
        engines = []

        def empty(
            kind,
            query,
            max_results,
            region,
            timelimit,
            engine,
            timeout,
            safesearch="moderate",
        ):
            engines.append(engine)
            return []

        # deadline=10.0; two attempts fit, then the post-engine check is at 9.5.
        times = iter([0.0, 0.0, 1.0, 9.5])
        monkeypatch.setattr(time, "monotonic", lambda: next(times))
        monkeypatch.setattr(engine_module, "_search_engine", empty)
        result = _search("text", "q", **_search_budget())
        assert result == ([], "No results found. (after 2 attempt(s))", 2, 0)
        # Engine "b" is not called: the pass ended with no time left.
        assert engines == ["a", "a"]

    def test_error_names_unreachable_engines_and_empty_answers(
        self, monkeypatch, no_backoff
    ):
        def mixed(
            kind,
            query,
            max_results,
            region,
            timelimit,
            engine,
            timeout,
            safesearch="moderate",
        ):
            if engine == "a":
                raise RuntimeError("connection reset")
            raise RuntimeError("No results found.")

        monkeypatch.setattr(engine_module, "_search_engine", mixed)
        result = _search(
            "text",
            "q",
            **_search_budget(engines=("a", "b"), attempts=1, passes=1),
        )
        assert result[0] == []
        assert result[2] == 1
        assert result[3] == 1
        error = result[1]
        assert error is not None
        assert "No engine returned results" in error
        assert "after 2 attempt(s)" in error
        assert "a: RuntimeError: connection reset" in error
        assert "1 empty answer(s)" in error

    def test_error_lists_all_unreachable_engines_without_empty_note(
        self, monkeypatch, no_backoff
    ):
        def failed(
            kind,
            query,
            max_results,
            region,
            timelimit,
            engine,
            timeout,
            safesearch="moderate",
        ):
            raise RuntimeError("connection reset")

        monkeypatch.setattr(engine_module, "_search_engine", failed)
        result = _search("text", "q", **_search_budget(engines=("a", "b"), passes=1))
        error = result[1]
        assert result[2] == 0 and result[3] == 2
        assert error is not None
        assert "a: RuntimeError: connection reset" in error
        assert "b: RuntimeError: connection reset" in error
        assert "empty answer" not in error
