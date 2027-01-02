"""Tests for search environment settings."""

import pytest

from dspy_agent_tools.search import config


@pytest.fixture(autouse=True)
def clean_search_env(monkeypatch):
    for name in (
        config.SEARCH_BACKENDS_ENV,
        config.NEWS_BACKENDS_ENV,
        config.SEARCH_TIMEOUT_ENV,
        config.SEARCH_ATTEMPTS_ENV,
        config.SEARCH_PASSES_ENV,
        config.SEARCH_BUDGET_ENV,
        config.SEARCH_BACKOFF_ENV,
    ):
        monkeypatch.delenv(name, raising=False)


def test_defaults_for_text_and_news():
    text = config.load_search_settings("text")
    assert text == config.SearchSettings(
        engines=config.SEARCH_ENGINES,
        attempts=config.SEARCH_ENGINE_ATTEMPTS,
        passes=config.SEARCH_PASSES,
        timeout=config.SEARCH_TIMEOUT_S,
        backoff=config.SEARCH_RETRY_BACKOFF_S,
        budget=config.SEARCH_BUDGET_S,
    )
    news = config.load_search_settings("news")
    assert news.engines == config.NEWS_ENGINES
    assert news.timeout == config.SEARCH_TIMEOUT_S


def test_env_overrides_backends_and_retry_policy(monkeypatch):
    monkeypatch.setenv(
        config.SEARCH_BACKENDS_ENV, " DuckDuckGo, startpage, duckduckgo "
    )
    monkeypatch.setenv(config.SEARCH_ATTEMPTS_ENV, "2")
    monkeypatch.setenv(config.SEARCH_PASSES_ENV, "1")
    monkeypatch.setenv(config.SEARCH_TIMEOUT_ENV, "3.5")
    monkeypatch.setenv(config.SEARCH_BACKOFF_ENV, "0")
    monkeypatch.setenv(config.SEARCH_BUDGET_ENV, "12")
    settings = config.load_search_settings("text")
    assert settings == config.SearchSettings(
        engines=("duckduckgo", "startpage"),
        attempts=2,
        passes=1,
        timeout=3.5,
        backoff=0.0,
        budget=12.0,
    )


def test_env_overrides_news_backends(monkeypatch):
    monkeypatch.setenv(config.NEWS_BACKENDS_ENV, "bing, yahoo")
    assert config.load_search_settings("news").engines == ("bing", "yahoo")


@pytest.mark.parametrize("value", ["", "   ", " , ", "auto", "all", "auto,bing"])
def test_empty_or_auto_env_backends_fall_back_to_defaults(monkeypatch, value):
    monkeypatch.setenv(config.SEARCH_BACKENDS_ENV, value)
    assert config.load_search_settings("text").engines == config.SEARCH_ENGINES


@pytest.mark.parametrize("name", [config.SEARCH_TIMEOUT_ENV, config.SEARCH_BUDGET_ENV])
def test_nonpositive_time_settings_rejected(monkeypatch, name):
    monkeypatch.setenv(name, "0")
    with pytest.raises(ValueError, match="greater than 0"):
        config.load_search_settings("text")


@pytest.mark.parametrize(
    "name",
    [
        config.SEARCH_TIMEOUT_ENV,
        config.SEARCH_BUDGET_ENV,
        config.SEARCH_BACKOFF_ENV,
    ],
)
@pytest.mark.parametrize("value", ["soon", "nan", "inf"])
def test_non_numeric_time_settings_rejected(monkeypatch, name, value):
    monkeypatch.setenv(name, value)
    with pytest.raises(ValueError, match="must be"):
        config.load_search_settings("text")


def test_negative_backoff_rejected(monkeypatch):
    monkeypatch.setenv(config.SEARCH_BACKOFF_ENV, "-0.1")
    with pytest.raises(ValueError, match="at least 0"):
        config.load_search_settings("text")


@pytest.mark.parametrize("name", [config.SEARCH_ATTEMPTS_ENV, config.SEARCH_PASSES_ENV])
def test_non_integer_retry_settings_rejected(monkeypatch, name):
    monkeypatch.setenv(name, "many")
    with pytest.raises(ValueError, match="must be an integer"):
        config.load_search_settings("text")


@pytest.mark.parametrize("name", [config.SEARCH_ATTEMPTS_ENV, config.SEARCH_PASSES_ENV])
def test_too_small_retry_settings_rejected(monkeypatch, name):
    monkeypatch.setenv(name, "0")
    with pytest.raises(ValueError, match="at least 1"):
        config.load_search_settings("text")


@pytest.mark.parametrize("value", ["", "   "])
def test_blank_numeric_env_uses_default(monkeypatch, value):
    monkeypatch.setenv(config.SEARCH_TIMEOUT_ENV, value)
    assert config.load_search_settings("text").timeout == config.SEARCH_TIMEOUT_S
