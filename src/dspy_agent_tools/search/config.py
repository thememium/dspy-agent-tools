"""Engine order, retry policy, limits, and environment settings for searches."""

from __future__ import annotations

import math
import os
import re
from dataclasses import dataclass
from typing import Literal

_REGION_RE = re.compile(r"^[a-z]{2}-[a-z]{2,3}$")
_SAFESEARCH_VALUES = frozenset({"on", "moderate", "off"})

# ddgs builds a fresh HTTP client per instance and randomizes its browser
# profile, including mobile operating systems. Some engines answer a mobile
# profile with a layout their parser cannot read and report "No results found."
# for a query that does have results, while the same engine succeeds with a
# desktop profile. An empty answer is therefore not proof of an empty web;
# retry that engine with a fresh client before moving on. Transport failures
# are different: the engine itself is unreachable, so other engines are tried
# instead of waiting on it. Engines are ordered by observed reliability.
#
# ddgs enables only a subset of its engines and changes that subset between
# releases. engine._resolve_engines intersects these names with the installed
# ddgs registry, so disabled or removed engines are skipped before ddgs sees
# them instead of triggering its invalid-backend warning and "auto" fallback.
SEARCH_ENGINES: tuple[str, ...] = (
    "yahoo",
    "duckduckgo",
    "startpage",
    "wikipedia",
    "grokipedia",
)
NEWS_ENGINES: tuple[str, ...] = ("yahoo", "duckduckgo", "bing")
SEARCH_ENGINE_ATTEMPTS = 4
SEARCH_PASSES = 2
SEARCH_TIMEOUT_S = 8.0
SEARCH_RETRY_BACKOFF_S = 0.5
SEARCH_BUDGET_S = 45.0
_MAX_ERROR_CHARS = 600

SearchKind = Literal["text", "news"]

SEARCH_BACKENDS_ENV = "DSPY_AGENT_TOOLS_SEARCH_BACKENDS"
NEWS_BACKENDS_ENV = "DSPY_AGENT_TOOLS_NEWS_BACKENDS"
SEARCH_TIMEOUT_ENV = "DSPY_AGENT_TOOLS_SEARCH_TIMEOUT"
SEARCH_ATTEMPTS_ENV = "DSPY_AGENT_TOOLS_SEARCH_ATTEMPTS"
SEARCH_PASSES_ENV = "DSPY_AGENT_TOOLS_SEARCH_PASSES"
SEARCH_BUDGET_ENV = "DSPY_AGENT_TOOLS_SEARCH_BUDGET"
SEARCH_BACKOFF_ENV = "DSPY_AGENT_TOOLS_SEARCH_BACKOFF"


@dataclass(frozen=True, slots=True)
class SearchSettings:
    """Resolved defaults for one search kind."""

    engines: tuple[str, ...]
    attempts: int
    passes: int
    timeout: float
    backoff: float
    budget: float


def _env_text(name: str) -> str | None:
    raw = os.environ.get(name)
    if raw is None:
        return None
    stripped = raw.strip()
    return stripped or None


def _env_backends(name: str, default: tuple[str, ...]) -> tuple[str, ...]:
    raw = _env_text(name)
    if raw is None:
        return default
    names = tuple(
        dict.fromkeys(part.strip().lower() for part in raw.split(",") if part.strip())
    )
    if not names or any(part in ("auto", "all") for part in names):
        return default
    return names


def _env_float(
    name: str, default: float, *, minimum: float, exclusive: bool = False
) -> float:
    raw = _env_text(name)
    if raw is None:
        return default
    try:
        value = float(raw)
    except ValueError:
        raise ValueError(f"{name} must be a number, got {raw!r}") from None
    too_small = value <= minimum if exclusive else value < minimum
    if not math.isfinite(value) or too_small:
        relation = f"greater than {minimum:g}" if exclusive else f"at least {minimum:g}"
        raise ValueError(f"{name} must be {relation}, got {raw!r}")
    return value


def _env_int(name: str, default: int, *, minimum: int) -> int:
    raw = _env_text(name)
    if raw is None:
        return default
    try:
        value = int(raw)
    except ValueError:
        raise ValueError(f"{name} must be an integer, got {raw!r}") from None
    if value < minimum:
        raise ValueError(f"{name} must be at least {minimum}, got {raw!r}")
    return value


def load_search_settings(kind: SearchKind) -> SearchSettings:
    """Resolve search settings from the environment and module defaults."""
    if kind == "news":
        engines = _env_backends(NEWS_BACKENDS_ENV, NEWS_ENGINES)
    else:
        engines = _env_backends(SEARCH_BACKENDS_ENV, SEARCH_ENGINES)
    return SearchSettings(
        engines=engines,
        attempts=_env_int(SEARCH_ATTEMPTS_ENV, SEARCH_ENGINE_ATTEMPTS, minimum=1),
        passes=_env_int(SEARCH_PASSES_ENV, SEARCH_PASSES, minimum=1),
        timeout=_env_float(
            SEARCH_TIMEOUT_ENV, SEARCH_TIMEOUT_S, minimum=0.0, exclusive=True
        ),
        backoff=_env_float(SEARCH_BACKOFF_ENV, SEARCH_RETRY_BACKOFF_S, minimum=0.0),
        budget=_env_float(
            SEARCH_BUDGET_ENV, SEARCH_BUDGET_S, minimum=0.0, exclusive=True
        ),
    )
