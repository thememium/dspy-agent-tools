"""Public web and news search tools."""

from __future__ import annotations

import time
from typing import Any

from ..spec import tool
from ..utils.call import dual
from .config import SearchKind, load_search_settings
from .engine import _resolve_engines, _search
from .results import _result_payload

# Reserve part of a web search's budget for the news fallback used when primary
# engines are unreachable. Both phases still share one budget.
_PRIMARY_BUDGET_SHARE = 0.5


def _fallback_to_news(
    query: str,
    *,
    max_results: int,
    region: str | None,
    timelimit: str | None,
    safesearch: str | None,
    started: float,
    budget: float,
) -> list[dict[str, Any]]:
    remaining = budget - (time.monotonic() - started)
    if remaining < 1:
        return []
    settings = load_search_settings("news")
    engines = _resolve_engines("news", settings.engines)
    results, _error, _empties, _unavailable = _search(
        "news",
        query,
        max_results=max_results,
        region=region,
        timelimit=timelimit,
        engines=engines,
        timeout=min(settings.timeout, remaining),
        attempts=settings.attempts,
        passes=settings.passes,
        budget=remaining,
        backoff=settings.backoff,
        safesearch=safesearch,
    )
    return [
        {
            "title": str(result.get("title", "")),
            "href": str(result.get("url", "")),
            "body": str(result.get("body", "")),
        }
        for result in results
    ]


def _run_search(
    kind: SearchKind,
    query: str,
    *,
    max_results: int,
    region: str | None,
    timelimit: str | None,
    safesearch: str | None,
) -> dict:
    try:
        settings = load_search_settings(kind)
    except ValueError as exc:
        return _result_payload(kind, query, [], "error", str(exc))
    engines = _resolve_engines(kind, settings.engines)
    fallback = kind == "text"
    budget = settings.budget
    started = time.monotonic()
    results, error, empties, unavailable = _search(
        kind,
        query,
        max_results=max_results,
        region=region,
        timelimit=timelimit,
        engines=engines,
        timeout=settings.timeout,
        attempts=settings.attempts,
        passes=settings.passes,
        budget=budget * _PRIMARY_BUDGET_SHARE if fallback else budget,
        backoff=settings.backoff,
        safesearch=safesearch,
    )
    if not results and fallback and unavailable:
        results = _fallback_to_news(
            query,
            max_results=max_results,
            region=region,
            timelimit=timelimit,
            safesearch=safesearch,
            started=started,
            budget=budget,
        )
    if results:
        return _result_payload(kind, query, results, "ok", None)
    status = "no_results" if empties and not unavailable else "error"
    return _result_payload(kind, query, [], status, error)


@tool(
    when="You need to find sources about a topic.",
    examples=[{"query": "Python packaging guide"}],
    family="web",
    aliases=["internet search", "online lookup"],
    effects=["network"],
    read_only=True,
)
@dual
def web_search(
    query: str,
    max_results: int = 5,
    region: str | None = "us-en",
    timelimit: str | None = None,
    safesearch: str | None = "moderate",
) -> dict:
    """Search the web and return results with an explicit status.

    Returns `query`, `results` (`title`, `href`, `body`), `count`, and
    `status`: `ok`, `no_results` (engines answered but found nothing), or
    `error` (no engine answered). Check `status` before using results; an
    `error` includes the attempt count and unreachable engines. Engines are
    tried in the configured failover order inside a bounded budget: an empty
    answer is retried with a fresh client because its random browser profile
    can hide results, while an unreachable engine is skipped so the next one
    can answer. News engines are tried as a last resort when the web engines
    are unreachable.

    `region` must be a country-language code like "us-en", "uk-en", "de-de";
    other values (including None) are coerced to "us-en". `timelimit` filters
    by recency: "d" (day), "w" (week), "m" (month), "y" (year), or None.
    `safesearch` is "on", "moderate", or "off" (other values are coerced to
    "moderate"). The engine order and retry policy are configured with the
    DSPY_AGENT_TOOLS_SEARCH_* environment variables.
    """
    return _run_search(
        "text",
        query,
        max_results=max_results,
        region=region,
        timelimit=timelimit,
        safesearch=safesearch,
    )


@tool(
    when="You need reporting on recent events.",
    examples=[{"query": "space exploration", "timelimit": "w"}],
    family="web",
    aliases=["latest headlines", "current events", "breaking news"],
    effects=["network"],
    read_only=True,
)
@dual
def web_news(
    query: str,
    max_results: int = 5,
    timelimit: str | None = None,
    region: str | None = "us-en",
    safesearch: str | None = "moderate",
) -> dict:
    """Search news and return recent results with an explicit status.

    Returns `query`, `results` (`title`, `url`, `body`, `source`, `date`),
    `count`, and `status`: `ok`, `no_results`, or `error`. Engines are tried
    in failover order with the same retry behaviour as `web_search`.
    `region` and `safesearch` work as in `web_search`; `timelimit` filters by
    recency: "d", "w", "m", "y", or None.
    """
    return _run_search(
        "news",
        query,
        max_results=max_results,
        region=region,
        timelimit=timelimit,
        safesearch=safesearch,
    )
