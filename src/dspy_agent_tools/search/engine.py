"""Query ddgs engines in failover order within a bounded budget."""

from __future__ import annotations

import time
from collections.abc import Sequence
from typing import Any

from .config import _MAX_ERROR_CHARS, _REGION_RE, _SAFESEARCH_VALUES, SearchKind
from .results import _cap


def _normalize_region(region: str | None) -> str:
    """Coerce ``region`` to the '<cc>-<lang>' form ddgs engines require.

    ddgs engines do ``region.split("-")`` and raise an opaque
    ``ValueError`` for anything without exactly one dash (e.g. "us",
    "United States", "").  "wt-wt" (the historical ddgs "no region"
    alias) also breaks engines that use the country code as a subdomain,
    sending requests to wt.wikipedia.org.  Language codes may be two or
    three letters (e.g. "hk-tzh", "tw-tzh").
    """
    r = (region or "").strip().lower()
    if r == "wt-wt":
        return "us-en"
    if _REGION_RE.match(r):
        return r
    return "us-en"


def _normalize_safesearch(safesearch: str | None) -> str:
    """Coerce safesearch to one of the values ddgs engines accept."""
    value = (safesearch or "").strip().lower()
    return value if value in _SAFESEARCH_VALUES else "moderate"


def _available_engines(kind: SearchKind) -> tuple[str, ...]:
    """Return the engines the installed ddgs enables for ``kind``.

    ddgs disables engines by omitting them from its registry. Passing an
    unknown or disabled name makes ddgs log two warnings and silently fall
    back to ``auto``, so callers resolve names against this registry first.
    An empty tuple means the registry could not be inspected.
    """
    try:
        from ddgs.engines import ENGINES
    except ImportError:
        return ()
    return tuple(ENGINES.get(kind, ()))


def _resolve_engines(
    kind: SearchKind,
    preferred: Sequence[str],
) -> tuple[str, ...]:
    """Resolve the ordered engines to try for one search kind.

    Names are lowercased and deduplicated. Names the installed ddgs disables,
    removes, or does not know are skipped before ddgs sees them; engines the
    preferred list does not mention yet are appended in sorted order. If none
    of the preferred names are enabled, every enabled engine is tried.
    """
    candidates = tuple(
        dict.fromkeys(name.strip().lower() for name in preferred if name.strip())
    )
    available = _available_engines(kind)
    if not available:
        return candidates
    valid = tuple(name for name in candidates if name in available)
    if valid:
        extras = tuple(sorted(set(available) - set(valid)))
        return valid + extras
    return tuple(sorted(available))


def _pause(seconds: float, deadline: float) -> None:
    """Sleep briefly between retries, leaving enough budget for another call."""
    if seconds > 0 and time.monotonic() + seconds < deadline:
        time.sleep(seconds)


def _search_engine(
    kind: SearchKind,
    query: str,
    max_results: int,
    region: str | None,
    timelimit: str | None,
    engine: str,
    timeout: int,
    *,
    safesearch: str | None = "moderate",
) -> list[dict[str, Any]]:
    """Query one ddgs backend with a fresh client; raise if it did not answer."""
    from ddgs import DDGS

    client = DDGS(timeout=timeout)
    normalized_region = _normalize_region(region)
    normalized_safesearch = _normalize_safesearch(safesearch)
    if kind == "news":
        return client.news(
            query,
            max_results=max_results,
            region=normalized_region,
            safesearch=normalized_safesearch,
            timelimit=timelimit,
            backend=engine,
        )
    return client.text(
        query,
        max_results=max_results,
        region=normalized_region,
        safesearch=normalized_safesearch,
        timelimit=timelimit,
        backend=engine,
    )


def _search(
    kind: SearchKind,
    query: str,
    *,
    max_results: int,
    region: str | None,
    timelimit: str | None,
    engines: Sequence[str],
    timeout: float,
    attempts: int,
    passes: int,
    budget: float,
    backoff: float,
    safesearch: str | None = "moderate",
) -> tuple[list[dict[str, Any]], str | None, int, int]:
    """Try engines in failover order until one returns results.

    Returns ``(results, error, empty_answers, unavailable_engines)``.
    An engine that answers with no results gets ``attempts`` fresh clients
    because the random browser profile can hide real results. An engine that
    raises a transport error is skipped for the rest of the search. If any
    engine was unreachable, one more pass retries the reachable engines, since
    the missing engine may have been the only one with results.
    """
    deadline = time.monotonic() + budget
    failure: str | None = None
    failures: dict[str, str] = {}
    calls = empties = unavailable = 0
    unreachable: set[str] = set()

    for _pass in range(passes):
        for engine in engines:
            if engine in unreachable:
                continue
            for _attempt in range(attempts):
                remaining = deadline - time.monotonic()
                if remaining < 1:
                    break
                calls += 1
                request_timeout = max(1, int(min(timeout, remaining)))
                try:
                    results = _search_engine(
                        kind,
                        query,
                        max_results,
                        region,
                        timelimit,
                        engine,
                        request_timeout,
                        safesearch=safesearch,
                    )
                except Exception as exc:  # noqa: BLE001 - provider failures are feedback
                    failure = f"{type(exc).__name__}: {exc}"
                    if "no results found" in failure.lower():
                        empties += 1
                        _pause(backoff, deadline)
                        continue
                    unavailable += 1
                    failures.setdefault(engine, failure)
                    unreachable.add(engine)
                    break
                if results:
                    return results, None, empties, unavailable
                empties += 1
                _pause(backoff, deadline)
            if time.monotonic() >= deadline - 1:
                break
        if unavailable == 0 or time.monotonic() >= deadline - 1:
            # Every engine answered, and none had results: another pass would
            # only repeat the same empty answers.
            break

    if unavailable:
        reasons = "; ".join(
            f"{engine}: {_cap(reason, 160)}" for engine, reason in failures.items()
        )
        message = f"No engine returned results (after {calls} attempt(s)); {reasons}"
        if empties:
            message += f"; {empties} empty answer(s)"
        return [], _cap(message, _MAX_ERROR_CHARS), empties, unavailable
    if failure is None:
        failure = "No results found." if empties else "search was not attempted"
    return (
        [],
        _cap(f"{failure} (after {calls} attempt(s))", _MAX_ERROR_CHARS),
        empties,
        unavailable,
    )
