"""Optional metadata shared by discovery, execution and integrations."""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True, slots=True)
class ToolSpec:
    name: str | None = None
    family: str | None = None
    summary: str | None = None
    aliases: tuple[str, ...] = ()
    examples: tuple[str, ...] = ()
    effects: tuple[str, ...] = ()
    read_only: bool = False
    timeout: float | None = None
    cache_ttl: float | None = None

    def __post_init__(self):
        for key in ("name", "family", "summary"):
            value = getattr(self, key)
            if value is not None and (not isinstance(value, str) or not value.strip()):
                raise ValueError(f"{key} must be a nonempty string")
        for key in ("aliases", "examples", "effects"):
            values = getattr(self, key)
            if isinstance(values, str):
                raise TypeError(f"{key} must be a collection of strings")
            items = tuple(values)
            if any(not isinstance(v, str) or not v.strip() for v in items):
                raise ValueError(f"{key} must contain nonempty strings")
            object.__setattr__(self, key, items)
        if not isinstance(self.read_only, bool):
            raise TypeError("read_only must be a boolean")
        for value in (self.timeout, self.cache_ttl):
            if value is not None and (not math.isfinite(value) or value <= 0):
                raise ValueError("timeout and cache_ttl must be finite and positive")
        if self.cache_ttl and not self.read_only:
            raise ValueError("Caching requires read_only=True")


def tool[F: Callable[..., Any]](
    *,
    name: str | None = None,
    family: str | None = None,
    summary: str | None = None,
    aliases: Iterable[str] = (),
    examples: Iterable[str] = (),
    effects: Iterable[str] = (),
    read_only: bool = False,
    timeout: float | None = None,
    cache_ttl: float | None = None,
) -> Callable[[F], F]:
    """Annotate a callable without wrapping it or changing direct calls."""

    def strings(values: Iterable[str]) -> tuple[str, ...]:
        if isinstance(values, str):
            raise TypeError("Expected a collection of strings")
        return tuple(values)

    spec = ToolSpec(
        name,
        family,
        summary,
        strings(aliases),
        strings(examples),
        strings(effects),
        read_only,
        timeout,
        cache_ttl,
    )

    def decorate(func: F) -> F:
        vars(func)["__tool_spec__"] = spec
        return func

    return decorate


def spec_of(value: Any) -> ToolSpec:
    func = getattr(value, "func", value)
    explicit = getattr(func, "__tool_spec__", None)
    if isinstance(explicit, ToolSpec):
        return explicit
    if (getattr(func, "__module__", None) or "").startswith(
        "dspy_agent_tools.browser."
    ):
        return ToolSpec(family="browser", effects=("browser",))
    return ToolSpec()
