"""Optional metadata shared by discovery, execution and integrations."""

from __future__ import annotations

import inspect
import json
import math
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import Any, cast

type Example = str | dict[str, Any]


@dataclass(frozen=True, slots=True)
class ToolSpec:
    name: str | None = None
    family: str | None = None
    summary: str | None = None
    aliases: tuple[str, ...] = ()
    examples: tuple[Example, ...] = ()
    effects: tuple[str, ...] = ()
    read_only: bool = False
    timeout: float | None = None
    cache_ttl: float | None = None
    speculative: bool = False
    deterministic: bool = False
    latency_hint_ms: float | None = None
    when: str | None = None
    avoid: str | None = None

    @property
    def example_text(self) -> tuple[str, ...]:
        return tuple(
            item
            if isinstance(item, str)
            else json.dumps(item, ensure_ascii=False, allow_nan=False)
            for item in self.examples
        )

    def render(self, original: str | None) -> str:
        """Compose DSPy's description without dropping the execution contract."""
        parts = [self.summary, inspect.cleandoc(original or "")]
        if self.when:
            parts.append(f"Use when: {self.when}")
        if self.avoid:
            parts.append(f"Avoid: {self.avoid}")
        if self.aliases:
            parts.append("Also known as: " + ", ".join(self.aliases))
        if self.examples:
            parts.append("Examples:\n" + "\n".join(f"- {x}" for x in self.example_text))
        effects = (["read-only"] if self.read_only else []) + [
            e for e in self.effects if not (self.read_only and e == "read")
        ]
        if effects:
            parts.append("Effects: " + ", ".join(effects))
        return "\n".join(dict.fromkeys(p for p in parts if p))

    def __post_init__(self):
        for key in ("name", "family", "summary", "when", "avoid"):
            value = getattr(self, key)
            if value is not None and (not isinstance(value, str) or not value.strip()):
                raise ValueError(f"{key} must be a nonempty string")
        for key in ("aliases", "examples", "effects"):
            values = getattr(self, key)
            if isinstance(values, str):
                raise TypeError(f"{key} must be a collection of strings")
            items = tuple(values)
            if key == "examples":
                if any(not isinstance(v, (str, dict)) for v in items):
                    raise ValueError(
                        "Examples must be strings or argument dictionaries"
                    )
                items = tuple(json.loads(json.dumps(v, allow_nan=False)) for v in items)
                object.__setattr__(self, key, items)
                if any(not text.strip() for text in self.example_text):
                    raise ValueError("Examples cannot be blank")
                continue
            if any(not isinstance(v, str) or not v.strip() for v in items):
                raise ValueError(f"{key} must contain nonempty strings")
            object.__setattr__(self, key, items)
        for key in ("read_only", "speculative", "deterministic"):
            if not isinstance(getattr(self, key), bool):
                raise TypeError(f"{key} must be a boolean")
        for value in (self.timeout, self.cache_ttl):
            if value is not None and (not math.isfinite(value) or value <= 0):
                raise ValueError("timeout and cache_ttl must be finite and positive")
        if self.cache_ttl and not self.read_only:
            raise ValueError("Caching requires read_only=True")
        hint = self.latency_hint_ms
        if hint is not None:
            if isinstance(hint, bool) or not isinstance(hint, (int, float)):
                raise TypeError("latency_hint_ms must be a number")
            if not math.isfinite(hint) or hint <= 0:
                raise ValueError("latency_hint_ms must be finite and positive")
        if self.speculative and not self.read_only:
            raise ValueError("speculative=True requires read_only=True")


def tool[F: Callable[..., Any]](
    *,
    name: str | None = None,
    family: str | None = None,
    summary: str | None = None,
    aliases: Iterable[str] = (),
    examples: Iterable[Example] = (),
    when: str | None = None,
    avoid: str | None = None,
    effects: Iterable[str] = (),
    read_only: bool = False,
    timeout: float | None = None,
    cache_ttl: float | None = None,
    speculative: bool = False,
    deterministic: bool = False,
    latency_hint_ms: float | None = None,
) -> Callable[[F], F]:
    """Annotate a callable without wrapping it or changing direct calls."""

    def items[T](values: Iterable[T]) -> tuple[T, ...]:
        if isinstance(values, str):
            raise TypeError("Expected a collection, not a single string")
        return tuple(values)

    spec = ToolSpec(
        name=name,
        family=family,
        summary=summary,
        aliases=items(aliases),
        examples=items(examples),
        effects=items(effects),
        read_only=read_only,
        timeout=timeout,
        cache_ttl=cache_ttl,
        speculative=speculative,
        deterministic=deterministic,
        latency_hint_ms=latency_hint_ms,
        when=when,
        avoid=avoid,
    )

    def decorate(func: F) -> F:
        for example in spec.examples:
            if isinstance(example, dict):
                inspect.signature(func).bind(**example)
        original = vars(func).setdefault("__tool_original_doc__", func.__doc__)
        func.__doc__ = spec.render(original)
        if spec.name:
            cast(Any, func).__name__ = spec.name
        vars(func)["__tool_spec__"] = spec
        return func

    return decorate


def original_doc(value: Any, fallback: str) -> str:
    """Recover the unmodified description for evaluation and retrieval."""
    func = getattr(value, "func", value)
    return getattr(func, "__tool_original_doc__", fallback) or ""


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
