"""DSPy integration shared by every tool family.

DSPy is an optional dependency for the bare package, so ``dspy.Tool`` is
imported on first use. Tool catalogs that must call async tools from the
synchronous path share one cached subclass instead of mutating global DSPy
settings.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, cast

if TYPE_CHECKING:
    from dspy import Tool


def load_tool(message: str) -> type[Tool]:
    """Import ``dspy.Tool`` on first use, or raise ``message``."""
    try:
        from dspy import Tool
    except ImportError as exc:  # pragma: no cover - depends on the environment
        raise ImportError(message) from exc
    return Tool


_SYNC_TOOL_CLASSES: dict[bool, Any] = {}

_SANDBOX_EXTRAS_ATTR = "__dspy_agent_tools_sandbox_extras__"


def _mark_sandbox_extras(func: Any, *extras: str) -> Any:
    """Record package extras a sandbox guest needs to import ``func``."""
    current = tuple(getattr(func, _SANDBOX_EXTRAS_ATTR, ()))
    try:
        setattr(func, _SANDBOX_EXTRAS_ATTR, tuple(dict.fromkeys((*current, *extras))))
    except (AttributeError, TypeError):  # pragma: no cover - builtins
        pass
    return func


def _sandbox_extras(value: Any) -> tuple[str, ...]:
    """Extras recorded on a ``dspy.Tool`` or raw callable."""
    func = getattr(value, "func", value)
    return tuple(getattr(func, _SANDBOX_EXTRAS_ATTR, ()))


def sync_tool_class(*, drop_nulls: bool = False) -> type[Tool]:
    """Build once a ``Tool`` whose sync path converts async results.

    ``dspy.Tool.__call__`` refuses to run an async function unless
    ``allow_tool_async_sync_conversion`` is set. Enabling it inside the tool
    call keeps ``agent(...)`` working without mutating global DSPy settings,
    and leaves ``acall`` fully asynchronous.

    ``drop_nulls`` treats ``None`` as "not supplied" only when the argument's
    JSON schema rejects null. Nullable MCP arguments retain explicit nulls;
    local Python tools keep all explicit ``None`` values.
    """
    import dspy
    from dspy import Tool as DspyTool

    cached = _SYNC_TOOL_CLASSES.get(drop_nulls)
    if cached is not None:
        return cast(type[DspyTool], cached)

    class _SyncCapableTool(DspyTool):
        def __call__(self, **kwargs: Any) -> Any:
            with dspy.context(allow_tool_async_sync_conversion=True):
                return super().__call__(**self._prepare(kwargs))

        async def acall(self, **kwargs: Any) -> Any:
            return await super().acall(**self._prepare(kwargs))

        def _prepare(self, kwargs: dict[str, Any]) -> dict[str, Any]:
            if not drop_nulls:
                return kwargs
            from jsonschema.validators import validator_for

            schemas = self.args or {}
            return {
                name: value
                for name, value in kwargs.items()
                if value is not None
                or (
                    name in schemas
                    and validator_for(schemas[name])(schemas[name]).is_valid(None)
                )
            }

    _SYNC_TOOL_CLASSES[drop_nulls] = _SyncCapableTool
    return _SyncCapableTool
