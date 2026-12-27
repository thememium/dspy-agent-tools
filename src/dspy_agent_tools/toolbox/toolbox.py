"""The :class:`Toolbox` tool catalog."""

from __future__ import annotations

import asyncio
import importlib.metadata
from collections.abc import Callable, Iterable
from typing import TYPE_CHECKING, Any, Literal, Self

from ..spec import spec_of
from ..utils.call import dual
from ..utils.dspy import load_tool
from .catalog import CatalogEntry, _tool_entry
from .execution import Execution, ToolError, ToolResult, Trace, positive
from .facade import _renamed, build_facade
from .retrieval import Embedder, Retrieval

if TYPE_CHECKING:
    from dspy import Tool

_TOOLBOX_MODES = ("search", "code")


def _collect_entries(
    tools: Any, Tool: type[Tool], name_prefix: str
) -> tuple[list[CatalogEntry], list[Any]]:
    """Flatten mixed tool sources into catalog entries and owned sources."""
    entries: list[CatalogEntry] = []
    sources: list[Any] = []
    seen: set[str] = set()

    def add(entry: CatalogEntry) -> None:
        key = entry.name.casefold()
        if key in seen:
            raise ValueError(
                f"Duplicate tool name {entry.name!r}; rename one tool or pass "
                "name_prefix=... to Toolbox."
            )
        seen.add(key)
        entries.append(entry)

    def supplied_entries(node: Any) -> tuple[CatalogEntry, ...] | None:
        """Use an existing catalog (for example ``MCPTools.entries``)."""
        items = getattr(node, "entries", None)
        if (
            not isinstance(items, (list, tuple))
            or not items
            or not isinstance(node, (list, tuple))
            or len(items) != len(node)
        ):
            return None
        if all(isinstance(item, CatalogEntry) for item in items):
            return tuple(items)
        return None

    def walk(node: Any) -> None:
        if isinstance(node, Toolbox):
            sources.append(node)
            for entry in node.entries:
                add(
                    CatalogEntry(
                        name=f"{name_prefix}{entry.name}",
                        description=entry.description,
                        schema=entry.schema,
                        tool=entry.tool,
                    )
                )
            return
        catalog = supplied_entries(node)
        if catalog is not None:
            sources.append(node)
            for entry in catalog:
                add(
                    CatalogEntry(
                        name=f"{name_prefix}{entry.name}",
                        description=entry.description,
                        schema=entry.schema,
                        tool=entry.tool,
                    )
                )
            return
        if isinstance(node, Tool):
            add(_tool_entry(node, name_prefix))
            return
        if callable(node) and not isinstance(node, (str, bytes)):
            add(_tool_entry(Tool(dual(node), name=spec_of(node).name), name_prefix))
            return
        if isinstance(node, (str, bytes)):
            raise TypeError(
                "Toolbox entries must be dspy.Tool, callables, or iterables of "
                f"them; got {type(node).__name__}"
            )
        close = getattr(node, "close", None)
        if callable(close):
            sources.append(node)
        try:
            items = iter(node)
        except TypeError as exc:
            raise TypeError(
                "Toolbox entries must be dspy.Tool, callables, or iterables of "
                f"them; got {type(node).__name__}"
            ) from exc
        for item in items:
            walk(item)

    walk(tools)
    return entries, sources


class Toolbox(list):
    """Tool catalog that loads eagerly or exposes a discovery facade.

    ``Toolbox`` accepts MCP servers (pass the result of ``MCP(...)``), regular
    ``dspy.Tool`` objects, and plain sync or async Python functions, and
    flattens nested lists and generators.

    With the default ``mode=None`` every tool is returned as its own
    ``dspy.Tool`` — the full load. ``mode="search"`` returns three discovery
    tools with text results for ``dspy.ReAct`` / ``dspy.ReActV2``.
    ``mode="code"`` returns the same three tools with structured
    ``list[dict]`` / ``dict`` results for ``dspy.RLM``.

    Tool names must be unique (case-insensitively); use ``name_prefix`` or
    rename the function. Sources that own resources, such as ``MCPTools`` and
    nested ``Toolbox`` instances, are closed by :meth:`close`.

    Example:
        >>> from dspy_agent_tools import MCP, Toolbox, bash_exec, read_file
        >>> catalog = Toolbox(
        ...     [MCP(url="https://example.com/mcp"), bash_exec, read_file],
        ...     mode="search",
        ... )
        >>> agent = dspy.ReActV2("question -> answer", tools=catalog)
    """

    def __init__(
        self,
        tools: Any = (),
        *,
        mode: Literal["search", "code"] | None = None,
        name_prefix: str = "",
        embedder: Embedder | None = None,
        **sandbox_options: Any,
    ) -> None:
        if mode is not None and mode not in _TOOLBOX_MODES:
            raise ValueError(
                f"Unknown mode {mode!r}: expected 'search', 'code', or None"
            )
        if sandbox_options:
            from ..sandbox import Sandbox

            tools = Sandbox(tools, **sandbox_options)
        Tool = load_tool(
            "dspy_agent_tools.Toolbox requires DSPy. Run this in your DSPy environment."
        )
        entries, sources = _collect_entries(tools, Tool, name_prefix)
        super().__init__()
        self.mode = mode
        self.name_prefix = name_prefix
        self._sources = sources
        self._raw_entries = entries
        self._execution = Execution()
        self._embedder = embedder
        self._refresh(False)

    def _refresh(self, managed: bool = True) -> Self:
        entries = [
            self._execution.wrap(e)
            if managed or e.spec.cache_ttl or e.spec.timeout
            else e
            for e in self._raw_entries
        ]
        if self._execution.limit:
            Tool = load_tool("DSPy required")
            page = Tool(dual(self._execution.page), name="read_artifact")
            entries.append(_tool_entry(page, self.name_prefix))
        self.entries = tuple(entries)
        self._retrieval = Retrieval(self.entries, self._embedder)
        if self.mode is None:
            self[:] = [_renamed(e.tool, e.name) for e in entries]
        else:
            self[:] = build_facade(
                entries,
                mode=self.mode,
                name_prefix=self.name_prefix,
                retrieval=self._retrieval,
            )
        return self

    def search(self, query: str, limit: int = 5) -> list[CatalogEntry]:
        """Rank the underlying tools without running any tool."""
        return self._retrieval.search(query, limit)

    @classmethod
    def from_plugins(cls, *names: str, **options: Any) -> Self:
        """Load only explicitly named, installed tool factories."""
        points = importlib.metadata.entry_points(group="dspy_agent_tools")
        selected = []
        for name in names:
            matches = [ep for ep in points if ep.name == name]
            if len(matches) != 1 or matches[0] in selected:
                raise ValueError(f"Expected one unique installed plugin named {name!r}")
            selected.append(matches[0])
        sources = []
        try:
            for ep in selected:
                sources.append(ep.load()())
            return cls(sources, **options)
        except BaseException:
            for source in reversed(sources):
                if callable(close := getattr(source, "close", None)):
                    close()
            raise

    def as_mcp_server(self, name: str = "dspy-agent-tools") -> Any:
        """Build an MCP server without starting a transport."""
        from ..mcp.export import server

        return server(self, name)

    def with_timeout(self, seconds: float) -> Self:
        positive(seconds)
        self._execution.timeout = seconds
        return self._refresh()

    def with_retries(self, retries: int) -> Self:
        if not isinstance(retries, int) or retries < 0:
            raise ValueError("retries must be a nonnegative integer")
        self._execution.retries = retries
        return self._refresh()

    def with_cache(self, ttl: float) -> Self:
        positive(ttl)
        self._execution.cache_ttl = ttl
        return self._refresh()

    def with_output_limit(
        self, *, tokens: int | None = None, chars: int | None = None
    ) -> Self:
        """Page output by characters or approximate tokens (four characters each)."""
        if (tokens is None) == (chars is None):
            raise ValueError("Choose exactly one of tokens or chars")
        limit = tokens * 4 if tokens is not None else chars
        if not isinstance(limit, int) or limit < 1:
            raise ValueError("Expected a positive integer limit")
        if any(
            e.name.casefold() == f"{self.name_prefix}read_artifact".casefold()
            for e in self._raw_entries
        ):
            raise ValueError("read_artifact conflicts with an existing tool")
        self._execution.limit = limit
        return self._refresh()

    def with_tracing(self) -> Self:
        self._execution.tracing = True
        return self._refresh()

    @property
    def traces(self) -> tuple[Trace, ...]:
        return tuple(self._execution.traces)

    def with_approval(
        self, names: Iterable[str], approve: Callable[..., Any] | None = None
    ) -> Self:
        """Require an explicit True from a sync or async callback before dispatch."""
        requested = {names} if isinstance(names, str) else set(names)
        unknown = requested - {e.name for e in self._raw_entries}
        if unknown:
            raise ValueError(f"Unknown tools: {sorted(unknown)}")
        self._execution.approvals.update(dict.fromkeys(requested, approve))
        return self._refresh()

    def with_sandbox(self, **options: Any) -> Self:
        """Move execution into a Sandbox while keeping policies on the host."""
        from ..sandbox import Sandbox

        if isinstance(self, Sandbox) or any(
            isinstance(source, Sandbox) for source in self._sources
        ):
            raise ValueError("Toolbox is already sandboxed")
        if "name_prefix" in options or "mode" in options:
            raise ValueError("Set name_prefix and mode on Toolbox")
        guest = Sandbox(
            [_renamed(e.tool, e.name) for e in self._raw_entries], **options
        )
        self._sources.insert(0, guest)
        self._raw_entries = list(guest._raw_entries)
        self._execution.close()
        return self._refresh()

    def read_artifact(self, handle: str, offset: int = 0) -> dict[str, Any]:
        return self._execution.page(handle, offset)

    async def acall(self, tool_name: str, /, **arguments: Any) -> ToolResult:
        """Run by catalog name, independent of the agent's discovery mode."""
        for entry in self._raw_entries:
            if entry.name.casefold() == tool_name.casefold():
                return await self._execution.run(entry, arguments)
        if self._execution.limit and tool_name == f"{self.name_prefix}read_artifact":
            try:
                return ToolResult(data=self.read_artifact(**arguments))
            except (KeyError, TypeError, ValueError) as exc:
                return ToolResult(error=ToolError("INVALID_ARGUMENT", str(exc)))
        return ToolResult(
            error=ToolError(
                "UNKNOWN_TOOL",
                f"Unknown tool {tool_name!r}",
                suggestion="Search the catalog for a valid name.",
            )
        )

    def call(self, tool_name: str, /, **arguments: Any) -> ToolResult:
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            return asyncio.run(self.acall(tool_name, **arguments))
        raise RuntimeError("Use await toolbox.acall() inside an event loop")

    def close(self) -> None:
        """Close every source that owns resources. Safe to call repeatedly."""
        self._execution.close()
        for source in self._sources:
            close = getattr(source, "close", None)
            if callable(close):
                close()
        self._sources.clear()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(self, *exc_info: object) -> None:
        self._execution.close()
        for source in self._sources:
            if callable(aclose := getattr(source, "aclose", None)):
                await aclose()
            elif callable(close := getattr(source, "close", None)):
                close()
        self._sources.clear()

    def __add__(self, other: Any) -> Toolbox:
        return Toolbox([self, other], mode=self.mode, embedder=self._embedder)

    def __radd__(self, other: Any) -> Toolbox:
        return Toolbox([other, self], mode=self.mode, embedder=self._embedder)

    def __iadd__(self, other: Any) -> Self:
        return self + other
