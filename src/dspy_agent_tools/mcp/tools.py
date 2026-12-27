"""MCP server transports and the public ``MCP`` / ``MCPTools`` API."""

from __future__ import annotations

import importlib
import time
from collections.abc import Awaitable, Callable, Sequence
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Literal, Self, cast

from ..spec import ToolSpec
from ..toolbox.catalog import CatalogEntry
from ..utils.call import dual
from ..utils.dspy import _mark_sandbox_extras
from .adapter import (
    _accepted_kwargs,
    _as_sync_capable,
    _dspy_compatible,
    _mcp_signature,
    _read_only,
    _schema_tool,
    _zero_arg_factory,
)
from .connection import (
    _CONNECTIONS,
    DEFAULT_STARTUP_TIMEOUT,
    _Connection,
    _load,
    _SessionProxy,
)
from .oauth import MCPOAuth
from .primitives import (
    MCPPrompt,
    MCPPromptResult,
    MCPResource,
    MCPResourceResult,
    MCPResourceTemplate,
    _field,
    expand_uri_template,
    prompt_from_mcp,
    prompt_result_from_mcp,
    prompt_schema,
    prompt_value,
    resource_from_mcp,
    resource_result_from_mcp,
    resource_template_from_mcp,
    resource_value,
    template_schema,
    uri_matches_template,
)
from .retry import _HTTPFailures, _retrying, _watch_http_failures

DEFAULT_TOOL_RETRY_TIMEOUT = 30.0  # seconds
_EMPTY_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {},
    "required": [],
    "additionalProperties": False,
}


class MCPTools(list):
    """List of ``dspy.Tool`` backed by a live MCP server process.

    Behaves like a normal list, so it can be passed directly as ``tools=``,
    concatenated with regular DSPy tools (``tools + [bash_exec]`` and
    ``[bash_exec] + tools`` both keep the MCP connections attached), or
    unpacked. ``entries`` keeps the exact ``CatalogEntry`` metadata (including
    the server's JSON input schema) for ``Toolbox``. The server is stopped
    automatically once neither this list nor any of its tools is referenced any
    more (and at interpreter exit); call :meth:`close` (or use it as a context
    manager) only to stop it early.

    ``prompts``, ``resources``, and ``resource_templates`` retain the server's
    MCP metadata. :meth:`get_prompt` and :meth:`read_resource` fetch them by
    prompt name or resource URI; they work synchronously and, from a running
    event loop, return an awaitable.
    """

    def __init__(
        self,
        tools: Any = (),
        connections: Any = (),
        entries: Any = (),
    ) -> None:
        super().__init__(tools)
        self._connections: list[_Connection] = list(connections)
        # Exact MCP schemas for Toolbox; empty after concatenation with tools
        # that this list did not catalogue.
        self.entries: tuple[CatalogEntry, ...] = tuple(entries)

    @property
    def prompts(self) -> tuple[MCPPrompt, ...]:
        """Prompt definitions advertised by the owned servers."""
        return tuple(
            prompt
            for connection in self._connections
            for prompt in getattr(connection, "prompts", ())
        )

    @property
    def resources(self) -> tuple[MCPResource, ...]:
        """Static resource definitions advertised by the owned servers."""
        return tuple(
            resource
            for connection in self._connections
            for resource in getattr(connection, "resources", ())
        )

    @property
    def resource_templates(self) -> tuple[MCPResourceTemplate, ...]:
        """Resource template definitions advertised by the owned servers."""
        return tuple(
            template
            for connection in self._connections
            for template in getattr(connection, "resource_templates", ())
        )

    def _prompt_connection(self, name: str) -> _Connection:
        if not self._connections:
            raise RuntimeError("MCP server is closed")
        matches = [
            connection
            for connection in self._connections
            if any(prompt.name == name for prompt in getattr(connection, "prompts", ()))
        ]
        if len(matches) > 1:
            raise ValueError(f"Multiple MCP servers advertise prompt {name!r}")
        if matches:
            return matches[0]
        raise ValueError(f"No MCP server advertises prompt {name!r}")

    def _resource_connection(self, uri: str) -> _Connection:
        if not self._connections:
            raise RuntimeError("MCP server is closed")
        exact = [
            connection
            for connection in self._connections
            if any(
                resource.uri == uri for resource in getattr(connection, "resources", ())
            )
        ]
        if len(exact) > 1:
            raise ValueError(f"Multiple MCP servers advertise resource {uri!r}")
        if exact:
            return exact[0]
        matched = [
            connection
            for connection in self._connections
            if any(
                uri_matches_template(template.uri_template, uri)
                for template in getattr(connection, "resource_templates", ())
            )
        ]
        if len(matched) > 1:
            raise ValueError(f"Multiple MCP servers match resource URI {uri!r}")
        if matched:
            return matched[0]
        raise ValueError(f"No MCP server advertises resource {uri!r}")

    @dual
    def get_prompt(
        self,
        name: str,
        arguments: dict[str, Any] | None = None,
    ) -> MCPPromptResult:
        """Fetch and render an MCP prompt by name.

        Prompt argument values are strings. When called inside a running
        event loop this method returns an awaitable running off that loop.
        """
        connection = self._prompt_connection(name)
        return prompt_result_from_mcp(
            _session_call(connection, "get_prompt", name, arguments)
        )

    @dual
    def read_resource(self, uri: str) -> MCPResourceResult:
        """Read an MCP resource by URI.

        Static resource URIs and resource-template URIs both work. When called
        inside a running event loop this method returns an awaitable running
        off that loop.
        """
        connection = self._resource_connection(uri)
        return resource_result_from_mcp(_session_call(connection, "read_resource", uri))

    def recover(self) -> None:
        """Reconnect every closed server owned by this list."""
        for connection in self._connections:
            connection.recover()

    def close(self) -> None:
        """Stop every server owned by this list. Safe to call repeatedly."""
        for connection in self._connections:
            connection.close()
        self._connections.clear()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(self, *exc_info: object) -> None:
        self.close()

    def __add__(self, other: Any) -> MCPTools:
        connections = [*self._connections, *getattr(other, "_connections", ())]
        return MCPTools(list(self) + list(other), dict.fromkeys(connections))

    def __radd__(self, other: Any) -> MCPTools:
        connections = [*getattr(other, "_connections", ()), *self._connections]
        return MCPTools(list(other) + list(self), dict.fromkeys(connections))


def _session_call(
    connection: _Connection,
    method: str,
    *args: Any,
    **kwargs: Any,
) -> Any:
    """Call a client-session coroutine on the connection's loop and wait."""
    session = None if connection.closed else connection.session
    if session is None:
        raise RuntimeError("MCP server is closed")
    return connection.run(getattr(session, method)(*args, **kwargs))


def _stdio_transport(
    command: str,
    *,
    args: Sequence[str],
    env: dict[str, str] | None,
    cwd: str | Path | None,
) -> Callable[[], Any]:
    """Build the stdio transport context-manager factory."""

    @asynccontextmanager
    async def transport():
        from mcp import StdioServerParameters
        from mcp.client.stdio import stdio_client

        server = StdioServerParameters(
            command=command,
            args=list(args),
            env=env,
            cwd=None if cwd is None else str(cwd),
        )
        async with stdio_client(server) as streams:
            yield streams

    return transport


def _list_pages(
    connection: _Connection,
    session: Any,
    deadline: float,
    startup_timeout: float,
    *,
    method: str,
    items: str,
    camel_items: str,
    label: str,
) -> list[Any]:
    """Collect every page of one MCP listing within the shared deadline."""
    from mcp.types import PaginatedRequestParams

    collected: list[Any] = []
    cursor = None
    seen_cursors: set[str] = set()
    while True:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError(f"MCP {label} listing exceeded {startup_timeout}s")
        request = (
            getattr(session, method)()
            if cursor is None
            else getattr(session, method)(params=PaginatedRequestParams(cursor=cursor))
        )
        listed = connection.run(request, timeout=remaining)
        collected.extend(_field(listed, items, camel_items, default=None) or ())
        cursor = _field(listed, "next_cursor", "nextCursor")
        if cursor is None:
            break
        if cursor in seen_cursors:
            raise RuntimeError(
                f"MCP {label} listing repeated pagination cursor {cursor!r}"
            )
        seen_cursors.add(cursor)
    return collected


def _unique_name(base: str, used: set[str], suffix: str) -> str:
    """Return a unique tool name, suffixing on a collision."""
    candidate = base
    if candidate.casefold() in used:
        candidate = f"{base}_{suffix}"
    index = 2
    while candidate.casefold() in used:
        candidate = f"{base}_{suffix}_{index}"
        index += 1
    used.add(candidate.casefold())
    return candidate


def _resource_reader(proxy: _SessionProxy, uri: str) -> Callable[..., Any]:
    async def read(**_kwargs: Any) -> Any:
        return resource_value(resource_result_from_mcp(await proxy.read_resource(uri)))

    return read


def _template_reader(proxy: _SessionProxy, template: str) -> Callable[..., Any]:
    async def read(**kwargs: Any) -> Any:
        uri = expand_uri_template(template, kwargs)
        return resource_value(resource_result_from_mcp(await proxy.read_resource(uri)))

    return read


def _prompt_reader(proxy: _SessionProxy, name: str) -> Callable[..., Any]:
    async def read(**kwargs: Any) -> Any:
        arguments = {
            key: str(value) for key, value in kwargs.items() if value is not None
        }
        result = prompt_result_from_mcp(await proxy.get_prompt(name, arguments or None))
        return prompt_value(result)

    return read


def _mark_primitive(tool: Any, recover: Callable[[], Any] | None) -> None:
    vars(tool.func)["__tool_spec__"] = ToolSpec(family="mcp", read_only=True)
    _mark_sandbox_extras(tool.func, "mcp")
    if recover is not None:
        vars(tool.func)["__durable_recover__"] = recover


def _build_tools(
    transport: Callable[[], Any],
    *,
    label: str,
    startup_timeout: float,
    name_prefix: str,
    result_mode: Literal["text", "structured"],
    retry_timeout: float = DEFAULT_TOOL_RETRY_TIMEOUT,
    failures: _HTTPFailures | None = None,
) -> MCPTools:
    """Connect a transport, list its primitives, and build the owning list."""
    Tool, ClientSession = _load()

    deadline = time.monotonic() + startup_timeout
    connection = _Connection(transport, ClientSession, label, startup_timeout, failures)
    try:
        session = connection.session
        if session is None:
            raise RuntimeError("MCP server failed to initialize")
        advertised_tools = _list_pages(
            connection,
            session,
            deadline,
            startup_timeout,
            method="list_tools",
            items="tools",
            camel_items="tools",
            label="tool",
        )
        capabilities = getattr(session, "server_capabilities", None)
        supports_prompts = getattr(capabilities, "prompts", None) is not None
        supports_resources = getattr(capabilities, "resources", None) is not None
        raw_prompts = (
            _list_pages(
                connection,
                session,
                deadline,
                startup_timeout,
                method="list_prompts",
                items="prompts",
                camel_items="prompts",
                label="prompt",
            )
            if supports_prompts
            else []
        )
        raw_resources = (
            _list_pages(
                connection,
                session,
                deadline,
                startup_timeout,
                method="list_resources",
                items="resources",
                camel_items="resources",
                label="resource",
            )
            if supports_resources
            else []
        )
        raw_templates = (
            _list_pages(
                connection,
                session,
                deadline,
                startup_timeout,
                method="list_resource_templates",
                items="resource_templates",
                camel_items="resourceTemplates",
                label="resource template",
            )
            if supports_resources
            else []
        )
        connection.prompts = tuple(prompt_from_mcp(item) for item in raw_prompts)
        connection.resources = tuple(resource_from_mcp(item) for item in raw_resources)
        connection.resource_templates = tuple(
            resource_template_from_mcp(item) for item in raw_templates
        )

        proxy = _SessionProxy(connection)
        recover = getattr(connection, "recover", None)
        entries: list[CatalogEntry] = []
        used_names: set[str] = set()
        for advertised in advertised_tools:
            tool = Tool.from_mcp_tool(
                proxy, _dspy_compatible(advertised), result_mode=result_mode
            )
            signature, renames = _mcp_signature(
                advertised, tool.args or {}, tool.arg_types or {}
            )
            func = tool.func
            if _read_only(advertised):
                func = _retrying(func, timeout=retry_timeout)
            tool = _as_sync_capable(tool, signature, func=func, renames=renames)

            vars(tool.func)["__tool_spec__"] = ToolSpec(
                family="mcp", read_only=_read_only(advertised)
            )
            _mark_sandbox_extras(tool.func, "mcp")
            if recover is not None:
                vars(tool.func)["__durable_recover__"] = recover
            if name_prefix:
                tool.name = f"{name_prefix}{tool.name}"
            used_names.add(cast(str, tool.name).casefold())
            schema = getattr(advertised, "input_schema", None) or getattr(
                advertised, "inputSchema", None
            )
            entries.append(
                CatalogEntry(
                    name=cast(str, tool.name),
                    description=getattr(advertised, "description", None) or "",
                    schema=schema if isinstance(schema, dict) else {},
                    tool=tool,
                )
            )

        for resource in connection.resources:
            tool_name = _unique_name(
                f"{name_prefix}{resource.name}", used_names, "resource"
            )
            description = (
                resource.description or f"Read the MCP resource {resource.uri}."
            )
            tool = _schema_tool(
                Tool,
                name=tool_name,
                description=description,
                schema=_EMPTY_SCHEMA,
                func=_retrying(
                    _resource_reader(proxy, resource.uri), timeout=retry_timeout
                ),
            )
            _mark_primitive(tool, recover)
            entries.append(
                CatalogEntry(
                    name=tool_name,
                    description=description,
                    schema=_EMPTY_SCHEMA,
                    tool=tool,
                )
            )

        for template in connection.resource_templates:
            tool_name = _unique_name(
                f"{name_prefix}{template.name}", used_names, "resource"
            )
            description = (
                template.description
                or f"Read the MCP resource at {template.uri_template}."
            )
            schema = template_schema(template.uri_template)
            tool = _schema_tool(
                Tool,
                name=tool_name,
                description=description,
                schema=schema,
                func=_retrying(
                    _template_reader(proxy, template.uri_template),
                    timeout=retry_timeout,
                ),
            )
            _mark_primitive(tool, recover)
            entries.append(
                CatalogEntry(
                    name=tool_name,
                    description=description,
                    schema=schema,
                    tool=tool,
                )
            )

        for prompt in connection.prompts:
            tool_name = _unique_name(
                f"{name_prefix}{prompt.name}", used_names, "prompt"
            )
            description = prompt.description or f"Render the MCP prompt {prompt.name}."
            schema = prompt_schema(prompt)
            tool = _schema_tool(
                Tool,
                name=tool_name,
                description=description,
                schema=schema,
                func=_retrying(
                    _prompt_reader(proxy, prompt.name), timeout=retry_timeout
                ),
            )
            _mark_primitive(tool, recover)
            entries.append(
                CatalogEntry(
                    name=tool_name,
                    description=description,
                    schema=schema,
                    tool=tool,
                )
            )

        tools = [entry.tool for entry in entries]
    except BaseException:
        connection.close()
        raise

    _CONNECTIONS.add(connection)
    return MCPTools(tools, [connection], entries)


async def _resolve_auth(
    auth: Any, server_url: str
) -> tuple[Any, Callable[[], Awaitable[None]] | None]:
    """Return the httpx2 auth handler for ``auth`` and its async closer."""
    if isinstance(auth, MCPOAuth):
        return await auth._provider(server_url)
    return auth, None


def _http_transport(
    url: str,
    *,
    headers: dict[str, str] | None,
    timeout: float,
    sse_read_timeout: float,
    auth: Any,
    http_client_factory: Any,
    terminate_on_close: bool,
    failures: _HTTPFailures | None = None,
) -> Callable[[], Any]:
    """Build the Streamable HTTP transport context-manager factory."""

    @asynccontextmanager
    async def transport():
        module = importlib.import_module("mcp.client.streamable_http")
        streamable = getattr(module, "streamable_http_client", None)
        factory = getattr(module, "create_mcp_http_client", None)
        if streamable is None or factory is None:
            raise ImportError(
                "The installed MCP SDK does not provide a Streamable HTTP "
                "client; dspy-agent-tools requires mcp>=2"
            )

        handler, close_auth = await _resolve_auth(auth, url)
        try:
            if http_client_factory is not None:
                client = http_client_factory()
            else:
                import httpx2

                client = factory(
                    headers=headers,
                    timeout=httpx2.Timeout(timeout, read=sse_read_timeout),
                    auth=handler,
                )
            if failures is not None:
                _watch_http_failures(client, failures)

            async with (
                client,
                streamable(
                    url, http_client=client, terminate_on_close=terminate_on_close
                ) as streams,
            ):
                yield streams
        finally:
            if close_auth is not None:
                await close_auth()

    return transport


def _sse_transport(
    url: str,
    *,
    headers: dict[str, str] | None,
    timeout: float,
    sse_read_timeout: float,
    auth: Any,
    httpx_client_factory: Any,
) -> Callable[[], Any]:
    """Build the legacy HTTP+SSE transport context-manager factory."""

    @asynccontextmanager
    async def transport():
        from mcp.client.sse import sse_client

        handler, close_auth = await _resolve_auth(auth, url)
        try:
            options = _accepted_kwargs(
                sse_client,
                url=url,
                headers=headers,
                timeout=timeout,
                sse_read_timeout=sse_read_timeout,
                auth=handler,
            )
            if httpx_client_factory is not None:
                options["httpx_client_factory"] = _zero_arg_factory(
                    httpx_client_factory
                )

            async with sse_client(**options) as streams:
                yield streams
        finally:
            if close_auth is not None:
                await close_auth()

    return transport


def _transport_kind(transport: str, *, command: str | None, url: str | None) -> str:
    """Validate the request and resolve ``"auto"`` to a concrete transport."""
    if transport == "auto":
        if command is not None and url is not None:
            raise ValueError("Pass either command=... or url=..., not both")
        if command is not None:
            return "stdio"
        if url is not None:
            return "http"
        raise ValueError("MCP() requires command=... or url=...")

    if transport not in ("stdio", "http", "sse"):
        raise ValueError(
            f"Unknown transport {transport!r}: expected 'auto', 'stdio', "
            "'http', 'sse', or a transport factory"
        )
    if transport == "stdio":
        if url is not None:
            raise ValueError("transport='stdio' does not accept url=...")
        if command is None:
            raise ValueError("transport='stdio' requires command=...")
    elif command is not None:
        raise ValueError(f"transport={transport!r} does not accept command=...")
    elif url is None:
        raise ValueError(f"transport={transport!r} requires url=...")
    return transport


def MCP(
    *,
    command: str | None = None,
    args: Sequence[str] = (),
    env: dict[str, str] | None = None,
    cwd: str | Path | None = None,
    url: str | None = None,
    transport: str | Callable[[], Any] = "auto",
    headers: dict[str, str] | None = None,
    timeout: float | None = None,
    sse_read_timeout: float = 300.0,
    auth: Any = None,
    http_client_factory: Any = None,
    terminate_on_close: bool = True,
    startup_timeout: float = DEFAULT_STARTUP_TIMEOUT,
    name_prefix: str = "",
    result_mode: Literal["text", "structured"] = "text",
    retry_timeout: float = DEFAULT_TOOL_RETRY_TIMEOUT,
) -> MCPTools:
    """Connect to an MCP server and return its primitives as DSPy tools.

    One entry point for every transport. With the default ``transport="auto"``
    the transport is inferred from the arguments:

    - ``command=...`` starts a local stdio server process; ``args``, ``env``,
      and ``cwd`` configure it.
    - ``url=...`` connects to a remote server over Streamable HTTP (the MCP
      default).

    Pass ``transport="sse"`` with ``url=...`` for the legacy HTTP+SSE
    transport, or pass a zero-argument callable returning an async context
    manager that yields a ``(read, write)`` pair to use any custom transport.
    The explicit string forms are ``"stdio"``, ``"http"``, and ``"sse"``.

    The server starts immediately and stays alive on a background thread while
    the returned tools or list are referenced. Every advertised tool is
    converted with ``dspy.Tool.from_mcp_tool``, so the result can go straight
    into ``dspy.ReAct``, ``dspy.RLM``, or any other DSPy module. MCP tools are
    asynchronous under the hood; the returned tools enable DSPy's
    async-to-sync conversion for their sync path, so both
    ``agent(question=...)`` and ``await agent.acall(question=...)`` work
    without extra configuration.

    When the server advertises resources, resource templates, or prompts, each
    becomes a read-only ``dspy.Tool`` as well: static resources read their URI,
    templates expand their variables into the URI, and prompts render their
    messages. Their metadata and raw fetch methods stay on the returned
    :class:`MCPTools` list as ``prompts``, ``resources``, ``resource_templates``,
    ``get_prompt()``, and ``read_resource()``.

    Every advertised primitive becomes its own ``dspy.Tool``. For progressive
    discovery, wrap the result in ``Toolbox``::

        catalog = Toolbox(MCP(url="https://example.com/mcp"), mode="search")

    Args:
        command: Executable to launch for a stdio server (e.g. ``"npx"``).
        args: Arguments passed to the stdio server command.
        env: Environment for the stdio server; ``None`` inherits the current
            environment.
        cwd: Working directory for the stdio server.
        url: Remote MCP endpoint, e.g. ``"https://example.com/mcp"``.
        transport: ``"auto"`` (default), ``"stdio"``, ``"http"``, ``"sse"``, or
            a custom async transport factory.
        headers: Extra HTTP headers, e.g. an ``Authorization`` bearer token.
        timeout: HTTP timeout in seconds; defaults to 30 for Streamable HTTP
            and 5 for legacy SSE.
        sse_read_timeout: How long to wait for the server stream, in seconds.
        auth: ``"oauth"`` for the built-in interactive OAuth 2.1 flow (browser
            login with loopback redirect and persisted tokens), an
            :class:`MCPOAuth` configuration, or an optional ``httpx``/
            ``httpx2`` auth handler (for example an MCP OAuth client provider).
            Cannot be combined with ``http_client_factory`` when using OAuth.
        http_client_factory: Optional zero-argument callable returning an async
            HTTP client. It is created and closed on the connection's event
            loop, so it is safe for clients with loop affinity. For Streamable
            HTTP, supplying it makes ``headers``, ``timeout``, and ``auth``
            ignored; for legacy SSE it is passed to the SDK as its
            ``httpx_client_factory`` alongside those options.
        terminate_on_close: Ask the server to terminate the HTTP session on
            close.
        startup_timeout: Seconds to wait for initialization and all tool,
            prompt, and resource listing pages.
        name_prefix: Prepended to every tool name, including generated
            resource and prompt tools, useful when combining servers that
            expose identically named tools.
        result_mode: ``"text"`` (default) flattens MCP text content to a
            string/list; ``"structured"`` returns ``structuredContent`` when
            the server provides it.
        retry_timeout: Seconds to replay a tool annotated ``readOnlyHint``,
            resource read, or prompt fetch while it answers with an error
            payload (``{"error": ...}`` or ``{"ok": false}``), the usual way a
            server reports that startup work such as an index reconcile is
            still running. The last payload is returned unchanged once the
            budget runs out; ``0`` disables the replay. Tools without the
            annotation are never replayed.

    Returns:
        An :class:`MCPTools` list of ``dspy.Tool`` owning the live session,
        with ``prompts``, ``resources``, ``resource_templates``,
        ``get_prompt()``, and ``read_resource()`` for direct access. The server
        stops automatically when the tools (or the list) are no longer
        referenced, and at interpreter exit; call ``close()`` only to stop it
        earlier.

    Example:
        >>> import dspy
        >>> from dspy_agent_tools import MCP, bash_exec
        >>> files = MCP(
        ...     command="npx",
        ...     args=["-y", "@modelcontextprotocol/server-filesystem", "/tmp"],
        ... )
        >>> hosted = MCP(url="https://example.com/mcp")
        >>> oauth = MCP(
        ...     url="https://eapi.sweet.security/mcp",
        ...     auth="oauth",
        ...     startup_timeout=300,
        ... )
        >>> legacy = MCP(url="https://example.com/sse", transport="sse")
        >>> agent = dspy.ReAct(
        ...     "question -> answer",
        ...     tools=files + [bash_exec],
        ... )
        >>> result = agent(question="List the files in /tmp")
    """
    if isinstance(auth, str):
        if auth != "oauth":
            raise ValueError(
                f"Unknown auth {auth!r}: pass 'oauth', MCPOAuth(...), or an "
                "httpx auth handler"
            )
        auth = MCPOAuth()
    factory: Callable[[], Any]
    failures = _HTTPFailures()
    if callable(transport):
        if command is not None or url is not None:
            raise ValueError("Pass either a transport factory or command/url, not both")
        factory = transport
        label = getattr(transport, "__name__", "custom transport")
    else:
        kind = _transport_kind(transport, command=command, url=url)
        if (
            isinstance(auth, MCPOAuth)
            and http_client_factory is not None
            and kind in ("http", "sse")
        ):
            raise ValueError(
                "auth='oauth' cannot be combined with http_client_factory=...: "
                "the factory replaces the HTTP client that carries the auth handler"
            )
        if kind == "stdio":
            factory = _stdio_transport(cast(str, command), args=args, env=env, cwd=cwd)
            label = cast(str, command)
        elif kind == "http":
            factory = _http_transport(
                cast(str, url),
                headers=headers,
                timeout=30.0 if timeout is None else timeout,
                sse_read_timeout=sse_read_timeout,
                auth=auth,
                http_client_factory=http_client_factory,
                terminate_on_close=terminate_on_close,
                failures=failures,
            )
            label = cast(str, url)
        else:
            factory = _sse_transport(
                cast(str, url),
                headers=headers,
                timeout=5.0 if timeout is None else timeout,
                sse_read_timeout=sse_read_timeout,
                auth=auth,
                httpx_client_factory=http_client_factory,
            )
            label = cast(str, url)

    return _build_tools(
        factory,
        label=label,
        startup_timeout=startup_timeout,
        name_prefix=name_prefix,
        result_mode=result_mode,
        retry_timeout=retry_timeout,
        failures=failures,
    )
