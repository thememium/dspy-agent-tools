"""Interactive OAuth 2.1 authorization for remote MCP servers.

The MCP SDK's ``OAuthClientProvider`` handles protected-resource discovery,
authorization-server metadata, dynamic client registration, PKCE, token
exchange, and refresh.  What it leaves to the application is what this module
supplies:

- a loopback HTTP listener that receives the authorization redirect, and
- a JSON token store so a one-time browser login is reused by later runs.

Pass ``auth="oauth"`` to :func:`dspy_agent_tools.MCP` for the defaults, or
``auth=MCPOAuth(...)`` to configure the client name, scopes, redirect address,
or token storage.
"""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import json
import os
import socket
import sys
import threading
import webbrowser
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal
from urllib.parse import parse_qs, urlparse

if TYPE_CHECKING:
    from mcp.client.auth import OAuthClientProvider
    from mcp.shared.auth import AuthorizationCodeResult

DEFAULT_CLIENT_NAME = "dspy-agent-tools"
DEFAULT_REDIRECT_HOST = "127.0.0.1"
DEFAULT_REDIRECT_PATH = "/callback"

# RFC 7591 section 2 auth method for a public client (no client secret).  The
# SDK leaves this None and strips it from registration, which would fall back to
# the RFC default ``client_secret_basic``, so a public client must send it.
_PUBLIC_CLIENT_AUTH_METHOD: Literal["none"] = "none"


def _default_token_path(server_url: str) -> Path:
    """Return the default token-store path for ``server_url``."""
    config = os.environ.get("XDG_CONFIG_HOME")
    root = Path(config) if config else Path.home() / ".config"
    host = urlparse(server_url).hostname or "mcp"
    safe_host = "".join(c if c.isalnum() or c in ".-" else "_" for c in host)
    digest = hashlib.sha256(server_url.encode("utf-8")).hexdigest()[:16]
    return root / "dspy-agent-tools" / "oauth" / f"{safe_host}-{digest}.json"


class _FileTokenStorage:
    """Persist OAuth client registration and tokens in one JSON file."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self._lock = threading.Lock()

    def _read(self) -> dict[str, Any]:
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}
        return raw if isinstance(raw, dict) else {}

    def _write(self, data: dict[str, Any]) -> None:
        directory = self.path.parent
        created = not directory.exists()
        directory.mkdir(parents=True, exist_ok=True, mode=0o700)
        if created:
            with contextlib.suppress(OSError):
                directory.chmod(0o700)
        tmp = self.path.with_name(
            f".{self.path.name}.{os.getpid()}.{threading.get_ident()}.tmp"
        )
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as stream:
                json.dump(data, stream)
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise
        os.replace(tmp, self.path)

    async def get_tokens(self) -> Any:
        from mcp.shared.auth import OAuthToken

        with self._lock:
            raw = self._read().get("tokens")
        if not isinstance(raw, dict):
            return None
        try:
            return OAuthToken.model_validate(raw)
        except ValueError:
            return None

    async def set_tokens(self, tokens: Any) -> None:
        with self._lock:
            data = self._read()
            data["tokens"] = tokens.model_dump(mode="json")
            self._write(data)

    async def get_client_info(self) -> Any:
        from mcp.shared.auth import OAuthClientInformationFull

        with self._lock:
            raw = self._read().get("client_info")
        if not isinstance(raw, dict):
            return None
        try:
            return OAuthClientInformationFull.model_validate(raw)
        except ValueError:
            return None

    async def set_client_info(self, client_info: Any) -> None:
        with self._lock:
            data = self._read()
            data["client_info"] = client_info.model_dump(mode="json")
            self._write(data)


def _bind_loopback(host: str, port: int) -> tuple[socket.socket, int]:
    """Bind a TCP socket on ``host`` and return it with the chosen port."""
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    try:
        sock.bind((host, port))
    except OSError:
        sock.close()
        raise
    return sock, int(sock.getsockname()[1])


class _RedirectStorage:
    """Expose a stored registration only if it matches the active client config.

    Dynamic client registration binds a client ID to its redirect URIs and
    display name. A stored registration is reused only when both still match
    the requested configuration; otherwise the next authorization registers a
    fresh client instead of showing stale metadata on the consent page.
    """

    def __init__(self, inner: Any, redirect_uri: str, client_name: str) -> None:
        self._inner = inner
        self._redirect_uri = redirect_uri
        self._client_name = client_name

    async def get_tokens(self) -> Any:
        return await self._inner.get_tokens()

    async def set_tokens(self, tokens: Any) -> None:
        await self._inner.set_tokens(tokens)

    async def get_client_info(self) -> Any:
        info = await self._inner.get_client_info()
        if info is None:
            return None
        registered = {str(uri) for uri in (info.redirect_uris or [])}
        if self._redirect_uri not in registered:
            return None
        if info.client_name is not None and info.client_name != self._client_name:
            return None
        return info

    async def set_client_info(self, client_info: Any) -> None:
        await self._inner.set_client_info(client_info)


class _LoopbackCallback:
    """Loopback redirect listener for the OAuth authorization code."""

    def __init__(
        self,
        sock: socket.socket,
        redirect_uri: str,
        *,
        open_browser: bool,
    ) -> None:
        self._path = urlparse(redirect_uri).path
        self._open_browser = open_browser
        self._server: asyncio.AbstractServer | None = None
        self._future: asyncio.Future[AuthorizationCodeResult] | None = None
        self._sock = sock
        self.redirect_uri = redirect_uri

    async def _ensure_server(self) -> None:
        if self._server is not None:
            return
        self._future = asyncio.get_running_loop().create_future()
        self._sock.setblocking(False)
        self._sock.listen(5)
        self._server = await asyncio.start_server(self._handle, sock=self._sock)

    async def redirect(self, url: str) -> None:
        """Listen for the redirect and open the authorization page."""
        await self._ensure_server()
        print(
            f"Authorize MCP access by opening this URL:\n{url}",
            file=sys.stderr,
            flush=True,
        )
        if not self._open_browser:
            return
        try:
            await asyncio.to_thread(webbrowser.open, url)
        except (OSError, webbrowser.Error):
            print(
                "Could not open a browser; open the URL above manually.",
                file=sys.stderr,
                flush=True,
            )

    async def callback(self) -> AuthorizationCodeResult:
        """Wait for the browser to hit the loopback redirect URI."""
        if self._future is None:
            await self._ensure_server()
        assert self._future is not None
        return await self._future

    async def _handle(
        self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter
    ) -> None:
        try:
            request_line = await reader.readline()
            while True:
                line = await reader.readline()
                if line in (b"", b"\r\n", b"\n"):
                    break
            try:
                method, target, _ = request_line.decode("latin-1").split(" ", 2)
            except ValueError:
                await self._respond(writer, 400, "Bad request.")
                return
            parsed = urlparse(target)
            if method != "GET" or parsed.path != self._path:
                await self._respond(writer, 404, "Not found.")
                return
            params = parse_qs(parsed.query, keep_blank_values=True)

            def first(name: str) -> str | None:
                values = params.get(name)
                return values[0] if values else None

            error = first("error")
            if error:
                await self._respond(writer, 200, "Authorization failed.")
                if self._future is not None and not self._future.done():
                    from mcp.client.auth.exceptions import OAuthFlowError

                    description = first("error_description")
                    detail = f" ({description})" if description else ""
                    self._future.set_exception(
                        OAuthFlowError(f"OAuth authorization failed: {error}{detail}")
                    )
                return

            from mcp.shared.auth import AuthorizationCodeResult

            result = AuthorizationCodeResult(
                code=first("code") or "",
                state=first("state"),
                iss=first("iss"),
            )
            await self._respond(
                writer, 200, "Authorization complete. You can close this window."
            )
            if self._future is not None and not self._future.done():
                self._future.set_result(result)
        except (ConnectionError, asyncio.IncompleteReadError):
            pass
        finally:
            writer.close()
            with contextlib.suppress(Exception):
                await writer.wait_closed()

    async def _respond(
        self, writer: asyncio.StreamWriter, status: int, message: str
    ) -> None:
        reasons = {200: "OK", 400: "Bad Request", 404: "Not Found"}
        body = (f"<!doctype html><html><body><p>{message}</p></body></html>").encode()
        headers = (
            f"HTTP/1.1 {status} {reasons[status]}\r\n"
            "Content-Type: text/html; charset=utf-8\r\n"
            f"Content-Length: {len(body)}\r\n"
            "Connection: close\r\n\r\n"
        ).encode("ascii")
        writer.write(headers + body)
        await writer.drain()

    def _close_socket(self) -> None:
        with contextlib.suppress(OSError):
            self._sock.close()

    async def aclose(self) -> None:
        """Stop listening and unblock a pending callback."""
        if self._server is not None:
            self._server.close()
            with contextlib.suppress(Exception):
                await self._server.wait_closed()
            self._server = None
        self._close_socket()
        if self._future is not None and not self._future.done():
            self._future.cancel()


class MCPOAuth:
    """Configuration for the interactive OAuth flow of a remote MCP server.

    Use the MCP SDK's OAuth client with a loopback redirect and persisted
    tokens::

        from dspy_agent_tools import MCP, MCPOAuth

        tools = MCP(
            url="https://eapi.sweet.security/mcp",
            auth=MCPOAuth(),  # or simply auth="oauth"
        )

    The first connection that needs a token registers a client with the
    server's authorization server, opens the authorization page in the default
    browser, and catches the redirect on ``http://127.0.0.1:<port>/callback``.
    Tokens and client registration are stored with mode 0600 under
    ``$XDG_CONFIG_HOME/dspy-agent-tools/oauth/`` (default
    ``~/.config/dspy-agent-tools/oauth/``) and reused, refreshed automatically
    until the server revokes them.

    Interactive login happens during ``MCP()`` startup, so raise
    ``startup_timeout`` if a person needs more than the default 60 seconds to
    finish the browser flow.
    """

    def __init__(
        self,
        *,
        token_path: str | Path | None = None,
        storage: Any = None,
        client_name: str = DEFAULT_CLIENT_NAME,
        scope: str | None = None,
        open_browser: bool = True,
        redirect_host: str = DEFAULT_REDIRECT_HOST,
        redirect_port: int = 0,
        redirect_path: str = DEFAULT_REDIRECT_PATH,
        client_metadata_url: str | None = None,
    ) -> None:
        """Configure the OAuth client.

        Args:
            token_path: File used to persist tokens and client registration.
                Defaults to a per-server file under the user config directory.
            storage: Custom ``TokenStorage`` implementation (async
                ``get_tokens``/``set_tokens``/``get_client_info``/
                ``set_client_info``). Cannot be combined with ``token_path``.
            client_name: Display name sent during dynamic client registration
                and shown on the authorization page. Changing it discards a
                stored registration on the next authorization so the new name
                is registered.
            scope: Space-separated scopes to request. Defaults to the scopes
                advertised by the server's metadata.
            open_browser: Open the authorization URL with ``webbrowser``.
                When false, the URL is only printed to stderr.
            redirect_host: Loopback host for the redirect listener.
            redirect_port: Fixed redirect port; 0 picks a free port.
            redirect_path: Path of the redirect URI; must start with ``/``.
            client_metadata_url: Optional URL-based client ID (CIMD); when
                the server advertises support, it is used instead of dynamic
                client registration.
        """
        if token_path is not None and storage is not None:
            raise ValueError("Pass either token_path=... or storage=..., not both")
        if not redirect_path.startswith("/"):
            raise ValueError("redirect_path must start with '/'")
        if redirect_port < 0 or redirect_port > 65535:
            raise ValueError("redirect_port must be between 0 and 65535")
        self._token_path = None if token_path is None else Path(token_path).expanduser()
        self._storage = storage
        self._client_name = client_name
        self._scope = scope
        self._open_browser = open_browser
        self._redirect_host = redirect_host
        self._redirect_port = redirect_port
        self._redirect_path = redirect_path
        self._client_metadata_url = client_metadata_url

    def _callback(self, stored_redirect_uris: list[str]) -> _LoopbackCallback:
        """Bind a loopback listener, reusing a stored redirect URI when possible.

        Dynamic client registration binds a client ID to its redirect URIs, so
        reusing the port from the stored registration keeps refresh and
        re-authorization working without registering a new client. If that
        port is taken (or the user chose a different host/path), a fresh
        ephemeral port is used and the stale registration is discarded.
        """
        if self._redirect_port:
            try:
                sock, port = _bind_loopback(self._redirect_host, self._redirect_port)
            except OSError as exc:
                raise OSError(
                    f"Cannot listen on {self._redirect_host}:{self._redirect_port} "
                    f"for the OAuth redirect: {exc}"
                ) from exc
            uri = f"http://{self._redirect_host}:{port}{self._redirect_path}"
            return _LoopbackCallback(sock, uri, open_browser=self._open_browser)

        for uri in stored_redirect_uris:
            parsed = urlparse(uri)
            if (
                parsed.scheme != "http"
                or parsed.hostname != self._redirect_host
                or parsed.path != self._redirect_path
                or parsed.port in (None, 0)
            ):
                continue
            try:
                sock, _ = _bind_loopback(parsed.hostname, parsed.port)
            except OSError:
                continue
            return _LoopbackCallback(sock, uri, open_browser=self._open_browser)

        sock, port = _bind_loopback(self._redirect_host, 0)
        uri = f"http://{self._redirect_host}:{port}{self._redirect_path}"
        return _LoopbackCallback(sock, uri, open_browser=self._open_browser)

    async def _provider(
        self, server_url: str
    ) -> tuple[OAuthClientProvider, Callable[[], Awaitable[None]]]:
        """Build the MCP SDK auth handler for ``server_url``.

        Returns the handler and an async closer for the loopback listener.
        """
        from mcp.client.auth import OAuthClientProvider
        from mcp.shared.auth import OAuthClientMetadata

        storage = self._storage
        if storage is None:
            path = self._token_path or _default_token_path(server_url)
            storage = _FileTokenStorage(path)
        stored = await storage.get_client_info()
        stored_uris = (
            [str(uri) for uri in (stored.redirect_uris or [])] if stored else []
        )
        callback = self._callback(stored_uris)
        try:
            metadata = OAuthClientMetadata(
                client_name=self._client_name,
                redirect_uris=[callback.redirect_uri],
                token_endpoint_auth_method=_PUBLIC_CLIENT_AUTH_METHOD,
                grant_types=["authorization_code", "refresh_token"],
                scope=self._scope,
            )
            provider = OAuthClientProvider(
                server_url=server_url,
                client_metadata=metadata,
                storage=_RedirectStorage(
                    storage, callback.redirect_uri, self._client_name
                ),
                redirect_handler=callback.redirect,
                callback_handler=callback.callback,
                client_metadata_url=self._client_metadata_url,
            )
        except BaseException:
            callback._close_socket()
            raise
        return provider, callback.aclose
