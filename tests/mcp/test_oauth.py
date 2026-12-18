"""Tests for interactive OAuth on remote MCP servers."""

import asyncio
import io
import json
import socket
import stat
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path

import pytest

import dspy_agent_tools.mcp.oauth as oauth_module
from dspy_agent_tools import MCP, MCPOAuth

SERVER = Path(__file__).parents[1] / "fixtures" / "oauth_server.py"


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def _wait_until_ready(port: int, proc: subprocess.Popen, timeout: float = 20.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            stderr = proc.stderr.read().decode(errors="replace") if proc.stderr else ""
            raise RuntimeError(f"OAuth MCP test server exited early:\n{stderr}")
        try:
            with socket.create_connection(("127.0.0.1", port), timeout=0.25):
                return
        except OSError:
            time.sleep(0.05)
    raise TimeoutError(f"OAuth MCP test server did not start on port {port}")


@pytest.fixture(scope="module")
def oauth_url():
    port = _free_port()
    proc = subprocess.Popen(
        [sys.executable, str(SERVER), str(port)],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
    )
    try:
        _wait_until_ready(port, proc)
        yield f"http://127.0.0.1:{port}/mcp"
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()


class _Browser:
    """Stand-in for webbrowser.open that follows the authorization redirect."""

    def __init__(self) -> None:
        self.urls: list[str] = []
        self.errors: list[BaseException] = []

    def open(self, url: str) -> bool:
        self.urls.append(url)
        thread = threading.Thread(target=self._visit, args=(url,), daemon=True)
        thread.start()
        return True

    def _visit(self, url: str) -> None:
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        try:
            with opener.open(url, timeout=10) as response:
                response.read()
        except BaseException as exc:  # noqa: BLE001 - surfaced by the test
            self.errors.append(exc)


async def _call_add(tools) -> str:
    by_name = {tool.name: tool for tool in tools}
    return await by_name["add"].acall(a=2, b=3)


def _make_callback(*, open_browser: bool = False):
    sock, port = oauth_module._bind_loopback("127.0.0.1", 0)
    uri = f"http://127.0.0.1:{port}{oauth_module.DEFAULT_REDIRECT_PATH}"
    return oauth_module._LoopbackCallback(sock, uri, open_browser=open_browser), port


class TestOAuthFlow:
    async def test_authorizes_lists_calls_and_persists_tokens(
        self, oauth_url, tmp_path, monkeypatch
    ):
        browser = _Browser()
        monkeypatch.setattr(oauth_module.webbrowser, "open", browser.open)
        monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))
        start = time.monotonic()

        async with MCP(url=oauth_url, auth="oauth", startup_timeout=15) as tools:
            assert {tool.name for tool in tools} == {"add", "echo"}
            assert await _call_add(tools) == "5"
            assert time.monotonic() - start < 10

        assert browser.errors == []
        assert len(browser.urls) == 1
        authorize = browser.urls[0]
        assert authorize.startswith(oauth_url.removesuffix("/mcp") + "/authorize?")
        assert "code_challenge_method=S256" in authorize
        assert "redirect_uri=http%3A%2F%2F127.0.0.1%3A" in authorize

        token_files = list((tmp_path / "dspy-agent-tools" / "oauth").glob("*.json"))
        assert len(token_files) == 1
        assert stat.S_IMODE(token_files[0].stat().st_mode) == 0o600

        # The stored token is reused: a second connection skips the browser.
        async with MCP(url=oauth_url, auth="oauth", startup_timeout=15) as reused:
            assert await _call_add(reused) == "5"
        assert len(browser.urls) == 1

    async def test_corrupt_token_file_is_ignored_and_replaced(
        self, oauth_url, tmp_path, monkeypatch
    ):
        browser = _Browser()
        monkeypatch.setattr(oauth_module.webbrowser, "open", browser.open)
        token_path = tmp_path / "tokens.json"
        token_path.write_text("{not json")

        async with MCP(
            url=oauth_url,
            auth=MCPOAuth(token_path=token_path),
            startup_timeout=15,
        ) as tools:
            assert await _call_add(tools) == "5"

        assert browser.errors == []
        assert len(browser.urls) == 1
        assert '"access_token"' in token_path.read_text()

    async def test_authorization_denied_raises_flow_error(
        self, oauth_url, tmp_path, monkeypatch
    ):
        monkeypatch.setattr(
            oauth_module.webbrowser,
            "open",
            lambda url: _visit_denied(url),
        )
        token_path = tmp_path / "tokens.json"

        with pytest.raises(BaseException) as excinfo:
            MCP(
                url=oauth_url,
                auth=MCPOAuth(token_path=token_path),
                startup_timeout=15,
            )

        assert any("access_denied" in repr(exc) for exc in _flatten(excinfo.value))

    async def test_client_name_is_registered_and_change_re_registers(
        self, oauth_url, tmp_path, monkeypatch
    ):
        browser = _Browser()
        monkeypatch.setattr(oauth_module.webbrowser, "open", browser.open)
        token_path = tmp_path / "tokens.json"

        async with MCP(
            url=oauth_url,
            auth=MCPOAuth(token_path=token_path, client_name="First App"),
            startup_timeout=15,
        ) as tools:
            assert await _call_add(tools) == "5"

        document = json.loads(token_path.read_text())
        assert document["client_info"]["client_name"] == "First App"
        first_client = document["client_info"]["client_id"]

        # Simulate a lost token while keeping the stored registration.
        document.pop("tokens")
        token_path.write_text(json.dumps(document))

        async with MCP(
            url=oauth_url,
            auth=MCPOAuth(token_path=token_path, client_name="Second App"),
            startup_timeout=15,
        ) as tools:
            assert await _call_add(tools) == "5"

        document = json.loads(token_path.read_text())
        assert document["client_info"]["client_name"] == "Second App"
        assert document["client_info"]["client_id"] != first_client
        assert len(browser.urls) == 2

    async def test_reauthorizes_when_stored_registration_redirect_changes(
        self, oauth_url, tmp_path, monkeypatch
    ):
        browser = _Browser()
        monkeypatch.setattr(oauth_module.webbrowser, "open", browser.open)
        token_path = tmp_path / "tokens.json"

        async with MCP(
            url=oauth_url,
            auth=MCPOAuth(token_path=token_path),
            startup_timeout=15,
        ) as tools:
            assert await _call_add(tools) == "5"
        assert len(browser.urls) == 1

        # Drop the access token but keep the client registration bound to the
        # first redirect port. A different redirect path forces a fresh
        # registration and authorization instead of reusing the stale client.
        document = token_path.read_text().replace('"tokens"', '"expired_tokens"')
        document = document.replace('"client_info"', '"client_info_saved"')
        document = document.replace('"client_info_saved"', '"client_info"')
        token_path.write_text(document)

        async with MCP(
            url=oauth_url,
            auth=MCPOAuth(token_path=token_path, redirect_path="/other"),
            startup_timeout=15,
        ) as tools:
            assert await _call_add(tools) == "5"

        assert browser.errors == []
        assert len(browser.urls) == 2
        assert "redirect_uri=http%3A%2F%2F127.0.0.1%3A" in browser.urls[1]
        assert "%2Fother" in browser.urls[1]


def _flatten(exc: BaseException) -> list[BaseException]:
    found = [exc]
    for sub in getattr(exc, "exceptions", ()) or ():
        found.extend(_flatten(sub))
    return found


def _visit_denied(url: str) -> bool:
    thread = threading.Thread(target=_deny, args=(url,), daemon=True)
    thread.start()
    return True


def _deny(url: str) -> None:
    separator = "&" if "?" in url else "?"
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open(f"{url}{separator}deny=1", timeout=10) as response:
            response.read()
    except OSError:
        pass


class TestOAuthConfig:
    def test_rejects_unknown_auth_string(self):
        with pytest.raises(ValueError, match="Unknown auth"):
            MCP(url="https://example.com/mcp", auth="bogus")

    def test_rejects_oauth_with_http_client_factory(self):
        with pytest.raises(ValueError, match="http_client_factory"):
            MCP(
                url="https://example.com/mcp",
                auth="oauth",
                http_client_factory=lambda: None,
            )

    def test_rejects_token_path_and_storage_together(self):
        with pytest.raises(ValueError, match="not both"):
            MCPOAuth(token_path="tokens.json", storage=object())

    def test_rejects_bad_redirect_path(self):
        with pytest.raises(ValueError, match="redirect_path"):
            MCPOAuth(redirect_path="callback")

    def test_rejects_bad_redirect_port(self):
        with pytest.raises(ValueError, match="redirect_port"):
            MCPOAuth(redirect_port=70000)

    async def test_open_browser_false_only_prints_url(
        self, oauth_url, tmp_path, monkeypatch
    ):
        def fail(url: str) -> bool:
            raise AssertionError("browser should not open")

        monkeypatch.setattr(oauth_module.webbrowser, "open", fail)
        token_path = tmp_path / "tokens.json"

        class StderrCollector:
            def __init__(self) -> None:
                self.lines: list[str] = []
                self.ready = threading.Event()

            def write(self, text: str) -> int:
                self.lines.append(text)
                if any(
                    line.startswith(("http://", "https://"))
                    for line in "".join(self.lines).splitlines()
                ):
                    self.ready.set()
                return len(text)

            def flush(self) -> None:
                pass

        collector = StderrCollector()
        monkeypatch.setattr(oauth_module.sys, "stderr", collector)

        def visit() -> None:
            if not collector.ready.wait(timeout=10):
                return
            url = next(
                line
                for line in "".join(collector.lines).splitlines()
                if line.startswith(("http://", "https://"))
            )
            opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
            with opener.open(url, timeout=10) as response:
                response.read()

        thread = threading.Thread(target=visit, daemon=True)
        thread.start()
        async with MCP(
            url=oauth_url,
            auth=MCPOAuth(token_path=token_path, open_browser=False),
            startup_timeout=15,
        ) as tools:
            assert await _call_add(tools) == "5"
        thread.join(timeout=10)
        assert not thread.is_alive()

    async def test_pending_callback_is_cancelled_on_close(self, tmp_path):
        token_path = tmp_path / "tokens.json"
        oauth = MCPOAuth(token_path=token_path, open_browser=False)
        provider, close = await oauth._provider("https://example.com/mcp")
        assert provider is not None
        ctx = provider.context
        assert ctx.redirect_handler is not None
        assert ctx.callback_handler is not None

        # Start listening without opening a browser, then close.
        callback_handler = ctx.callback_handler
        assert callback_handler is not None

        async def wait_callback():
            return await callback_handler()

        try:
            await ctx.redirect_handler("https://example.com/authorize")
            pending = asyncio.create_task(wait_callback())
            await asyncio.sleep(0.05)
            await close()
            with pytest.raises(asyncio.CancelledError):
                await pending
        finally:
            await close()


class TestTokenStorage:
    async def test_invalid_stored_tokens_and_client_info_are_ignored(self, tmp_path):
        path = tmp_path / "tokens.json"
        path.write_text(json.dumps({"tokens": {}, "client_info": {}}))
        storage = oauth_module._FileTokenStorage(path)
        assert await storage.get_tokens() is None
        assert await storage.get_client_info() is None

    def test_write_failure_removes_temporary_file(self, tmp_path, monkeypatch):
        path = tmp_path / "tokens.json"
        storage = oauth_module._FileTokenStorage(path)

        def fail(*args, **kwargs):
            raise RuntimeError("disk full")

        monkeypatch.setattr(oauth_module.json, "dump", fail)
        with pytest.raises(RuntimeError, match="disk full"):
            storage._write({"tokens": {}})
        assert list(tmp_path.iterdir()) == []

    def test_loopback_bind_failure_closes_socket(self, monkeypatch):
        class FakeSocket:
            def __init__(self) -> None:
                self.closed = False

            def setsockopt(self, *args) -> None:
                pass

            def bind(self, address) -> None:
                raise OSError("address in use")

            def close(self) -> None:
                self.closed = True

        sock = FakeSocket()
        monkeypatch.setattr(oauth_module.socket, "socket", lambda *args, **kwargs: sock)
        with pytest.raises(OSError, match="address in use"):
            oauth_module._bind_loopback("127.0.0.1", 4321)
        assert sock.closed


class TestLoopbackCallback:
    async def test_ensure_server_starts_only_once(self):
        callback, _ = _make_callback()
        try:
            await callback._ensure_server()
            server = callback._server
            await callback._ensure_server()
            assert server is not None
            assert callback._server is server
        finally:
            await callback.aclose()

    async def test_redirect_prints_fallback_when_browser_open_fails(self, monkeypatch):
        def fail(url: str) -> bool:
            raise oauth_module.webbrowser.Error("no browser")

        monkeypatch.setattr(oauth_module.webbrowser, "open", fail)
        errors = io.StringIO()
        monkeypatch.setattr(oauth_module.sys, "stderr", errors)
        callback, _ = _make_callback(open_browser=True)
        try:
            await callback.redirect("https://example.com/authorize")
            output = errors.getvalue()
            assert "https://example.com/authorize" in output
            assert "Could not open a browser" in output
        finally:
            await callback.aclose()

    async def test_callback_starts_listener_on_demand(self):
        callback, _ = _make_callback()
        task = asyncio.create_task(callback.callback())
        try:
            for _ in range(100):
                if callback._server is not None:
                    break
                await asyncio.sleep(0.01)
            assert callback._server is not None
            assert not task.done()
        finally:
            await callback.aclose()
        with pytest.raises(asyncio.CancelledError):
            await task

    async def _request(self, port: int, raw: bytes) -> bytes:
        reader, writer = await asyncio.open_connection("127.0.0.1", port)
        writer.write(raw)
        await writer.drain()
        response = await reader.read()
        writer.close()
        await writer.wait_closed()
        return response

    async def test_handle_rejects_malformed_request_line(self):
        callback, port = _make_callback()
        try:
            await callback._ensure_server()
            response = await self._request(port, b"garbage\r\n\r\n")
            assert response.startswith(b"HTTP/1.1 400 Bad Request")
        finally:
            await callback.aclose()

    async def test_handle_rejects_unknown_path_or_method(self):
        callback, port = _make_callback()
        try:
            await callback._ensure_server()
            wrong_method = await self._request(
                port, b"POST /callback HTTP/1.1\r\nHost: x\r\n\r\n"
            )
            assert wrong_method.startswith(b"HTTP/1.1 404 Not Found")
            wrong_path = await self._request(
                port, b"GET /wrong HTTP/1.1\r\nHost: x\r\n\r\n"
            )
            assert wrong_path.startswith(b"HTTP/1.1 404 Not Found")
        finally:
            await callback.aclose()

    async def test_handle_ignores_dropped_connection(self):
        callback, _ = _make_callback()

        class DroppingReader:
            async def readline(self):
                raise asyncio.IncompleteReadError(b"", 1)

        class RecordingWriter:
            def __init__(self) -> None:
                self.closed = False

            def close(self) -> None:
                self.closed = True

            async def wait_closed(self) -> None:
                pass

        writer = RecordingWriter()
        try:
            await callback._handle(DroppingReader(), writer)
        finally:
            await callback.aclose()
        assert writer.closed


class TestOAuthCallbackConfig:
    def test_uses_explicit_redirect_port(self):
        port = _free_port()
        oauth = MCPOAuth(redirect_port=port, open_browser=False)
        callback = oauth._callback([])
        try:
            assert callback.redirect_uri == f"http://127.0.0.1:{port}/callback"
        finally:
            asyncio.run(callback.aclose())

    def test_reports_unavailable_explicit_redirect_port(self, monkeypatch):
        def fail(host: str, port: int):
            raise OSError("address in use")

        monkeypatch.setattr(oauth_module, "_bind_loopback", fail)
        oauth = MCPOAuth(redirect_port=4321, open_browser=False)
        with pytest.raises(OSError, match="Cannot listen on 127.0.0.1:4321"):
            oauth._callback([])

    def test_skips_stored_redirect_uri_with_unavailable_port(self, monkeypatch):
        real_bind = oauth_module._bind_loopback

        def bind(host: str, port: int):
            if port == 4444:
                raise OSError("address in use")
            return real_bind(host, port)

        monkeypatch.setattr(oauth_module, "_bind_loopback", bind)
        callback = MCPOAuth(open_browser=False)._callback(
            ["http://127.0.0.1:4444/callback"]
        )
        try:
            assert callback.redirect_uri.startswith("http://127.0.0.1:")
            assert callback.redirect_uri != "http://127.0.0.1:4444/callback"
        finally:
            asyncio.run(callback.aclose())

    async def test_provider_closes_callback_socket_on_setup_failure(
        self, tmp_path, monkeypatch
    ):
        import mcp.client.auth as auth_module

        real_bind = oauth_module._bind_loopback
        sockets = []

        def bind(host: str, port: int):
            sock, chosen = real_bind(host, port)
            sockets.append(sock)
            return sock, chosen

        def fail(**kwargs):
            raise RuntimeError("bad metadata")

        monkeypatch.setattr(oauth_module, "_bind_loopback", bind)
        monkeypatch.setattr(auth_module, "OAuthClientProvider", fail)
        oauth = MCPOAuth(token_path=tmp_path / "tokens.json", open_browser=False)
        with pytest.raises(RuntimeError, match="bad metadata"):
            await oauth._provider("https://example.com/mcp")
        assert sockets
        assert sockets[0].fileno() == -1
