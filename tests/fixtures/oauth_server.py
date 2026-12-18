"""OAuth-protected Streamable HTTP MCP server used by tests/mcp/test_oauth.py."""

import argparse
import base64
import hashlib
import json
import secrets
from collections.abc import Sequence
from urllib.parse import parse_qs, urlencode

import uvicorn
from mcp.server import MCPServer

server = MCPServer("dspy-agent-tools oauth test server")


@server.tool()
def add(a: int, b: int) -> int:
    """Add two integers and return the sum."""
    return a + b


@server.tool()
def echo(text: str) -> str:
    """Echo the supplied text back unchanged."""
    return text


class OAuthApp:
    """Minimal OAuth authorization server in front of the MCP server."""

    def __init__(self, base_url: str) -> None:
        self.base_url = base_url
        self.mcp_app = server.streamable_http_app(host="127.0.0.1")
        self.clients: dict[str, dict] = {}
        self.codes: dict[str, dict] = {}
        self.access_tokens: set[str] = set()
        self.refresh_tokens: set[str] = set()

    async def __call__(self, scope, receive, send) -> None:
        if scope["type"] != "http":
            await self.mcp_app(scope, receive, send)
            return
        path = scope["path"]
        if path == "/mcp":
            headers = {key.lower(): value for key, value in scope["headers"]}
            authorization = headers.get(b"authorization", b"").decode()
            token = authorization.removeprefix("Bearer ")
            if authorization.startswith("Bearer ") and token in self.access_tokens:
                await self.mcp_app(scope, receive, send)
                return
            metadata = f"{self.base_url}/.well-known/oauth-protected-resource/mcp"
            await self._json(
                send,
                401,
                {"message": "A bearer token is required", "code": 401},
                extra_headers=[
                    (
                        b"www-authenticate",
                        f'Bearer resource_metadata="{metadata}"'.encode(),
                    )
                ],
            )
            return
        if path == "/.well-known/oauth-protected-resource/mcp":
            await self._json(
                send,
                200,
                {
                    "resource": f"{self.base_url}/mcp",
                    "authorization_servers": [self.base_url],
                    "bearer_methods_supported": ["header"],
                    "scopes_supported": ["openid", "profile", "email"],
                },
            )
            return
        if path == "/.well-known/oauth-authorization-server":
            await self._json(
                send,
                200,
                {
                    "issuer": self.base_url,
                    "authorization_endpoint": f"{self.base_url}/authorize",
                    "token_endpoint": f"{self.base_url}/token",
                    "registration_endpoint": f"{self.base_url}/register",
                    "response_types_supported": ["code"],
                    "grant_types_supported": ["authorization_code", "refresh_token"],
                    "code_challenge_methods_supported": ["S256"],
                    "token_endpoint_auth_methods_supported": ["none"],
                    "scopes_supported": ["openid", "profile", "email"],
                },
            )
            return
        if path == "/register":
            body = json.loads((await self._body(receive)) or b"{}")
            client_id = f"client-{len(self.clients) + 1}"
            registration = {
                "client_id": client_id,
                "client_name": body.get("client_name"),
                "redirect_uris": body.get("redirect_uris"),
                "grant_types": body.get("grant_types"),
                "response_types": body.get("response_types", ["code"]),
                "token_endpoint_auth_method": body.get(
                    "token_endpoint_auth_method", "none"
                ),
                "scope": body.get("scope"),
            }
            self.clients[client_id] = registration
            await self._json(send, 201, registration)
            return
        if path == "/authorize":
            query = parse_qs(scope["query_string"].decode())
            client_id = self._one(query, "client_id")
            client = self.clients.get(client_id or "")
            redirect_uri = self._one(query, "redirect_uri")
            if client is None or redirect_uri not in (
                client.get("redirect_uris") or []
            ):
                await self._json(
                    send,
                    400,
                    {
                        "error": "invalid_request",
                        "error_description": "unknown client or redirect_uri",
                    },
                )
                return
            if self._one(query, "deny"):
                location = urlencode(
                    {
                        "error": "access_denied",
                        "error_description": "user denied access",
                        "state": self._one(query, "state") or "",
                    }
                )
                await self._redirect(send, f"{redirect_uri}?{location}")
                return
            code = secrets.token_urlsafe(16)
            self.codes[code] = {
                "client_id": client_id,
                "redirect_uri": redirect_uri,
                "code_challenge": self._one(query, "code_challenge"),
                "scope": self._one(query, "scope"),
            }
            params = urlencode(
                {
                    "code": code,
                    "state": self._one(query, "state") or "",
                    "iss": self.base_url,
                }
            )
            await self._redirect(send, f"{redirect_uri}?{params}")
            return
        if path == "/token":
            form = parse_qs((await self._body(receive)).decode())
            grant_type = self._one(form, "grant_type")
            if grant_type == "authorization_code":
                code = self._one(form, "code") or ""
                record = self.codes.pop(code, None)
                verifier = self._one(form, "code_verifier") or ""
                challenge = (
                    base64.urlsafe_b64encode(hashlib.sha256(verifier.encode()).digest())
                    .decode()
                    .rstrip("=")
                )
                if (
                    record is None
                    or record["client_id"] != self._one(form, "client_id")
                    or record["redirect_uri"] != self._one(form, "redirect_uri")
                    or record["code_challenge"] != challenge
                ):
                    await self._json(
                        send,
                        400,
                        {
                            "error": "invalid_grant",
                            "error_description": "bad authorization code or verifier",
                        },
                    )
                    return
                scope = record["scope"]
            elif grant_type == "refresh_token":
                refresh = self._one(form, "refresh_token") or ""
                if refresh not in self.refresh_tokens:
                    await self._json(
                        send,
                        400,
                        {
                            "error": "invalid_grant",
                            "error_description": "bad refresh token",
                        },
                    )
                    return
                self.refresh_tokens.discard(refresh)
                scope = None
            else:
                await self._json(send, 400, {"error": "unsupported_grant_type"})
                return
            access = secrets.token_urlsafe(16)
            refresh = secrets.token_urlsafe(16)
            self.access_tokens.add(access)
            self.refresh_tokens.add(refresh)
            payload = {
                "access_token": access,
                "token_type": "Bearer",
                "expires_in": 3600,
                "refresh_token": refresh,
            }
            if scope:
                payload["scope"] = scope
            await self._json(send, 200, payload)
            return
        await self._json(send, 404, {"message": "Not Found"})

    @staticmethod
    def _one(params: dict[str, list[str]], name: str) -> str | None:
        values = params.get(name)
        return values[0] if values else None

    @staticmethod
    async def _body(receive) -> bytes:
        chunks: list[bytes] = []
        while True:
            message = await receive()
            if message["type"] != "http.request":
                break
            chunks.append(message.get("body", b""))
            if not message.get("more_body"):
                break
        return b"".join(chunks)

    @staticmethod
    async def _json(
        send,
        status: int,
        payload: dict,
        *,
        extra_headers: Sequence[tuple[bytes, bytes]] = (),
    ) -> None:
        body = json.dumps(payload).encode()
        headers = [
            (b"content-type", b"application/json"),
            (b"content-length", str(len(body)).encode()),
            *extra_headers,
        ]
        await send(
            {"type": "http.response.start", "status": status, "headers": headers}
        )
        await send({"type": "http.response.body", "body": body})

    @staticmethod
    async def _redirect(send, location: str) -> None:
        await send(
            {
                "type": "http.response.start",
                "status": 302,
                "headers": [
                    (b"location", location.encode()),
                    (b"content-length", b"0"),
                ],
            }
        )
        await send({"type": "http.response.body", "body": b""})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("port", type=int)
    args = parser.parse_args()
    app = OAuthApp(f"http://127.0.0.1:{args.port}")
    uvicorn.run(app, host="127.0.0.1", port=args.port, log_level="warning")
