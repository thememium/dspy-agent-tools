"""Resolve credentials for private OCI registries."""

from __future__ import annotations

import base64
import json
import os
import subprocess  # nosec  # fixed credential helper argv
from pathlib import Path


def _registry_host(reference: str) -> str:
    """Return the registry hostname for an OCI image reference."""
    if "/" not in reference:
        return "docker.io"
    first = reference.split("/", 1)[0]
    if "." in first or ":" in first or first == "localhost":
        return first
    return "docker.io"


def _docker_registry_auth(reference: str) -> tuple[str, str] | None:
    """Load registry credentials from Docker's config or credential helper."""
    host = _registry_host(reference)
    config_dir = Path(
        os.environ.get("DOCKER_CONFIG", str(Path.home() / ".docker"))
    ).expanduser()
    try:
        config = json.loads((config_dir / "config.json").read_text())
    except (OSError, ValueError):
        return None

    helper = (config.get("credHelpers") or {}).get(host) or config.get("credsStore")
    if helper:
        server = "https://index.docker.io/v1/" if host == "docker.io" else host
        try:
            process = subprocess.run(  # nosec  # fixed argv, no shell
                [f"docker-credential-{helper}", "get"],
                input=server,
                capture_output=True,
                text=True,
                timeout=10,
                check=False,
            )
        except (OSError, subprocess.SubprocessError):
            process = None
        if process is not None and process.returncode == 0:
            try:
                payload = json.loads(process.stdout)
            except ValueError:
                payload = {}
            username = payload.get("Username")
            secret = payload.get("Secret")
            if username and secret:
                return str(username), str(secret)

    auths = config.get("auths") or {}
    keys = [host, f"https://{host}", f"https://{host}/v1/"]
    if host == "docker.io":
        keys += ["https://index.docker.io/v1/", "index.docker.io"]
    for key in keys:
        encoded = (auths.get(key) or {}).get("auth")
        if not encoded:
            continue
        try:
            decoded = base64.b64decode(encoded).decode()
        except (ValueError, UnicodeDecodeError):
            continue
        username, separator, secret = decoded.partition(":")
        if separator and username:
            return username, secret
    return None
