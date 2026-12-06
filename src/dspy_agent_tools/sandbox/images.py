"""Local Dockerfile builds and registry credentials."""

from __future__ import annotations

import asyncio
import logging
import shutil
import subprocess
import tempfile
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from .errors import SandboxError
from .registry import _docker_registry_auth, _registry_host

logger = logging.getLogger(__name__)


class ImageMixin:
    """Build local images and resolve private-registry auth."""

    def _image_registry_auth(self: Any, image: str) -> Any:
        """Resolve an explicit, mapping, tuple, or Docker-config credential."""
        if self._registry_auth is None:
            if _registry_host(image) == "docker.io":
                return None
            credentials: Any = "auto"
        else:
            credentials = self._registry_auth
        if credentials == "auto":
            credentials = _docker_registry_auth(image)
            if credentials is None:
                return None
        if isinstance(credentials, Mapping):
            username = credentials.get("username")
            password = credentials.get("password")
            if username is not None and password is not None:
                credentials = (username, password)
        if isinstance(credentials, (tuple, list)) and len(credentials) == 2:
            try:
                from microsandbox import RegistryAuth
            except ImportError as exc:  # pragma: no cover - environment specific
                raise ImportError(
                    "dspy_agent_tools.Sandbox requires microsandbox. "
                    "Install it with: uv add 'dspy-agent-tools[sandbox]'"
                ) from exc
            return RegistryAuth.basic(str(credentials[0]), str(credentials[1]))
        return credentials

    async def _build_local_image(self: Any) -> None:
        """Build a Dockerfile and import the image into microsandbox's cache."""
        from microsandbox import Image

        tag = self._build_tag
        if not self._build_no_cache:
            try:
                await Image.get(tag)
                self._image = tag
                return
            except Exception as exc:  # noqa: BLE001 - absent from the local cache
                logger.debug("Image %r is not cached: %s", tag, exc)
        docker = shutil.which("docker")
        if docker is None:
            raise SandboxError(
                "dockerfile= requires the Docker CLI on PATH to build the image"
            )
        await asyncio.to_thread(self._docker_build, docker)
        with tempfile.TemporaryDirectory(prefix="dspy-sandbox-image-") as temporary:
            archive = Path(temporary) / "image.tar"
            await asyncio.to_thread(self._docker_save, docker, archive)
            try:
                await Image.load(str(archive), tag=tag)
            except Exception as exc:
                raise SandboxError(
                    f"Could not import the built image {tag!r} into microsandbox"
                ) from exc
        self._image = tag

    def _docker_build(self: Any, docker: str) -> None:
        assert self._dockerfile_path is not None
        argv = [
            docker,
            "build",
            "--load",
            "-t",
            self._build_tag,
            "-f",
            self._dockerfile_path,
        ]
        for key, value in self._build_args.items():
            argv += ["--build-arg", f"{key}={value}"]
        if self._build_target:
            argv += ["--target", self._build_target]
        if self._build_platform:
            argv += ["--platform", self._build_platform]
        if self._build_no_cache:
            argv.append("--no-cache")
        argv.append(self._build_context)
        process = subprocess.run(argv, capture_output=True, text=True, check=False)
        if process.returncode != 0:
            detail = (process.stderr or process.stdout).strip()[-4000:]
            raise SandboxError(
                f"Docker build failed with exit code {process.returncode}:\n{detail}"
            )

    def _docker_save(self: Any, docker: str, archive: Path) -> None:
        process = subprocess.run(
            [docker, "save", self._build_tag, "-o", str(archive)],
            capture_output=True,
            text=True,
            check=False,
        )
        if process.returncode != 0:
            detail = (process.stderr or process.stdout).strip()[-4000:]
            raise SandboxError(
                f"Docker save failed with exit code {process.returncode}:\n{detail}"
            )
