"""Opt-in integration test against a real microsandbox microVM.

Set ``DSPY_AGENT_TOOLS_SANDBOX_INTEGRATION=1`` to run it. The image defaults
to ``mirror.gcr.io/library/python:3.13-slim`` (Google's public pull-through
cache, so no registry login is needed) and can be overridden with
``DSPY_AGENT_TOOLS_SANDBOX_IMAGE``; the image needs a ``python3`` interpreter
but not cloudpickle, pip, or network access inside the guest.
"""

from __future__ import annotations

import asyncio
import hashlib
import os
import sys
import uuid
from importlib.metadata import version
from pathlib import Path
from typing import Any

import pytest

from dspy_agent_tools import Sandbox, read_file
from dspy_agent_tools.sandbox import Provisioning, SandboxToolError

RUN = os.environ.get("DSPY_AGENT_TOOLS_SANDBOX_INTEGRATION") == "1"
BROWSER = os.environ.get("DSPY_AGENT_TOOLS_SANDBOX_BROWSER") == "1"
DOCKER = os.environ.get("DSPY_AGENT_TOOLS_SANDBOX_DOCKER") == "1"
IMAGE = os.environ.get(
    "DSPY_AGENT_TOOLS_SANDBOX_IMAGE", "mirror.gcr.io/library/python:3.13-slim"
)
BROWSER_SNAPSHOT = (
    os.environ.get("DSPY_AGENT_TOOLS_SANDBOX_BROWSER_SNAPSHOT", "1") != "0"
)

pytestmark = pytest.mark.integration


def _browser_snapshot_group() -> str:
    """Cache key for a provisioned browser guest."""
    payload = (
        f"{version('microsandbox')}|{IMAGE}|{sys.version_info[0]}.{sys.version_info[1]}"
    )
    return "dspy-browser-" + hashlib.sha256(payload.encode()).hexdigest()[:12]


async def _restore_browser_guest(group: str, workspace: Path):
    """Boot a fresh microVM from the cached browser snapshot, if present."""
    if not BROWSER_SNAPSHOT:
        return None
    try:
        from microsandbox import Sandbox as MicroVM
        from microsandbox import Snapshot, Volume

        snapshot = await (await Snapshot.get(group)).head()
        if snapshot is None:
            return None
        return await MicroVM.restore(
            snapshot,
            name=f"dspy-browser-{uuid.uuid4().hex[:12]}",
            volumes={"/workspace": Volume.bind(str(workspace.resolve()))},
            workdir="/workspace",
        )
    except Exception as exc:  # noqa: BLE001 - a cold cache is expected
        print(f"browser snapshot unavailable: {exc}", file=sys.stderr)
        return None


def add(a: int, b: int) -> int:
    """Add two integers."""
    return a + b


def read_text(path: str) -> str:
    """Read a file inside the guest."""
    return Path(path).read_text()


def cloudpickle_origin() -> str:
    """Report where the guest imported cloudpickle from."""
    import cloudpickle

    return cloudpickle.__file__


def explode() -> None:
    """Raise an error inside the guest."""
    raise RuntimeError("integration failure")


def package_origin() -> str:
    """Report where the guest imported dspy_agent_tools from."""
    import dspy_agent_tools

    return dspy_agent_tools.__file__


@pytest.fixture(scope="module", autouse=True)
def require_microsandbox():
    if not (RUN or BROWSER or DOCKER):
        pytest.skip(
            "set DSPY_AGENT_TOOLS_SANDBOX_INTEGRATION=1 to start a real microVM"
        )
    pytest.importorskip("microsandbox")


def test_wrapper_round_trip_in_real_microvm(tmp_path):
    import cloudpickle

    # The guest has no pytest or test package, so serialize these functions by
    # value instead of by module reference.
    cloudpickle.register_pickle_by_value(sys.modules[__name__])

    workspace = tmp_path / "workspace"
    workspace.mkdir()
    (workspace / "hello.txt").write_text("hello from the real guest")

    tools = Sandbox(
        [add, read_text, cloudpickle_origin, explode, package_origin, read_file],
        image=IMAGE,
        path=workspace,
        name=f"dspy-integration-{os.getpid()}",
    )

    async def scenario() -> None:
        try:
            assert await tools[0].acall(a=20, b=22) == 42
            assert (
                await tools[1].acall(path=str(workspace / "hello.txt"))
                == "hello from the real guest"
            )
            origin = await tools[2].acall()
            assert origin.startswith("/tmp/dspy-agent-tools-cloudpickle-")
            assert origin.endswith(".zip/cloudpickle/__init__.py")
            with pytest.raises(SandboxToolError, match="integration failure"):
                await tools[3].acall()
            package = await tools[4].acall()
            assert package.startswith("/tmp/dspy-agent-tools-package-")
            assert package.endswith(".zip/dspy_agent_tools/__init__.py")
            content, _snapshot = await tools[5].acall(path=str(workspace / "hello.txt"))
            assert "hello from the real guest" in content
        finally:
            await tools.aclose()

    asyncio.run(scenario())
    assert tools.sandbox is None


@pytest.mark.skipif(
    not BROWSER,
    reason="set DSPY_AGENT_TOOLS_SANDBOX_BROWSER=1 to install and run Chrome",
)
def test_browser_inside_real_microvm(tmp_path):
    from dspy_agent_tools import Browser

    workspace = tmp_path / "workspace"
    workspace.mkdir()
    group = _browser_snapshot_group()

    async def scenario() -> None:
        cached = await _restore_browser_guest(group, workspace)
        source: dict[str, Any] = (
            {"sandbox": cached} if cached is not None else {"image": IMAGE}
        )
        tools = Sandbox(
            Browser(),
            **source,
            path=workspace,
            # A restored handle keeps its own network; skip the default worker
            # isolation there. Image-created guests opt into public egress.
            network=None if cached is not None else True,
            name=f"dspy-browser-{os.getpid()}",
        )
        by_name = {tool.name: tool for tool in tools}
        try:
            await tools.prepare()
            if cached is None and BROWSER_SNAPSHOT:
                try:
                    await tools.sandbox.snapshot(group, initial_checkpoint="ready")
                except Exception as exc:  # noqa: BLE001 - caching is optional
                    print(f"browser snapshot not captured: {exc}", file=sys.stderr)
            result = await by_name["browser_open"].acall(
                url="https://example.com", format="text"
            )
            assert "Example Domain" in str(result)

            shot = await by_name["browser_screenshot"].acall(path="browser-shot.png")
            assert shot["status"] == "ok"
            assert (workspace / "browser-shot.png").exists()

            snapshot = await by_name["browser_snapshot"].acall(
                format="both", max_nodes=200
            )
            assert snapshot["status"] == "ok"
            assert snapshot["node_count"] > 0
            assert snapshot["nodes"]
            assert (
                "This domain is for use in documentation examples" in snapshot["text"]
            )

            evaluated = await by_name["browser_evaluate"].acall(
                script="return document.title"
            )
            assert evaluated["status"] == "ok"
            assert evaluated["result"] == "Example Domain"
        finally:
            await tools.aclose()
            if cached is not None:
                await cached.destroy()

    asyncio.run(scenario())


@pytest.mark.skipif(
    not DOCKER,
    reason="set DSPY_AGENT_TOOLS_SANDBOX_DOCKER=1 to build a Dockerfile",
)
def test_dockerfile_is_built_and_used(tmp_path):
    import cloudpickle

    cloudpickle.register_pickle_by_value(sys.modules[__name__])
    dockerfile = tmp_path / "Dockerfile"
    dockerfile.write_text(
        "FROM mirror.gcr.io/library/python:3.13-slim\n"
        "RUN echo 'built by docker' > /built.txt\n"
    )
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    tools = Sandbox(
        [read_text],
        dockerfile=dockerfile,
        path=workspace,
        name=f"dspy-docker-{os.getpid()}",
        provisioning=Provisioning(
            install_package=False,
            install_dependencies=False,
            install_system_dependencies=False,
        ),
    )

    async def scenario() -> None:
        try:
            assert await tools[0].acall(path="/built.txt") == "built by docker\n"
        finally:
            await tools.aclose()

    asyncio.run(scenario())
