"""Tests for Dockerfile image builds."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from dspy_agent_tools import Build, Sandbox
from dspy_agent_tools.sandbox import SandboxError

from .helpers import (
    FakeImage,
    _docker_runner,
    _dockerfile,
    add,
)


def test_docker_build_failure_reports_output(monkeypatch, tmp_path):
    import dspy_agent_tools.sandbox.images as sandbox_module

    monkeypatch.setattr(sandbox_module.shutil, "which", lambda _: "/usr/bin/docker")
    monkeypatch.setattr(
        sandbox_module.subprocess,
        "run",
        lambda argv, **kwargs: SimpleNamespace(returncode=1, stdout="", stderr="boom"),
    )
    tools = Sandbox([add], dockerfile=_dockerfile(tmp_path), path=tmp_path)

    with pytest.raises(SandboxError, match="Docker build failed"):
        tools[0](a=1, b=2)


def test_docker_save_failure_reports_output(monkeypatch, tmp_path):
    import dspy_agent_tools.sandbox.images as sandbox_module

    monkeypatch.setattr(sandbox_module.shutil, "which", lambda _: "/usr/bin/docker")
    monkeypatch.setattr(
        sandbox_module.subprocess,
        "run",
        lambda argv, **kwargs: SimpleNamespace(
            returncode=1 if "save" in argv else 0,
            stdout="",
            stderr="save failed",
        ),
    )
    tools = Sandbox([add], dockerfile=_dockerfile(tmp_path), path=tmp_path)

    with pytest.raises(SandboxError, match="Docker save failed"):
        tools[0](a=1, b=2)


def test_dockerfile_builds_and_loads_the_image(fake_msb, monkeypatch, tmp_path):
    import dspy_agent_tools.sandbox.images as sandbox_module

    calls: list[list[str]] = []
    monkeypatch.setattr(sandbox_module.shutil, "which", lambda _: "/usr/bin/docker")
    monkeypatch.setattr(sandbox_module.subprocess, "run", _docker_runner(calls))
    context = tmp_path / "context"
    context.mkdir()

    tools = Sandbox(
        [add],
        build=Build(
            dockerfile=_dockerfile(tmp_path),
            context=context,
            args={"TOKEN": "x"},
            target="base",
            platform="linux/arm64",
            no_cache=True,
        ),
        path=tmp_path,
    )

    assert tools[0](a=1, b=2) == 3
    build = next(call for call in calls if "build" in call)
    assert build[:3] == ["/usr/bin/docker", "build", "--load"]
    assert tools._build_tag in build
    assert "-f" in build
    assert "--build-arg" in build and "TOKEN=x" in build
    assert "--target" in build and "base" in build
    assert "--platform" in build and "linux/arm64" in build
    assert "--no-cache" in build
    assert build[-1] == str(context.resolve())
    assert fake_msb.created[-1]["image"] == tools._build_tag
    assert fake_msb.created[-1]["ephemeral"] is True
    assert fake_msb.created[-1]["workdir"] == "/workspace"
    assert FakeImage.loaded[-1]["tag"] == tools._build_tag
    assert FakeImage.loaded[-1]["data"] == b"docker-archive"


def test_build_tag_override(fake_msb, monkeypatch, tmp_path):
    import dspy_agent_tools.sandbox.images as sandbox_module

    calls: list[list[str]] = []
    monkeypatch.setattr(sandbox_module.shutil, "which", lambda _: "/usr/bin/docker")
    monkeypatch.setattr(sandbox_module.subprocess, "run", _docker_runner(calls))
    tools = Sandbox(
        [add],
        build=Build(dockerfile=_dockerfile(tmp_path), tag="app:local"),
        path=tmp_path,
    )

    assert tools._build_tag == "app:local"
    assert tools[0](a=1, b=2) == 3
    assert fake_msb.created[-1]["image"] == "app:local"


def test_dockerfile_conflicts_with_sandbox(fake_msb, tmp_path):
    with pytest.raises(ValueError, match="either image= or dockerfile="):
        Sandbox(
            [add],
            image="python:3.13",
            dockerfile=_dockerfile(tmp_path),
            path=tmp_path,
        )


def test_dockerfile_requires_docker(monkeypatch, tmp_path):
    import dspy_agent_tools.sandbox.images as sandbox_module

    monkeypatch.setattr(sandbox_module.shutil, "which", lambda _: None)
    tools = Sandbox([add], dockerfile=_dockerfile(tmp_path), path=tmp_path)

    with pytest.raises(SandboxError, match="requires the Docker CLI"):
        tools[0](a=1, b=2)


def test_dockerfile_uses_cached_image(fake_msb, monkeypatch, tmp_path):
    import dspy_agent_tools.sandbox.images as sandbox_module

    calls: list[list[str]] = []
    monkeypatch.setattr(sandbox_module.shutil, "which", lambda _: "/usr/bin/docker")
    monkeypatch.setattr(sandbox_module.subprocess, "run", _docker_runner(calls))
    tools = Sandbox([add], dockerfile=_dockerfile(tmp_path), path=tmp_path)
    FakeImage.cached.add(tools._build_tag)

    assert tools[0](a=1, b=2) == 3
    assert calls == []
    assert FakeImage.loaded == []
    assert fake_msb.created[-1]["image"] == tools._build_tag


def test_dockerfile_validation(tmp_path):
    with pytest.raises(ValueError, match="Dockerfile does not exist"):
        Sandbox([add], dockerfile=tmp_path / "missing", path=tmp_path)
    with pytest.raises(ValueError, match="build context is not a directory"):
        Sandbox(
            [add],
            build=Build(
                dockerfile=_dockerfile(tmp_path),
                context=tmp_path / "missing",
            ),
            path=tmp_path,
        )


def test_image_load_failure_raises(fake_msb, monkeypatch, tmp_path):
    import dspy_agent_tools.sandbox.images as sandbox_module

    monkeypatch.setattr(sandbox_module.shutil, "which", lambda _: "/usr/bin/docker")
    monkeypatch.setattr(sandbox_module.subprocess, "run", _docker_runner([]))
    FakeImage.load_error = True
    tools = Sandbox([add], dockerfile=_dockerfile(tmp_path), path=tmp_path)

    with pytest.raises(SandboxError, match="Could not import the built image"):
        tools[0](a=1, b=2)
