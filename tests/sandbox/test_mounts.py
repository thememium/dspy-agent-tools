"""Tests for mount and path rewriting."""

from __future__ import annotations

import pytest

from dspy_agent_tools import Sandbox
from dspy_agent_tools.sandbox import Mount, Provisioning

from .helpers import (
    FakeSandbox,
    add,
    echo,
)


async def test_image_creation_mounts_workspace_and_extra_folders(fake_msb, tmp_path):
    workspace = tmp_path / "project"
    extra = tmp_path / "cache"
    other = tmp_path / "shared"
    for folder in (workspace, extra, other):
        folder.mkdir()

    tools = Sandbox(
        [add],
        image="python:3.13",
        name="worker",
        path=workspace,
        mounts=[extra, Mount(str(other), "/data", True)],
        sandbox_options={"cpus": 2},
        timeout=30.0,
    )

    assert tools.workspace == "/workspace"
    assert tools.mounts[0] == Mount(str(workspace), "/workspace", False)
    assert tools.mounts[1].guest == "/workspace/cache"
    assert await tools[0].acall(a=1, b=2) == 3

    created = fake_msb.created[-1]
    assert created["name"] == "worker"
    assert created["image"] == "python:3.13"
    assert created["cpus"] == 2
    assert created["ephemeral"] is True
    assert created["workdir"] == "/workspace"
    volumes = created["volumes"]
    assert set(volumes) == {"/workspace", "/workspace/cache", "/data"}
    assert volumes["/workspace"].host == str(workspace.resolve())
    assert volumes["/workspace"].readonly is False
    assert volumes["/data"].readonly is True
    assert "timeout" not in created

    await tools.aclose()
    assert created["handle"].destroyed is True


def test_live_handle_rejects_mounts(tmp_path):
    extra = tmp_path / "extra"
    extra.mkdir()

    with pytest.raises(ValueError, match="mounts can only be applied"):
        Sandbox([add], sandbox=FakeSandbox(tmp_path), path=tmp_path, mounts=[extra])


def test_mount_validation(tmp_path):
    first = tmp_path / "first"
    second = tmp_path / "second"
    first.mkdir()
    second.mkdir()

    with pytest.raises(ValueError, match="Duplicate sandbox mount destination"):
        Sandbox(
            [add],
            image="python:3.13",
            path=tmp_path,
            mounts=[(first, "/data"), (second, "/data")],
        )
    with pytest.raises(ValueError, match="must be absolute"):
        Sandbox(
            [add],
            image="python:3.13",
            path=tmp_path,
            mounts=[Mount(str(first), "data")],
        )
    with pytest.raises(TypeError, match="mounts entries"):
        Sandbox([add], image="python:3.13", path=tmp_path, mounts=[(str(first),)])
    with pytest.raises(ValueError, match="not a directory"):
        Sandbox(
            [add], image="python:3.13", path=tmp_path, mounts=[tmp_path / "missing"]
        )


def test_path_arguments_rewrite_into_workspace(tmp_path):
    handle = FakeSandbox(tmp_path)
    tools = Sandbox([echo], sandbox=handle, path=tmp_path)
    inside = str(tmp_path / "src" / "main.py")

    assert tools[0](value=inside) == "/workspace/src/main.py"
    assert tools[0](value=str(tmp_path)) == "/workspace"
    assert tools[0](value="relative.txt") == "relative.txt"
    assert tools[0](value="/somewhere/else") == "/somewhere/else"


def test_path_arguments_rewrite_through_symlinks(tmp_path):
    real = tmp_path / "real"
    real.mkdir()
    alias = tmp_path / "alias"
    alias.symlink_to(real, target_is_directory=True)
    handle = FakeSandbox(tmp_path)
    tools = Sandbox([echo], sandbox=handle, path=real)

    assert tools[0](value=str(alias / "notes.txt")) == "/workspace/notes.txt"


def test_path_rewriting_can_be_disabled(tmp_path):
    handle = FakeSandbox(tmp_path)
    tools = Sandbox([echo], sandbox=handle, path=tmp_path, rewrite_paths=False)
    inside = str(tmp_path / "file.txt")

    assert tools[0](value=inside) == inside
    assert tools[0](value=str(tmp_path)) == str(tmp_path)


def test_workspace_and_path_validation(tmp_path):
    with pytest.raises(ValueError, match="must be absolute"):
        Sandbox([add], image="python:3.13", path=tmp_path, workspace="workspace")
    with pytest.raises(ValueError, match="not a directory"):
        Sandbox([add], image="python:3.13", path=tmp_path / "missing")
    with pytest.raises(ValueError, match="Pass 'volumes'"):
        Sandbox(
            [add],
            image="python:3.13",
            path=tmp_path,
            sandbox_options={"volumes": {}},
        )
    with pytest.raises(ValueError, match="Pass 'ephemeral'"):
        Sandbox(
            [add],
            image="python:3.13",
            path=tmp_path,
            sandbox_options={"ephemeral": True},
        )


def test_path_none_mounts_nothing(fake_msb, tmp_path):
    tools = Sandbox(
        [echo],
        image="python:3.13",
        path=None,
        provisioning=Provisioning(
            install_package=False,
            install_dependencies=False,
            install_system_dependencies=False,
        ),
    )
    assert tools.mounts == ()

    value = str(tmp_path / "file.txt")
    assert tools[0](value=value) == value
    assert fake_msb.created[-1]["volumes"] == {}
    assert fake_msb.created[-1]["workdir"] == "/"


async def test_path_none_creates_the_workspace_in_the_guest(tmp_path):
    handle = FakeSandbox(tmp_path)
    tools = Sandbox([add], sandbox=handle, path=None)

    assert await tools[0].acall(a=1, b=2) == 3
    assert await handle.fs.exists("/workspace")


def test_default_mounts_nothing(fake_msb):
    tools = Sandbox(
        [add],
        image="python:3.13",
        provisioning=Provisioning(
            install_package=False,
            install_dependencies=False,
            install_system_dependencies=False,
        ),
    )

    assert tools.mounts == ()
    assert tools[0](a=1, b=2) == 3
    assert fake_msb.created[-1]["volumes"] == {}
