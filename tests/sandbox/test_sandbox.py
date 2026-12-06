"""Tests for core sandbox lifecycle and catalog wrapping."""

from __future__ import annotations

import asyncio

from dspy_agent_tools import Sandbox, Toolbox
from dspy_agent_tools.sandbox import Mount

from .helpers import FakeMicrosandbox, FakeSandbox, add


def test_async_context_manager_stops_owned_sandbox(fake_msb, tmp_path):
    async def scenario() -> None:
        async with Sandbox([add], sandbox="python:3.13", path=tmp_path) as tools:
            assert await tools[0].acall(a=2, b=2) == 4
        handle = fake_msb.created[-1]["handle"]
        assert handle.destroyed is True

    asyncio.run(scenario())


def test_close_inside_running_loop_schedules_stop(fake_msb, tmp_path):
    async def scenario() -> None:
        tools = Sandbox([add], sandbox="python:3.13", path=tmp_path)
        assert await tools[0].acall(a=1, b=2) == 3
        handle = fake_msb.created[-1]["handle"]
        tools.close()
        assert tools._close_task is not None
        await tools._close_task
        assert handle.destroyed is True

    asyncio.run(scenario())


def test_concurrent_calls_create_one_sandbox(fake_msb, tmp_path, monkeypatch):
    created: list[str] = []
    original_create = FakeMicrosandbox.create.__func__

    async def slow_create(cls, name: str, **kwargs) -> FakeSandbox:
        created.append(name)
        await asyncio.sleep(0)
        kwargs["root"] = tmp_path
        return await original_create(cls, name, **kwargs)

    monkeypatch.setattr(FakeMicrosandbox, "create", classmethod(slow_create))
    tools = Sandbox([add], sandbox="python:3.13", path=tmp_path)

    async def scenario():
        return await asyncio.gather(
            tools[0].acall(a=1, b=2),
            tools[0].acall(a=3, b=4),
        )

    assert asyncio.run(scenario()) == [3, 7]
    assert len(created) == 1


def test_default_image_is_created_lazily(fake_msb, tmp_path):
    tools = Sandbox([add], path=tmp_path)

    assert fake_msb.created == []
    assert tools[0](a=1, b=1) == 2
    assert fake_msb.created[-1]["image"] == "mirror.gcr.io/library/python:3.13-slim"


def test_empty_catalog_still_validates_path(tmp_path):
    tools = Sandbox([], sandbox=FakeSandbox(tmp_path), path=tmp_path)
    assert list(tools) == []


def test_ephemeral_can_be_disabled(fake_msb, tmp_path):
    tools = Sandbox([add], sandbox="python:3.13", path=tmp_path, ephemeral=False)
    assert tools[0](a=1, b=2) == 3
    assert fake_msb.created[-1]["ephemeral"] is False


def test_handle_is_exposed_and_created_lazily(fake_msb, tmp_path):
    tools = Sandbox([add], sandbox="python:3.13", path=tmp_path)
    assert tools.sandbox is None

    handle = asyncio.run(tools.ensure_sandbox())
    assert tools.sandbox is handle
    assert asyncio.run(tools.ensure_sandbox()) is handle
    assert len(fake_msb.created) == 1


def test_image_creation_mounts_workspace_and_extra_folders(fake_msb, tmp_path):
    workspace = tmp_path / "project"
    extra = tmp_path / "cache"
    other = tmp_path / "shared"
    for folder in (workspace, extra, other):
        folder.mkdir()

    tools = Sandbox(
        [add],
        sandbox="python:3.13",
        name="worker",
        path=workspace,
        mounts=[extra, Mount(str(other), "/data", True)],
        sandbox_options={"cpus": 2},
        timeout=30.0,
    )

    assert tools.workspace == "/workspace"
    assert tools.mounts[0] == Mount(str(workspace), "/workspace", False)
    assert tools.mounts[1].guest == "/workspace/cache"
    assert tools[0](a=1, b=2) == 3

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

    asyncio.run(tools.aclose())
    assert created["handle"].destroyed is True


def test_supplied_handle_is_never_stopped(tmp_path):
    handle = FakeSandbox(tmp_path)
    tools = Sandbox([add], sandbox=handle, path=tmp_path)

    asyncio.run(tools.aclose())
    tools.close()

    assert handle.destroyed is False


def test_sync_close_stops_owned_sandbox(fake_msb, tmp_path):
    tools = Sandbox([add], sandbox="python:3.13", path=tmp_path)
    assert tools[0](a=1, b=2) == 3
    handle = fake_msb.created[-1]["handle"]

    tools.close()
    assert handle.destroyed is True
    tools.close()  # second close is a no-op

    assert fake_msb.created[-1]["name"].startswith("dspy-sandbox-")


def test_sync_context_manager(tmp_path):
    handle = FakeSandbox(tmp_path)
    with Sandbox([add], sandbox=handle, path=tmp_path) as tools:
        assert tools[0](a=1, b=2) == 3
    assert handle.stopped is False


def package_origin() -> str:
    """Report where the guest imported dspy_agent_tools from."""
    import dspy_agent_tools

    return dspy_agent_tools.__file__


def test_toolbox_sandbox_keyword(tmp_path):
    handle = FakeSandbox(tmp_path)
    catalog = Toolbox([add], sandbox=handle, path=tmp_path)

    assert [tool.name for tool in catalog] == ["add"]
    assert catalog[0](a=3, b=4) == 7


def test_toolbox_search_mode_calls_through_sandbox(tmp_path):
    handle = FakeSandbox(tmp_path)
    catalog = Toolbox([add], sandbox=handle, path=tmp_path, mode="search")
    tools = {tool.name: tool for tool in catalog}

    assert (
        asyncio.run(tools["call_tool"].acall(name="add", arguments={"a": 2, "b": 5}))
        == 7
    )


def test_toolbox_wraps_a_sandbox_catalog(tmp_path):
    handle = FakeSandbox(tmp_path)
    inner = Sandbox([add], sandbox=handle, path=tmp_path)
    catalog = Toolbox([inner])

    assert [tool.name for tool in catalog] == ["add"]
    assert catalog[0](a=1, b=2) == 3
