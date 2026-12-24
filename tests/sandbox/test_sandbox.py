"""Tests for core sandbox lifecycle and catalog wrapping."""

from __future__ import annotations

import asyncio
from typing import Any, cast

import dspy
import pytest

from dspy_agent_tools import Build, Provisioning, Registry, Sandbox, Toolbox
from dspy_agent_tools.sandbox import Mount

from .helpers import FakeMicrosandbox, FakeSandbox, _dockerfile, add


async def test_async_context_manager_stops_owned_sandbox(fake_msb, tmp_path):
    async with Sandbox([add], image="python:3.13", path=tmp_path) as tools:
        assert await tools[0].acall(a=2, b=2) == 4
    handle = fake_msb.created[-1]["handle"]
    assert handle.destroyed is True


async def test_close_inside_running_loop_schedules_stop(fake_msb, tmp_path):
    tools = Sandbox([add], image="python:3.13", path=tmp_path)
    assert await tools[0].acall(a=1, b=2) == 3
    handle = fake_msb.created[-1]["handle"]
    tools.close()
    assert tools._close_task is not None
    await tools._close_task
    assert handle.destroyed is True


async def test_concurrent_calls_create_one_sandbox(fake_msb, tmp_path, monkeypatch):
    created: list[str] = []
    original_create = FakeMicrosandbox.create.__func__

    async def slow_create(cls, name: str, **kwargs) -> FakeSandbox:
        created.append(name)
        await asyncio.sleep(0)
        kwargs["root"] = tmp_path
        return await original_create(cls, name, **kwargs)

    monkeypatch.setattr(FakeMicrosandbox, "create", classmethod(slow_create))
    tools = Sandbox([add], image="python:3.13", path=tmp_path)

    assert await asyncio.gather(
        tools[0].acall(a=1, b=2),
        tools[0].acall(a=3, b=4),
    ) == [3, 7]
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
    tools = Sandbox([add], image="python:3.13", path=tmp_path, ephemeral=False)
    assert tools[0](a=1, b=2) == 3
    assert fake_msb.created[-1]["ephemeral"] is False


async def test_named_non_ephemeral_sandbox_reattaches(fake_msb, tmp_path):
    existing = FakeSandbox(tmp_path)
    fake_msb.existing["worker"] = existing

    tools = Sandbox(
        [add],
        image="python:3.13",
        path=tmp_path,
        name="worker",
        ephemeral=False,
    )

    assert await tools.ensure_sandbox() is existing
    assert fake_msb.reattach_calls == ["worker"]
    assert fake_msb.created == []


async def test_named_non_ephemeral_sandbox_creates_when_absent(fake_msb, tmp_path):
    tools = Sandbox(
        [add],
        image="python:3.13",
        path=tmp_path,
        name="worker",
        ephemeral=False,
    )

    handle = await tools.ensure_sandbox()

    assert fake_msb.reattach_calls == ["worker"]
    assert fake_msb.created[-1]["handle"] is handle


async def test_replace_bypasses_reattach(fake_msb, tmp_path):
    existing = FakeSandbox(tmp_path)
    fake_msb.existing["worker"] = existing

    tools = Sandbox(
        [add],
        image="python:3.13",
        path=tmp_path,
        name="worker",
        ephemeral=False,
        sandbox_options={"replace": True},
    )

    handle = await tools.ensure_sandbox()

    assert handle is fake_msb.created[-1]["handle"]
    assert handle is not existing
    assert fake_msb.reattach_calls == []
    assert fake_msb.created[-1]["replace"] is True


async def test_ephemeral_sandbox_ignores_existing_name(fake_msb, tmp_path):
    existing = FakeSandbox(tmp_path)
    fake_msb.existing["worker"] = existing

    tools = Sandbox([add], image="python:3.13", path=tmp_path, name="worker")

    assert await tools.ensure_sandbox() is not existing
    assert fake_msb.reattach_calls == []
    assert fake_msb.created[-1]["name"] == "worker"


async def test_non_ephemeral_close_stops_instead_of_destroying(fake_msb, tmp_path):
    tools = Sandbox([add], image="python:3.13", path=tmp_path, ephemeral=False)
    assert await tools[0].acall(a=1, b=2) == 3
    handle = fake_msb.created[-1]["handle"]

    await tools.aclose()

    assert handle.stopped is True
    assert handle.destroyed is False


async def test_keep_alive_leaves_the_sandbox_running(fake_msb, tmp_path):
    tools = Sandbox(
        [add],
        image="python:3.13",
        path=tmp_path,
        name="persistent",
        keep_alive=True,
    )
    assert await tools[0].acall(a=1, b=2) == 3
    handle = fake_msb.created[-1]["handle"]
    created = fake_msb.created[-1]

    await tools.aclose()

    assert created["ephemeral"] is False
    assert created["detached"] is True
    assert handle.stopped is False
    assert handle.destroyed is False
    assert tools.sandbox is handle


def test_keep_alive_rejects_explicit_ephemeral(tmp_path):
    with pytest.raises(ValueError, match="keep_alive=True requires ephemeral=False"):
        Sandbox([add], path=tmp_path, keep_alive=True, ephemeral=True)


async def test_handle_is_exposed_and_created_lazily(fake_msb, tmp_path):
    tools = Sandbox([add], image="python:3.13", path=tmp_path)
    assert tools.sandbox is None

    handle = await tools.ensure_sandbox()
    assert tools.sandbox is handle
    assert await tools.ensure_sandbox() is handle
    assert len(fake_msb.created) == 1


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


async def test_supplied_handle_is_never_stopped(tmp_path):
    handle = FakeSandbox(tmp_path)
    tools = Sandbox([add], sandbox=handle, path=tmp_path)

    await tools.aclose()
    tools.close()
    if tools._close_task is not None:
        await tools._close_task

    assert handle.destroyed is False


def test_sync_close_stops_owned_sandbox(fake_msb, tmp_path):
    tools = Sandbox([add], image="python:3.13", path=tmp_path)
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


async def test_toolbox_search_mode_calls_through_sandbox(tmp_path):
    handle = FakeSandbox(tmp_path)
    catalog = Toolbox([add], sandbox=handle, path=tmp_path, mode="search")
    tools = {tool.name: tool for tool in catalog}

    assert await tools["call_tool"].acall(name="add", arguments={"a": 2, "b": 5}) == 7


def test_toolbox_wraps_a_sandbox_catalog(tmp_path):
    handle = FakeSandbox(tmp_path)
    inner = Sandbox([add], sandbox=handle, path=tmp_path)
    catalog = Toolbox([inner])

    assert [tool.name for tool in catalog] == ["add"]
    assert catalog[0](a=1, b=2) == 3


def test_constructor_accepts_one_image_source(tmp_path):
    dockerfile = _dockerfile(tmp_path)
    handle = FakeSandbox(tmp_path)

    with pytest.raises(TypeError, match="live microsandbox"):
        Sandbox([add], sandbox="python:3.13", path=tmp_path)
    with pytest.raises(ValueError, match="either image= or sandbox="):
        Sandbox([add], image="python:3.13", sandbox=handle, path=tmp_path)
    with pytest.raises(ValueError, match="dockerfile=/build= or sandbox="):
        Sandbox([add], dockerfile=dockerfile, sandbox=handle, path=tmp_path)
    with pytest.raises(ValueError, match="registry= applies"):
        Sandbox([add], sandbox=handle, registry=Registry(), path=tmp_path)
    with pytest.raises(ValueError, match="either image= or dockerfile="):
        Sandbox([add], image="python:3.13", dockerfile=dockerfile, path=tmp_path)
    with pytest.raises(ValueError, match="either dockerfile= or build="):
        Sandbox(
            [add],
            dockerfile=dockerfile,
            build=Build(dockerfile=dockerfile),
            path=tmp_path,
        )


def test_image_rejects_a_live_handle(fake_msb, monkeypatch, tmp_path):
    import microsandbox

    monkeypatch.setattr(microsandbox, "Sandbox", FakeSandbox)
    with pytest.raises(
        TypeError, match="pass a live microsandbox.Sandbox with sandbox="
    ):
        Sandbox([add], image=FakeSandbox(tmp_path), path=tmp_path)


def test_config_objects_are_type_checked(tmp_path):
    with pytest.raises(TypeError, match="provisioning="):
        Sandbox([add], path=tmp_path, provisioning=cast(Any, {}))
    with pytest.raises(TypeError, match="registry="):
        Sandbox([add], path=tmp_path, registry=cast(Any, {}))
    with pytest.raises(TypeError, match="build="):
        Sandbox([add], path=tmp_path, build=cast(Any, {}))


def test_toolbox_forwards_image_and_path(fake_msb, tmp_path):
    catalog = Toolbox([add], image="python:3.13", path=tmp_path)

    assert catalog[0](a=2, b=2) == 4
    assert fake_msb.created[-1]["image"] == "python:3.13"


def test_provisioning_defaults_come_from_the_config_object(fake_msb, tmp_path):
    tools = Sandbox(
        [add],
        image="python:3.13",
        path=tmp_path,
        provisioning=Provisioning(install_package=False, packages="pandas"),
    )

    assert tools[0](a=1, b=2) == 3
    assert tools._install_package is False
    assert tools._packages == ("pandas",)
    assert fake_msb.created[-1]["ephemeral"] is True


def host_echo(value: str) -> str:
    """Echo a string on the host."""
    return f"host:{value}"


async def host_add(a: int, b: int) -> int:
    """Add two integers on the host."""
    return a + b


def test_host_tools_skip_the_microvm(fake_msb, tmp_path):
    tools = Sandbox(
        [host_echo], image="python:3.13", path=tmp_path, host_tools=["host_echo"]
    )

    assert tools.host_tools == {"host_echo"}
    assert tools[0](value="x") == "host:x"
    assert fake_msb.created == []
    assert tools.sandbox is None


async def test_async_host_tool_is_awaited(tmp_path):
    tools = Sandbox(
        [host_add],
        sandbox=FakeSandbox(tmp_path),
        path=tmp_path,
        host_tools=["host_add"],
    )

    assert await tools[0].acall(a=2, b=3) == 5


def lazy_echo(value: str) -> Any:
    """Return an awaitable without being a coroutine function."""

    async def inner() -> str:
        return f"lazy:{value}"

    return inner()


@pytest.mark.asyncio
async def test_async_host_tool_function_is_awaited(tmp_path):
    handle = FakeSandbox(tmp_path)
    tools = Sandbox(
        [dspy.Tool(host_add)],
        sandbox=handle,
        path=tmp_path,
        host_tools=["host_add"],
    )

    assert await tools[0].acall(a=2, b=3) == 5
    assert handle.execs == []


@pytest.mark.asyncio
async def test_host_tool_returning_awaitable_is_awaited(tmp_path):
    handle = FakeSandbox(tmp_path)
    tools = Sandbox(
        [dspy.Tool(lazy_echo)],
        sandbox=handle,
        path=tmp_path,
        host_tools=["lazy_echo"],
    )

    assert await tools[0].acall(value="x") == "lazy:x"
    assert handle.execs == []


async def test_host_tools_runs_named_tools_on_the_host(tmp_path):
    handle = FakeSandbox(tmp_path)
    tools = Sandbox([add], sandbox=handle, path=tmp_path, host_tools=["add"])

    assert await tools[0].acall(a=2, b=3) == 5
    assert tools.host_tools == {"add"}
    assert handle.detached == []
    assert handle.execs == []


def test_host_tools_rejects_unknown_names(tmp_path):
    with pytest.raises(ValueError, match="host_tools= names unknown tools: missing"):
        Sandbox(
            [add],
            sandbox=FakeSandbox(tmp_path),
            path=tmp_path,
            host_tools=["missing"],
        )


async def test_host_tools_are_not_registered_in_the_guest(tmp_path):
    handle = FakeSandbox(tmp_path)
    tools = Sandbox(
        [add, host_echo],
        sandbox=handle,
        path=tmp_path,
        host_tools=["host_echo"],
        provisioning=Provisioning(
            install_package=False,
            install_dependencies=False,
            install_system_dependencies=False,
        ),
    )

    await tools.prepare()

    assert tools._sent_tools == {"add"}


async def test_all_host_tools_skip_registration(tmp_path):
    handle = FakeSandbox(tmp_path)
    tools = Sandbox(
        [add],
        sandbox=handle,
        path=tmp_path,
        host_tools=["add"],
        provisioning=Provisioning(
            install_package=False,
            install_dependencies=False,
            install_system_dependencies=False,
        ),
    )

    await tools.prepare()

    assert tools._sent_tools == set()


def test_fluent_sandbox_preserves_host_approval(tmp_path):
    with (
        Toolbox([add], mode="code")
        .with_approval("add")
        .with_sandbox(sandbox=FakeSandbox(tmp_path)) as box
    ):
        assert (
            box[2](name="add", arguments={"a": 1, "b": 3})["error"]["code"]
            == "APPROVAL_REQUIRED"
        )
        box.with_approval("add", lambda *_: True)
        assert box[2](name="add", arguments={"a": 1, "b": 3}) == 4
        with pytest.raises(ValueError, match="already sandboxed"):
            box.with_sandbox()
