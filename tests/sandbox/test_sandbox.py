"""Tests for the microsandbox tool wrapper.

A fake sandbox executes the guest bootstrap locally, so the serialization
protocol, path rewriting, mounting, and cleanup are exercised end to end
without installing microsandbox.
"""

from __future__ import annotations

import asyncio
import subprocess
import sys
import types
from pathlib import Path
from types import SimpleNamespace
from typing import Any, ClassVar, cast

import pytest

from dspy_agent_tools import Sandbox, Toolbox
from dspy_agent_tools.sandbox import Mount, SandboxError, SandboxToolError


def add(a: int, b: int) -> int:
    """Add two integers."""
    return a + b


async def greet(name: str = "world") -> str:
    """Greet someone."""
    return f"hello {name}"


def echo(value: str) -> str:
    """Echo a string."""
    return value


def explode() -> None:
    """Raise an error."""
    raise ValueError("kaboom")


def not_serializable():
    """Return a value pickle cannot serialize."""
    import threading

    return threading.Lock()


def cloudpickle_origin() -> str:
    """Report where the guest imported cloudpickle from."""
    import cloudpickle

    return cloudpickle.__file__


class FakeFs:
    def __init__(self, root: Path, *, fail_remove: bool = False) -> None:
        self.files: dict[str, bytes] = {}
        self.root = root
        self.fail_remove = fail_remove

    async def write(self, path: str, data: bytes) -> None:
        self.files[path] = data

    async def read(self, path: str) -> bytes:
        return self.files[path]

    async def remove(self, path: str) -> None:
        if self.fail_remove:
            raise RuntimeError("remove failed")
        del self.files[path]


class FakeSandbox:
    def __init__(
        self,
        root: Path,
        *,
        fail_remove: bool = False,
        drop_response: bool = False,
        corrupt_response: bool = False,
        exec_error: Exception | None = None,
    ) -> None:
        self.fs = FakeFs(root, fail_remove=fail_remove)
        self.root = root
        self.execs: list[dict] = []
        self.stopped = False
        self.drop_response = drop_response
        self.corrupt_response = corrupt_response
        self.exec_error = exec_error

    async def exec(
        self,
        cmd: str,
        args: list[str] | None = None,
        *,
        cwd: str | None = None,
        timeout: float | None = None,
    ) -> SimpleNamespace:
        assert args is not None
        self.execs.append({"cmd": cmd, "args": args, "cwd": cwd, "timeout": timeout})
        if self.exec_error is not None:
            raise self.exec_error
        response_path = args[-2]
        local: dict[str, Path] = {}
        for guest, data in self.fs.files.items():
            target = self.root / f"file-{Path(guest).name}"
            target.write_bytes(data)
            local[guest] = target
        local.setdefault(response_path, self.root / f"file-{Path(response_path).name}")
        guest_args = [
            str(local[value]) if value in local else value for value in args[2:]
        ]
        proc = subprocess.run(  # noqa: ASYNC221
            [sys.executable, "-c", args[1], *guest_args],
            capture_output=True,
            text=True,
            check=False,
        )
        response = local[response_path]
        if response.exists() and not self.drop_response:
            self.fs.files[response_path] = (
                b"not a pickle" if self.corrupt_response else response.read_bytes()
            )
        return SimpleNamespace(
            stdout_text=proc.stdout,
            stderr_text=proc.stderr,
            exit_code=proc.returncode,
        )

    async def stop(self) -> None:
        self.stopped = True


class FakeVolume:
    def __init__(self, host: str, readonly: bool) -> None:
        self.host = host
        self.readonly = readonly

    @classmethod
    def bind(cls, host: str, readonly: bool = False) -> FakeVolume:
        return cls(host, readonly)


class FakeMicrosandbox:
    created: ClassVar[list[dict]] = []
    removed: ClassVar[list[str]] = []

    @classmethod
    async def create(cls, name: str, **kwargs) -> FakeSandbox:
        handle = FakeSandbox(Path(kwargs.pop("root")))
        cls.created.append({"name": name, **kwargs, "handle": handle})
        return handle

    @classmethod
    async def remove(cls, name: str) -> None:
        cls.removed.append(name)


@pytest.fixture
def fake_msb(monkeypatch, tmp_path):
    FakeMicrosandbox.created = []
    FakeMicrosandbox.removed = []
    module = types.ModuleType("microsandbox")
    fake_module = cast(Any, module)
    fake_module.Sandbox = FakeMicrosandbox
    fake_module.Volume = FakeVolume
    monkeypatch.setitem(sys.modules, "microsandbox", module)

    original_create = FakeMicrosandbox.create.__func__

    async def create(cls, name: str, **kwargs) -> FakeSandbox:
        kwargs["root"] = tmp_path
        return await original_create(cls, name, **kwargs)

    monkeypatch.setattr(FakeMicrosandbox, "create", classmethod(create))
    return FakeMicrosandbox


def test_sync_call_runs_in_sandbox(tmp_path):
    handle = FakeSandbox(tmp_path)
    tools = Sandbox([add], sandbox=handle, path=tmp_path)

    assert [tool.name for tool in tools] == ["add"]
    assert tools[0](a=2, b=3) == 5
    assert handle.execs[0]["cmd"] == "python3"
    assert handle.execs[0]["cwd"] == "/workspace"
    assert handle.execs[0]["args"][-1] == tools._cloudpickle_path
    assert set(handle.fs.files) == {tools._cloudpickle_path}
    assert handle.fs.files[tools._cloudpickle_path].startswith(b"PK")


def test_guest_imports_uploaded_cloudpickle(tmp_path):
    handle = FakeSandbox(tmp_path)
    tools = Sandbox([cloudpickle_origin], sandbox=handle, path=tmp_path)

    origin = tools[0]()

    assert ".zip/cloudpickle/__init__.py" in origin


def test_async_call_runs_in_sandbox(tmp_path):
    handle = FakeSandbox(tmp_path)
    tools = Sandbox([greet], sandbox=handle, path=tmp_path)

    assert asyncio.run(tools[0].acall(name="ada")) == "hello ada"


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


def test_tool_errors_carry_remote_traceback(tmp_path):
    handle = FakeSandbox(tmp_path)
    tools = Sandbox([explode], sandbox=handle, path=tmp_path)

    with pytest.raises(SandboxToolError) as caught:
        tools[0]()

    assert caught.value.tool == "explode"
    assert "ValueError: kaboom" in caught.value.error
    assert "Traceback" in caught.value.remote_traceback
    assert "explode failed in the sandbox" in str(caught.value)


def test_result_that_cannot_serialize_is_a_tool_error(tmp_path):
    handle = FakeSandbox(tmp_path)
    tools = Sandbox([not_serializable], sandbox=handle, path=tmp_path)

    with pytest.raises(SandboxToolError, match="not serializable"):
        tools[0]()


def test_unreadable_response_is_a_sandbox_error(tmp_path):
    handle = FakeSandbox(tmp_path, corrupt_response=True)
    tools = Sandbox([add], sandbox=handle, path=tmp_path)

    with pytest.raises(SandboxError, match="unreadable result"):
        tools[0](a=1, b=2)


def test_missing_response_reports_guest_output(tmp_path):
    handle = FakeSandbox(tmp_path, drop_response=True)
    tools = Sandbox([add], sandbox=handle, path=tmp_path)

    with pytest.raises(SandboxError, match="failed in the sandbox"):
        tools[0](a=1, b=2)


def test_exec_failure_wraps_in_sandbox_error(tmp_path):
    handle = FakeSandbox(tmp_path, exec_error=RuntimeError("no runtime"))
    tools = Sandbox([add], sandbox=handle, path=tmp_path)

    with pytest.raises(SandboxError, match="no runtime"):
        tools[0](a=1, b=2)


def test_cleanup_ignores_remove_failures(tmp_path):
    handle = FakeSandbox(tmp_path, fail_remove=True)
    tools = Sandbox([add], sandbox=handle, path=tmp_path)

    assert tools[0](a=1, b=2) == 3


def test_host_serialization_failure(monkeypatch, tmp_path):
    import cloudpickle

    def broken(_value):
        raise TypeError("cannot pack")

    monkeypatch.setattr(cloudpickle, "dumps", broken)
    handle = FakeSandbox(tmp_path)
    tools = Sandbox([add], sandbox=handle, path=tmp_path)

    with pytest.raises(SandboxError, match="could not be serialized"):
        tools[0](a=1, b=2)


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
    volumes = created["volumes"]
    assert set(volumes) == {"/workspace", "/workspace/cache", "/data"}
    assert volumes["/workspace"].host == str(workspace.resolve())
    assert volumes["/workspace"].readonly is False
    assert volumes["/data"].readonly is True
    assert "timeout" not in created

    asyncio.run(tools.aclose())
    assert created["handle"].stopped is True
    assert fake_msb.removed == ["worker"]


def test_sync_close_stops_owned_sandbox(fake_msb, tmp_path):
    tools = Sandbox([add], sandbox="python:3.13", path=tmp_path)
    assert tools[0](a=1, b=2) == 3
    handle = fake_msb.created[-1]["handle"]

    tools.close()
    assert handle.stopped is True
    tools.close()  # second close is a no-op

    assert fake_msb.created[-1]["name"].startswith("dspy-sandbox-")


def test_close_inside_running_loop_schedules_stop(fake_msb, tmp_path):
    async def scenario() -> None:
        tools = Sandbox([add], sandbox="python:3.13", path=tmp_path)
        assert await tools[0].acall(a=1, b=2) == 3
        handle = fake_msb.created[-1]["handle"]
        tools.close()
        assert tools._close_task is not None
        await tools._close_task
        assert handle.stopped is True

    asyncio.run(scenario())


def test_async_context_manager_stops_owned_sandbox(fake_msb, tmp_path):
    async def scenario() -> None:
        async with Sandbox([add], sandbox="python:3.13", path=tmp_path) as tools:
            assert await tools[0].acall(a=2, b=2) == 4
        handle = fake_msb.created[-1]["handle"]
        assert handle.stopped is True

    asyncio.run(scenario())


def test_supplied_handle_is_never_stopped(tmp_path):
    handle = FakeSandbox(tmp_path)
    tools = Sandbox([add], sandbox=handle, path=tmp_path)

    asyncio.run(tools.aclose())
    tools.close()

    assert handle.stopped is False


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
            sandbox="python:3.13",
            path=tmp_path,
            mounts=[(first, "/data"), (second, "/data")],
        )
    with pytest.raises(ValueError, match="must be absolute"):
        Sandbox(
            [add],
            sandbox="python:3.13",
            path=tmp_path,
            mounts=[Mount(str(first), "data")],
        )
    with pytest.raises(TypeError, match="mounts entries"):
        Sandbox([add], sandbox="python:3.13", path=tmp_path, mounts=[(str(first),)])
    with pytest.raises(ValueError, match="not a directory"):
        Sandbox(
            [add], sandbox="python:3.13", path=tmp_path, mounts=[tmp_path / "missing"]
        )


def test_workspace_and_path_validation(tmp_path):
    with pytest.raises(ValueError, match="must be absolute"):
        Sandbox([add], sandbox="python:3.13", path=tmp_path, workspace="workspace")
    with pytest.raises(ValueError, match="not a directory"):
        Sandbox([add], sandbox="python:3.13", path=tmp_path / "missing")
    with pytest.raises(ValueError, match="Pass 'volumes'"):
        Sandbox(
            [add],
            sandbox="python:3.13",
            path=tmp_path,
            sandbox_options={"volumes": {}},
        )


def test_toolbox_wraps_a_sandbox_catalog(tmp_path):
    handle = FakeSandbox(tmp_path)
    inner = Sandbox([add], sandbox=handle, path=tmp_path)
    catalog = Toolbox([inner])

    assert [tool.name for tool in catalog] == ["add"]
    assert catalog[0](a=1, b=2) == 3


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


def test_empty_catalog_still_validates_path(tmp_path):
    tools = Sandbox([], sandbox=FakeSandbox(tmp_path), path=tmp_path)
    assert list(tools) == []


def test_default_image_is_created_lazily(fake_msb, tmp_path):
    tools = Sandbox([add], path=tmp_path)

    assert fake_msb.created == []
    assert tools[0](a=1, b=1) == 2
    assert fake_msb.created[-1]["image"] == "python:3.13"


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


def test_handle_is_exposed_and_created_lazily(fake_msb, tmp_path):
    tools = Sandbox([add], sandbox="python:3.13", path=tmp_path)
    assert tools.sandbox is None

    handle = asyncio.run(tools.ensure_sandbox())
    assert tools.sandbox is handle
    assert asyncio.run(tools.ensure_sandbox()) is handle
    assert len(fake_msb.created) == 1


def test_sync_context_manager(tmp_path):
    handle = FakeSandbox(tmp_path)
    with Sandbox([add], sandbox=handle, path=tmp_path) as tools:
        assert tools[0](a=1, b=2) == 3
    assert handle.stopped is False
