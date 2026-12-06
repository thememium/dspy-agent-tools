"""Tests for the microsandbox tool wrapper.

A fake sandbox executes the guest bootstrap locally, so the serialization
protocol, path rewriting, mounting, and cleanup are exercised end to end
without installing microsandbox.
"""

from __future__ import annotations

import asyncio
import base64
import json
import os
import subprocess
import sys
import types
from pathlib import Path
from types import SimpleNamespace
from typing import Any, ClassVar, cast

import cloudpickle
import pytest

from dspy_agent_tools import Sandbox, Toolbox
from dspy_agent_tools.sandbox import Mount, SandboxError, SandboxToolError
from dspy_agent_tools.sandbox.sandbox import (
    _docker_registry_auth,
    _exact_pin,
    _pin_requirement,
    _registry_host,
)

cloudpickle.register_pickle_by_value(sys.modules[__name__])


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


_FAKES: list[FakeSandbox] = []


@pytest.fixture(autouse=True)
def cleanup_fake_sandboxes():
    yield
    while _FAKES:
        _FAKES.pop().kill()


class FakeFs:
    def __init__(
        self,
        root: Path,
        *,
        fail_remove: bool = False,
        drop_response: bool = False,
        corrupt_response: bool = False,
        write_error: bool = False,
    ) -> None:
        self.root = root
        self.disk = root / "fs"
        self.disk.mkdir(parents=True, exist_ok=True)
        self.fail_remove = fail_remove
        self.drop_response = drop_response
        self.corrupt_response = corrupt_response
        self.write_error = write_error

    def _local(self, path: str) -> Path:
        return self.disk / path.lstrip("/")

    def paths(self) -> set[str]:
        return {
            "/" + str(path.relative_to(self.disk))
            for path in self.disk.rglob("*")
            if path.is_file()
        }

    async def write(self, path: str, data: bytes) -> None:
        if self.write_error and ".request.pkl" in path:
            raise RuntimeError("write failed")
        local = self._local(path)
        local.parent.mkdir(parents=True, exist_ok=True)
        local.write_bytes(data)

    async def read(self, path: str) -> bytes:
        if self.drop_response and path.endswith(".response.pkl"):
            raise FileNotFoundError(path)
        data = self._local(path).read_bytes()
        if self.corrupt_response and path.endswith(".response.pkl"):
            return b"not a pickle"
        return data

    async def remove(self, path: str) -> None:
        if self.fail_remove:
            raise RuntimeError("remove failed")
        self._local(path).unlink()

    async def mkdir(self, path: str) -> None:
        self._local(path).mkdir(parents=True, exist_ok=True)

    async def rename(self, src: str, dst: str) -> None:
        self._local(src).replace(self._local(dst))

    async def exists(self, path: str) -> bool:
        return self._local(path).exists()


class FakeJob:
    def __init__(
        self,
        process: subprocess.Popen,
        stderr_path: Path,
        *,
        inspect_error: bool = False,
        logs_error: bool = False,
    ) -> None:
        self.process = process
        self.stderr_path = stderr_path
        self.inspect_error = inspect_error
        self.logs_error = logs_error

    async def inspect(self) -> SimpleNamespace:
        if self.inspect_error:
            raise RuntimeError("inspect failed")
        state = "running" if self.process.poll() is None else "exited"
        return SimpleNamespace(state=state)

    async def logs(self, *, tail: int | None = None) -> list[SimpleNamespace]:
        if self.logs_error:
            raise RuntimeError("logs failed")
        data = self.stderr_path.read_bytes() if self.stderr_path.exists() else b""
        return [SimpleNamespace(data=data[-4000:])]


class FakeSandbox:
    def __init__(
        self,
        root: Path,
        *,
        fail_remove: bool = False,
        drop_response: bool = False,
        corrupt_response: bool = False,
        exec_error: Exception | None = None,
        detached_error: Exception | None = None,
        worker_start: bool = True,
        worker_stops: bool = False,
        reject_register: bool = False,
        inspect_error: bool = False,
        logs_error: bool = False,
        write_error: bool = False,
        python_version: tuple[int, int] = (3, 13),
        pip_exit: int = 0,
        pip_exits: list[int] | None = None,
        pip_no_module: bool = False,
        ensurepip_exit: int = 0,
        shell_exit: int = 0,
        shell_exits: list[int] | None = None,
        probe_error_for: str | None = None,
        probe_exit_for: str | None = None,
        probe_stdout: str | None = None,
        metadata_exit: int = 1,
    ) -> None:
        self.fs = FakeFs(
            root,
            fail_remove=fail_remove,
            drop_response=drop_response,
            corrupt_response=corrupt_response,
            write_error=write_error,
        )
        self.root = root
        self.execs: list[dict] = []
        self.detached: list[dict] = []
        self.shells: list[dict] = []
        self.pip_calls: list[list[str]] = []
        self.metadata_calls: list[list[str]] = []
        self.events: list[tuple] = []
        self.stopped = False
        self.destroyed = False
        self.exec_error = exec_error
        self.detached_error = detached_error
        self.worker_start = worker_start
        self.worker_stops = worker_stops
        self.reject_register = reject_register
        self.inspect_error = inspect_error
        self.logs_error = logs_error
        self.python_version = python_version
        self.pip_exit = pip_exit
        self.pip_exits = pip_exits
        self.pip_no_module = pip_no_module
        self.ensurepip_exit = ensurepip_exit
        self.shell_exit = shell_exit
        self.shell_exits = shell_exits
        self.probe_error_for = probe_error_for
        self.probe_exit_for = probe_exit_for
        self.probe_stdout = probe_stdout
        self.metadata_exit = metadata_exit
        self.process: subprocess.Popen | None = None
        self.job: FakeJob | None = None
        self._stderr_handle = None
        _FAKES.append(self)

    async def exec(
        self,
        cmd: str,
        args: list[str] | None = None,
        *,
        cwd: str | None = None,
        timeout: float | None = None,
        env: dict[str, str] | None = None,
    ) -> SimpleNamespace:
        assert args is not None
        self.execs.append(
            {"cmd": cmd, "args": args, "cwd": cwd, "timeout": timeout, "env": env}
        )
        self.events.append(("exec", cmd, tuple(args)))
        if args[0] == "-c" and "sys.version_info" in args[1]:
            if self.probe_error_for == cmd:
                raise RuntimeError("missing interpreter")
            if self.probe_exit_for == cmd:
                return SimpleNamespace(stdout_text="", stderr_text="", exit_code=127)
            if self.probe_stdout is not None:
                return SimpleNamespace(
                    stdout_text=self.probe_stdout, stderr_text="", exit_code=0
                )
            major, minor = self.python_version
            return SimpleNamespace(
                stdout_text=f"{major}.{minor}\n", stderr_text="", exit_code=0
            )
        if args[0] == "-c" and "importlib.metadata" in args[1]:
            self.metadata_calls.append(list(args))
            return SimpleNamespace(
                stdout_text="", stderr_text="", exit_code=self.metadata_exit
            )
        if len(args) >= 2 and args[0] == "-m" and args[1] in {"pip", "ensurepip"}:
            self.pip_calls.append(list(args))
            if args[1] == "ensurepip":
                return SimpleNamespace(
                    stdout_text="", stderr_text="", exit_code=self.ensurepip_exit
                )
            attempts = sum(1 for call in self.pip_calls if call[1] == "pip")
            if self.pip_exits:
                exit_code = self.pip_exits[min(attempts - 1, len(self.pip_exits) - 1)]
            else:
                exit_code = self.pip_exit
            stderr = ""
            if exit_code != 0:
                stderr = "No module named pip" if self.pip_no_module else "pip failed"
            return SimpleNamespace(
                stdout_text="installed", stderr_text=stderr, exit_code=exit_code
            )
        if self.exec_error is not None:
            raise self.exec_error
        return SimpleNamespace(stdout_text="", stderr_text="", exit_code=0)

    async def exec_detached(
        self,
        cmd: str,
        args: list[str] | None = None,
        *,
        cwd: str | None = None,
        timeout: float | None = None,
        env: dict[str, str] | None = None,
    ) -> FakeJob:
        assert args is not None
        self.detached.append(
            {"cmd": cmd, "args": args, "cwd": cwd, "timeout": timeout, "env": env}
        )
        self.events.append(("detached", cmd, tuple(args)))
        if self.detached_error is not None:
            raise self.detached_error
        script = args[1]
        if self.reject_register:
            script = script.replace(
                'payload = {"ok": True, "value": value}',
                'payload = {"ok": False, "error": "rejected"}',
            )
        mapped = [
            str(self.fs._local(value)) if value.startswith("/") else value
            for value in args[2:]
        ]
        stderr_path = self.root / "worker.err"
        if not self.worker_start:
            stderr_path.write_bytes(b"worker crashed")
            self.process = subprocess.Popen(  # noqa: ASYNC220
                [sys.executable, "-c", "pass"],
                cwd=self.root,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            self.process.wait(timeout=5)
            self.job = FakeJob(
                self.process,
                stderr_path,
                inspect_error=self.inspect_error,
                logs_error=self.logs_error,
            )
            return self.job
        if self.worker_stops:
            stderr_path.write_bytes(b"worker died")
            script = (
                "import sys,time; open(sys.argv[1] + '/.ready', 'wb').close(); "
                "time.sleep(0.1)"
            )
        self._stderr_handle = stderr_path.open("wb")
        self.process = subprocess.Popen(  # noqa: ASYNC220
            [sys.executable, "-c", script, *mapped],
            cwd=self.root,
            stdout=subprocess.DEVNULL,
            stderr=self._stderr_handle,
            env={**os.environ, **(env or {})},
        )
        self.job = FakeJob(
            self.process,
            stderr_path,
            inspect_error=self.inspect_error,
            logs_error=self.logs_error,
        )
        return self.job

    async def shell(
        self,
        script: str,
        *,
        cwd: str | None = None,
        timeout: float | None = None,
    ) -> SimpleNamespace:
        self.shells.append({"script": script, "cwd": cwd, "timeout": timeout})
        self.events.append(("shell", script))
        index = len(self.shells) - 1
        if self.shell_exits:
            exit_code = self.shell_exits[min(index, len(self.shell_exits) - 1)]
        else:
            exit_code = self.shell_exit
        return SimpleNamespace(
            stdout_text="", stderr_text="shell failed", exit_code=exit_code
        )

    def kill(self) -> None:
        if self.process is not None and self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait(timeout=5)
        if self._stderr_handle is not None:
            self._stderr_handle.close()
            self._stderr_handle = None

    async def stop(self) -> None:
        self.stopped = True

    async def destroy(self) -> None:
        self.kill()
        self.destroyed = True
        self.stopped = True


class FakeVolume:
    def __init__(self, host: str, readonly: bool) -> None:
        self.host = host
        self.readonly = readonly

    @classmethod
    def bind(cls, host: str, readonly: bool = False) -> FakeVolume:
        return cls(host, readonly)


class FakeImage:
    cached: ClassVar[set[str]] = set()
    loaded: ClassVar[list[dict]] = []
    load_error: ClassVar[bool] = False

    @classmethod
    async def get(cls, reference: str):
        if reference not in cls.cached:
            raise RuntimeError("not cached")
        return reference

    @classmethod
    async def load(cls, input_path: str, *, tag: str | None = None):
        if cls.load_error:
            raise RuntimeError("load failed")
        cls.loaded.append(
            {"path": input_path, "tag": tag, "data": Path(input_path).read_bytes()}
        )
        if tag:
            cls.cached.add(tag)
        return [tag]


class FakeRegistryAuth:
    def __init__(self, username: str, password: str) -> None:
        self.username = username
        self.password = password

    @classmethod
    def basic(cls, username: str, password: str) -> FakeRegistryAuth:
        return cls(username, password)


class FakeMicrosandbox:
    created: ClassVar[list[dict]] = []

    @classmethod
    async def create(cls, name: str, **kwargs) -> FakeSandbox:
        handle = FakeSandbox(Path(kwargs.pop("root")))
        cls.created.append({"name": name, **kwargs, "handle": handle})
        return handle


@pytest.fixture
def fake_msb(monkeypatch, tmp_path):
    FakeMicrosandbox.created = []
    FakeImage.cached = set()
    FakeImage.loaded = []
    FakeImage.load_error = False
    module = types.ModuleType("microsandbox")
    fake_module = cast(Any, module)
    fake_module.Sandbox = FakeMicrosandbox
    fake_module.Volume = FakeVolume
    fake_module.Image = FakeImage
    fake_module.RegistryAuth = FakeRegistryAuth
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
    assert handle.detached[0]["args"][-2:] == [
        tools._cloudpickle_path,
        tools._package_path,
    ]
    assert handle.detached[0]["env"] == {"DSPY_AGENT_TOOLS_SANDBOX": "1"}
    paths = handle.fs.paths()
    assert tools._cloudpickle_path in paths
    assert tools._package_path in paths
    assert handle.fs._local(tools._cloudpickle_path).read_bytes().startswith(b"PK")
    assert handle.fs._local(tools._package_path).read_bytes().startswith(b"PK")
    assert not any(path.endswith(".pkl") for path in paths)
    assert any(call[1] == "pip" for call in handle.pip_calls)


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


def test_missing_response_times_out(tmp_path):
    handle = FakeSandbox(tmp_path, drop_response=True)
    tools = Sandbox([add], sandbox=handle, path=tmp_path, timeout=1)

    with pytest.raises(SandboxError, match="timed out"):
        tools[0](a=1, b=2)


def test_worker_start_failure_wraps_in_sandbox_error(tmp_path):
    handle = FakeSandbox(tmp_path, detached_error=RuntimeError("no runtime"))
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


def test_ephemeral_can_be_disabled(fake_msb, tmp_path):
    tools = Sandbox([add], sandbox="python:3.13", path=tmp_path, ephemeral=False)
    assert tools[0](a=1, b=2) == 3
    assert fake_msb.created[-1]["ephemeral"] is False


def test_sync_close_stops_owned_sandbox(fake_msb, tmp_path):
    tools = Sandbox([add], sandbox="python:3.13", path=tmp_path)
    assert tools[0](a=1, b=2) == 3
    handle = fake_msb.created[-1]["handle"]

    tools.close()
    assert handle.destroyed is True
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
        assert handle.destroyed is True

    asyncio.run(scenario())


def test_async_context_manager_stops_owned_sandbox(fake_msb, tmp_path):
    async def scenario() -> None:
        async with Sandbox([add], sandbox="python:3.13", path=tmp_path) as tools:
            assert await tools[0].acall(a=2, b=2) == 4
        handle = fake_msb.created[-1]["handle"]
        assert handle.destroyed is True

    asyncio.run(scenario())


def test_supplied_handle_is_never_stopped(tmp_path):
    handle = FakeSandbox(tmp_path)
    tools = Sandbox([add], sandbox=handle, path=tmp_path)

    asyncio.run(tools.aclose())
    tools.close()

    assert handle.destroyed is False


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
    with pytest.raises(ValueError, match="Pass 'ephemeral'"):
        Sandbox(
            [add],
            sandbox="python:3.13",
            path=tmp_path,
            sandbox_options={"ephemeral": True},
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
    assert fake_msb.created[-1]["image"] == "mirror.gcr.io/library/python:3.13-slim"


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


def package_origin() -> str:
    """Report where the guest imported dspy_agent_tools from."""
    import dspy_agent_tools

    return dspy_agent_tools.__file__


def test_setup_commands_run_before_pip(tmp_path):
    handle = FakeSandbox(tmp_path)
    tools = Sandbox(
        [add],
        sandbox=handle,
        path=tmp_path,
        setup=["apt-get update", "apt-get install -y ripgrep"],
    )

    assert tools[0](a=1, b=2) == 3
    assert [shell["script"] for shell in handle.shells] == [
        "apt-get update",
        "apt-get install -y ripgrep",
    ]
    kinds = [event[0] for event in handle.events]
    assert kinds.index("shell") < kinds.index("exec")


def test_setup_failure_raises(tmp_path):
    handle = FakeSandbox(tmp_path, shell_exit=1)
    tools = Sandbox([add], sandbox=handle, path=tmp_path, setup=["false"])

    with pytest.raises(SandboxError, match="setup command failed"):
        tools[0](a=1, b=2)


def test_python_version_mismatch_raises(tmp_path):
    handle = FakeSandbox(tmp_path, python_version=(3, 12))
    tools = Sandbox([add], sandbox=handle, path=tmp_path)

    with pytest.raises(SandboxError, match="needs Python 3.13"):
        tools[0](a=1, b=2)


def test_python_mismatch_can_be_allowed(tmp_path):
    handle = FakeSandbox(tmp_path, python_version=(3, 12))
    tools = Sandbox([add], sandbox=handle, path=tmp_path, allow_python_mismatch=True)

    assert tools[0](a=1, b=2) == 3


def test_explicit_python_interpreter(tmp_path):
    handle = FakeSandbox(tmp_path)
    tools = Sandbox([add], sandbox=handle, path=tmp_path, python="custom-python")

    assert tools[0](a=1, b=2) == 3
    assert handle.execs[-1]["cmd"] == "custom-python"


def test_python_probe_failures_fall_through(tmp_path):
    missing = FakeSandbox(tmp_path, probe_error_for="python3.13")
    assert Sandbox([add], sandbox=missing, path=tmp_path)[0](a=1, b=2) == 3

    nonzero = FakeSandbox(tmp_path, probe_exit_for="python3.13")
    assert Sandbox([add], sandbox=nonzero, path=tmp_path)[0](a=1, b=2) == 3

    garbage = FakeSandbox(tmp_path, probe_stdout="not-a-version\n")
    with pytest.raises(SandboxError, match="no Python interpreter found"):
        Sandbox([add], sandbox=garbage, path=tmp_path)[0](a=1, b=2)

    absent = FakeSandbox(tmp_path, probe_error_for="only-python")
    tools = Sandbox([add], sandbox=absent, path=tmp_path, python="only-python")
    with pytest.raises(SandboxError, match="no Python interpreter found"):
        tools[0](a=1, b=2)


def test_requirements_include_core_and_inferred_extras(tmp_path):
    def pretend_mcp_tool() -> str:
        """Pretend to be an MCP tool."""
        return "mcp"

    pretend_mcp_tool.__module__ = "dspy_agent_tools.mcp.tools"
    handle = FakeSandbox(tmp_path)
    tools = Sandbox([pretend_mcp_tool], sandbox=handle, path=tmp_path)

    assert "mcp" in tools._extras
    tools[0]()
    install = handle.pip_calls[0]
    assert any(requirement.startswith("rgapi==") for requirement in install)
    assert any(requirement.startswith("mcp==") for requirement in install)


def test_user_packages_are_installed(tmp_path):
    handle = FakeSandbox(tmp_path)
    tools = Sandbox([add], sandbox=handle, path=tmp_path, packages=["pandas"])

    tools[0](a=1, b=2)
    assert "pandas" in handle.pip_calls[0]


def test_ensurepip_retry(tmp_path):
    handle = FakeSandbox(tmp_path, pip_exits=[1, 0], pip_no_module=True)
    tools = Sandbox([add], sandbox=handle, path=tmp_path)

    assert tools[0](a=1, b=2) == 3
    assert any(call[1] == "ensurepip" for call in handle.pip_calls)
    assert sum(1 for call in handle.pip_calls if call[1] == "pip") == 2


def test_pip_failure_raises(tmp_path):
    handle = FakeSandbox(tmp_path, pip_exits=[1])
    tools = Sandbox([add], sandbox=handle, path=tmp_path)

    with pytest.raises(SandboxError, match="Installing guest packages failed"):
        tools[0](a=1, b=2)


def test_ensurepip_failure_raises(tmp_path):
    handle = FakeSandbox(tmp_path, pip_exits=[1], pip_no_module=True, ensurepip_exit=1)
    tools = Sandbox([add], sandbox=handle, path=tmp_path)

    with pytest.raises(SandboxError, match="Installing guest packages failed"):
        tools[0](a=1, b=2)


def test_provisioning_can_be_disabled(tmp_path):
    handle = FakeSandbox(tmp_path)
    tools = Sandbox(
        [add],
        sandbox=handle,
        path=tmp_path,
        install_package=False,
        install_dependencies=False,
    )

    assert tools[0](a=1, b=2) == 3
    assert handle.pip_calls == []
    paths = handle.fs.paths()
    assert tools._cloudpickle_path in paths
    assert tools._package_path not in paths


def test_pin_requirement_falls_back_when_not_installed():
    assert (
        _pin_requirement("definitely-not-installed>=1") == "definitely-not-installed>=1"
    )
    assert _pin_requirement("==broken") == "==broken"


def test_exact_pin_only_accepts_plain_equality():
    assert _exact_pin("pandas==2.2.3") == ("pandas", "2.2.3")
    assert _exact_pin("pandas==2.2.3; python_version > '3'") == ("pandas", "2.2.3")
    assert _exact_pin("pandas>=2") is None
    assert _exact_pin("pandas==2.*") is None
    assert _exact_pin("==broken") is None


def test_satisfied_requirements_skip_pip(tmp_path):
    handle = FakeSandbox(tmp_path, metadata_exit=0)
    tools = Sandbox([add], sandbox=handle, path=tmp_path)

    assert tools[0](a=1, b=2) == 3
    assert handle.pip_calls == []
    assert handle.metadata_calls
    assert any("rgapi==" in spec for spec in handle.metadata_calls[-1])


def test_prepare_provisions_without_a_tool_call(tmp_path):
    handle = FakeSandbox(tmp_path)
    tools = Sandbox([add], sandbox=handle, path=tmp_path)

    asyncio.run(tools.prepare())
    asyncio.run(tools.prepare())

    assert tools._prepared is True
    assert len(handle.detached) == 1
    assert handle.execs  # Python resolution happened


def test_guest_imports_uploaded_package(tmp_path):
    handle = FakeSandbox(tmp_path)
    tools = Sandbox([package_origin], sandbox=handle, path=tmp_path)

    origin = tools[0]()

    assert ".zip/dspy_agent_tools/__init__.py" in origin


def _family_tool(module: str):
    def tool() -> str:
        """Family marker."""
        return "ok"

    tool.__module__ = module
    return tool


def test_bash_family_installs_system_packages(tmp_path):
    handle = FakeSandbox(tmp_path)
    tools = Sandbox(
        [_family_tool("dspy_agent_tools.bash.exec")],
        sandbox=handle,
        path=tmp_path,
    )

    tools[0]()
    install = handle.shells[0]["script"]
    assert "apt-get install" in install
    assert "apk add" in install
    assert "ripgrep" in install
    assert "fd-find" in install
    # A guest that already has every package skips the package manager.
    assert "dpkg-query" in install
    assert "install ok installed" in install
    assert "apk info -e" in install
    assert "rpm -q" in install


def test_browser_family_installs_chromium_and_ffmpeg(tmp_path):
    handle = FakeSandbox(tmp_path)
    tools = Sandbox(
        [_family_tool("dspy_agent_tools.browser.tools")],
        sandbox=handle,
        path=tmp_path,
    )

    tools[0]()
    scripts = [shell["script"] for shell in handle.shells]
    assert "chromium" in scripts[0]
    assert "ffmpeg" in scripts[0]
    assert any("google-chrome" in script for script in scripts)
    requirements = handle.pip_calls[0]
    assert any(item.startswith("pydoll-python==") for item in requirements)
    assert any(item.startswith("imageio-ffmpeg") for item in requirements)
    assert "browser" in tools._extras


def test_system_packages_can_be_disabled(tmp_path):
    handle = FakeSandbox(tmp_path)
    tools = Sandbox(
        [_family_tool("dspy_agent_tools.bash.exec")],
        sandbox=handle,
        path=tmp_path,
        install_system_dependencies=False,
    )

    tools[0]()
    assert handle.shells == []


def test_explicit_system_packages_always_install(tmp_path):
    handle = FakeSandbox(tmp_path)
    tools = Sandbox(
        [add],
        sandbox=handle,
        path=tmp_path,
        install_system_dependencies=False,
        system_packages=["git"],
    )

    tools[0](a=1, b=2)
    assert "git" in handle.shells[0]["script"]


def test_browser_falls_back_to_playwright(tmp_path):
    handle = FakeSandbox(tmp_path, shell_exits=[0, 1, 0, 0])
    tools = Sandbox(
        [_family_tool("dspy_agent_tools.browser.tools")],
        sandbox=handle,
        path=tmp_path,
    )

    assert tools[0]() == "ok"
    scripts = [shell["script"] for shell in handle.shells]
    assert any(
        "playwright install --with-deps chromium" in script for script in scripts
    )
    assert any(call[1] == "pip" and "playwright" in call for call in handle.pip_calls)


def test_browser_install_failure_raises(tmp_path):
    handle = FakeSandbox(tmp_path, shell_exits=[0, 1, 1])
    tools = Sandbox(
        [_family_tool("dspy_agent_tools.browser.tools")],
        sandbox=handle,
        path=tmp_path,
    )

    with pytest.raises(SandboxError, match="Could not install Chrome"):
        tools[0]()


def test_browser_playwright_link_failure_raises(tmp_path):
    handle = FakeSandbox(tmp_path, shell_exits=[0, 1, 0, 1])
    tools = Sandbox(
        [_family_tool("dspy_agent_tools.browser.tools")],
        sandbox=handle,
        path=tmp_path,
    )

    with pytest.raises(SandboxError, match="Could not link"):
        tools[0]()


def test_system_package_install_failure_raises(tmp_path):
    handle = FakeSandbox(tmp_path, shell_exits=[1])
    tools = Sandbox(
        [_family_tool("dspy_agent_tools.bash.exec")],
        sandbox=handle,
        path=tmp_path,
    )

    with pytest.raises(SandboxError, match="Installing guest system packages failed"):
        tools[0]()


def test_worker_ready_timeout(monkeypatch, tmp_path):
    import dspy_agent_tools.sandbox.worker as worker_module

    monkeypatch.setattr(worker_module, "_WORKER_READY_TIMEOUT", 0.2)
    handle = FakeSandbox(tmp_path, worker_start=False)
    tools = Sandbox([add], sandbox=handle, path=tmp_path)

    with pytest.raises(SandboxError, match="did not start"):
        tools[0](a=1, b=2)


def test_worker_exit_is_reported(tmp_path):
    handle = FakeSandbox(tmp_path, worker_stops=True)
    tools = Sandbox([add], sandbox=handle, path=tmp_path)

    with pytest.raises(SandboxError, match="worker stopped while running add"):
        tools[0](a=1, b=2)


def test_worker_exit_without_logs(tmp_path):
    handle = FakeSandbox(tmp_path, worker_stops=True, logs_error=True)
    tools = Sandbox([add], sandbox=handle, path=tmp_path)

    with pytest.raises(SandboxError, match="worker stopped while running add"):
        tools[0](a=1, b=2)


def test_inspect_failure_falls_back_to_timeout(tmp_path):
    handle = FakeSandbox(tmp_path, drop_response=True, inspect_error=True)
    tools = Sandbox([add], sandbox=handle, path=tmp_path, timeout=0.3)

    with pytest.raises(SandboxError, match="timed out"):
        tools[0](a=1, b=2)


def test_request_write_failure_wraps(tmp_path):
    handle = FakeSandbox(tmp_path, write_error=True)
    tools = Sandbox([add], sandbox=handle, path=tmp_path)

    with pytest.raises(SandboxError, match="failed in the sandbox: write failed"):
        tools[0](a=1, b=2)


def _dockerfile(tmp_path: Path) -> Path:
    path = tmp_path / "Dockerfile"
    path.write_text("FROM python:3.13-slim\n")
    return path


def _docker_runner(calls):
    def run(argv, **kwargs):
        calls.append(list(argv))
        if "save" in argv:
            archive = Path(argv[argv.index("-o") + 1])
            archive.write_bytes(b"docker-archive")
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    return run


def test_dockerfile_builds_and_loads_the_image(fake_msb, monkeypatch, tmp_path):
    import dspy_agent_tools.sandbox.images as sandbox_module

    calls: list[list[str]] = []
    monkeypatch.setattr(sandbox_module.shutil, "which", lambda _: "/usr/bin/docker")
    monkeypatch.setattr(sandbox_module.subprocess, "run", _docker_runner(calls))
    context = tmp_path / "context"
    context.mkdir()

    tools = Sandbox(
        [add],
        dockerfile=_dockerfile(tmp_path),
        build_context=context,
        build_args={"TOKEN": "x"},
        build_target="base",
        build_platform="linux/arm64",
        build_no_cache=True,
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


def test_dockerfile_requires_docker(monkeypatch, tmp_path):
    import dspy_agent_tools.sandbox.images as sandbox_module

    monkeypatch.setattr(sandbox_module.shutil, "which", lambda _: None)
    tools = Sandbox([add], dockerfile=_dockerfile(tmp_path), path=tmp_path)

    with pytest.raises(SandboxError, match="requires the Docker CLI"):
        tools[0](a=1, b=2)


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


def test_dockerfile_conflicts_with_sandbox(fake_msb, tmp_path):
    with pytest.raises(ValueError, match="either dockerfile= or sandbox="):
        Sandbox(
            [add],
            sandbox="python:3.13",
            dockerfile=_dockerfile(tmp_path),
            path=tmp_path,
        )


def test_dockerfile_validation(tmp_path):
    with pytest.raises(ValueError, match="Dockerfile does not exist"):
        Sandbox([add], dockerfile=tmp_path / "missing", path=tmp_path)
    with pytest.raises(ValueError, match="build context is not a directory"):
        Sandbox(
            [add],
            dockerfile=_dockerfile(tmp_path),
            build_context=tmp_path / "missing",
            path=tmp_path,
        )


def test_registry_host_detection():
    assert _registry_host("python:3.13") == "docker.io"
    assert _registry_host("library/python:3.13") == "docker.io"
    assert _registry_host("123456789.dkr.ecr.us-east-1.amazonaws.com/app:1") == (
        "123456789.dkr.ecr.us-east-1.amazonaws.com"
    )
    assert _registry_host("us-docker.pkg.dev/project/repo:1") == "us-docker.pkg.dev"
    assert _registry_host("localhost:5000/app:1") == "localhost:5000"


def test_registry_auth_from_docker_auths(fake_msb, monkeypatch, tmp_path):
    config = tmp_path / "docker"
    config.mkdir()
    encoded = base64.b64encode(b"user:secret").decode()
    (config / "config.json").write_text(
        json.dumps({"auths": {"registry.example.com": {"auth": encoded}}})
    )
    monkeypatch.setenv("DOCKER_CONFIG", str(config))
    tools = Sandbox(
        [add],
        sandbox="registry.example.com/app:1",
        path=tmp_path,
    )

    assert tools[0](a=1, b=2) == 3
    auth = fake_msb.created[-1]["registry_auth"]
    assert isinstance(auth, FakeRegistryAuth)
    assert (auth.username, auth.password) == ("user", "secret")


def test_registry_auth_from_credential_helper(fake_msb, monkeypatch, tmp_path):
    import dspy_agent_tools.sandbox.registry as sandbox_module

    config = tmp_path / "docker"
    config.mkdir()
    (config / "config.json").write_text(
        json.dumps({"credHelpers": {"registry.example.com": "test"}})
    )
    monkeypatch.setenv("DOCKER_CONFIG", str(config))
    monkeypatch.setattr(
        sandbox_module.subprocess,
        "run",
        lambda *args, **kwargs: SimpleNamespace(
            returncode=0, stdout='{"Username": "helper", "Secret": "token"}'
        ),
    )
    tools = Sandbox([add], sandbox="registry.example.com/app:1", path=tmp_path)

    assert tools[0](a=1, b=2) == 3
    auth = fake_msb.created[-1]["registry_auth"]
    assert (auth.username, auth.password) == ("helper", "token")


def test_registry_auth_falls_back_when_helper_fails(fake_msb, monkeypatch, tmp_path):
    import dspy_agent_tools.sandbox.registry as sandbox_module

    config = tmp_path / "docker"
    config.mkdir()
    encoded = base64.b64encode(b"user:secret").decode()
    (config / "config.json").write_text(
        json.dumps(
            {
                "credsStore": "test",
                "auths": {"registry.example.com": {"auth": encoded}},
            }
        )
    )
    monkeypatch.setenv("DOCKER_CONFIG", str(config))
    monkeypatch.setattr(
        sandbox_module.subprocess,
        "run",
        lambda *args, **kwargs: SimpleNamespace(returncode=1, stdout=""),
    )
    tools = Sandbox([add], sandbox="registry.example.com/app:1", path=tmp_path)

    assert tools[0](a=1, b=2) == 3
    auth = fake_msb.created[-1]["registry_auth"]
    assert (auth.username, auth.password) == ("user", "secret")


def test_registry_helper_exception_is_ignored(fake_msb, monkeypatch, tmp_path):
    import dspy_agent_tools.sandbox.registry as sandbox_module

    config = tmp_path / "docker"
    config.mkdir()
    (config / "config.json").write_text(json.dumps({"credsStore": "test"}))
    monkeypatch.setenv("DOCKER_CONFIG", str(config))

    def explode(*args, **kwargs):
        raise OSError("no helper")

    monkeypatch.setattr(sandbox_module.subprocess, "run", explode)
    tools = Sandbox([add], sandbox="registry.example.com/app:1", path=tmp_path)

    assert tools[0](a=1, b=2) == 3
    assert "registry_auth" not in fake_msb.created[-1]


def test_registry_auth_explicit_forms(fake_msb, tmp_path):
    tools = Sandbox(
        [add],
        sandbox="registry.example.com/app:1",
        registry_auth=("user", "secret"),
        path=tmp_path,
    )
    assert tools[0](a=1, b=2) == 3
    auth = fake_msb.created[-1]["registry_auth"]
    assert (auth.username, auth.password) == ("user", "secret")

    mapping = Sandbox(
        [add],
        sandbox="registry.example.com/app:1",
        registry_auth={"username": "mapped", "password": "pw"},
        path=tmp_path,
    )
    assert mapping[0](a=1, b=2) == 3
    auth = fake_msb.created[-1]["registry_auth"]
    assert (auth.username, auth.password) == ("mapped", "pw")


def test_registry_auth_auto_for_docker_hub(fake_msb, monkeypatch, tmp_path):
    config = tmp_path / "docker"
    config.mkdir()
    encoded = base64.b64encode(b"hub:token").decode()
    (config / "config.json").write_text(
        json.dumps({"auths": {"https://index.docker.io/v1/": {"auth": encoded}}})
    )
    monkeypatch.setenv("DOCKER_CONFIG", str(config))
    tools = Sandbox(
        [add],
        sandbox="python:3.13",
        registry_auth="auto",
        path=tmp_path,
    )

    assert tools[0](a=1, b=2) == 3
    auth = fake_msb.created[-1]["registry_auth"]
    assert (auth.username, auth.password) == ("hub", "token")


def test_registry_options_are_forwarded(fake_msb, tmp_path):
    tools = Sandbox(
        [add],
        sandbox="registry.example.com/app:1",
        registry_auth=("user", "secret"),
        registry_insecure=True,
        registry_ca_certs=[b"cert"],
        path=tmp_path,
    )
    assert tools[0](a=1, b=2) == 3
    created = fake_msb.created[-1]
    assert created["registry_insecure"] is True
    assert created["registry_ca_certs"] == [b"cert"]


def test_registry_config_missing_or_invalid(monkeypatch, tmp_path):
    monkeypatch.setenv("DOCKER_CONFIG", str(tmp_path / "missing"))
    assert _docker_registry_auth("registry.example.com/app:1") is None

    config = tmp_path / "docker"
    config.mkdir()
    (config / "config.json").write_text("not json")
    monkeypatch.setenv("DOCKER_CONFIG", str(config))
    assert _docker_registry_auth("registry.example.com/app:1") is None


def test_registry_invalid_auth_entry(monkeypatch, tmp_path):
    config = tmp_path / "docker"
    config.mkdir()
    (config / "config.json").write_text(
        json.dumps({"auths": {"registry.example.com": {"auth": "!!!"}}})
    )
    monkeypatch.setenv("DOCKER_CONFIG", str(config))
    assert _docker_registry_auth("registry.example.com/app:1") is None


def test_image_load_failure_raises(fake_msb, monkeypatch, tmp_path):
    import dspy_agent_tools.sandbox.images as sandbox_module

    monkeypatch.setattr(sandbox_module.shutil, "which", lambda _: "/usr/bin/docker")
    monkeypatch.setattr(sandbox_module.subprocess, "run", _docker_runner([]))
    FakeImage.load_error = True
    tools = Sandbox([add], dockerfile=_dockerfile(tmp_path), path=tmp_path)

    with pytest.raises(SandboxError, match="Could not import the built image"):
        tools[0](a=1, b=2)


def test_registry_auth_object_is_passed_through(fake_msb, tmp_path):
    auth = FakeRegistryAuth("direct", "value")
    tools = Sandbox(
        [add],
        sandbox="registry.example.com/app:1",
        registry_auth=auth,
        path=tmp_path,
    )

    assert tools[0](a=1, b=2) == 3
    assert fake_msb.created[-1]["registry_auth"] is auth


def test_registry_helper_invalid_json(fake_msb, monkeypatch, tmp_path):
    import dspy_agent_tools.sandbox.registry as sandbox_module

    config = tmp_path / "docker"
    config.mkdir()
    (config / "config.json").write_text(json.dumps({"credsStore": "test"}))
    monkeypatch.setenv("DOCKER_CONFIG", str(config))
    monkeypatch.setattr(
        sandbox_module.subprocess,
        "run",
        lambda *args, **kwargs: SimpleNamespace(returncode=0, stdout="not-json"),
    )
    tools = Sandbox([add], sandbox="registry.example.com/app:1", path=tmp_path)

    assert tools[0](a=1, b=2) == 3
    assert "registry_auth" not in fake_msb.created[-1]


def test_registry_auth_invalid_utf8(monkeypatch, tmp_path):
    config = tmp_path / "docker"
    config.mkdir()
    encoded = base64.b64encode(b"\xff\xfe").decode()
    (config / "config.json").write_text(
        json.dumps({"auths": {"registry.example.com": {"auth": encoded}}})
    )
    monkeypatch.setenv("DOCKER_CONFIG", str(config))
    assert _docker_registry_auth("registry.example.com/app:1") is None


def test_empty_catalog_skips_registration(fake_msb, tmp_path):
    tools = Sandbox(
        [],
        path=tmp_path,
        install_package=False,
        install_dependencies=False,
        install_system_dependencies=False,
    )

    async def scenario() -> None:
        handle = await tools._ensure_handle()
        await tools._prepare(handle)

    asyncio.run(scenario())
    assert tools._sent_tools == set()


def test_rejected_registration_falls_back(tmp_path):
    handle = FakeSandbox(tmp_path, reject_register=True)
    tools = Sandbox(
        [add],
        sandbox=handle,
        path=tmp_path,
        install_package=False,
        install_dependencies=False,
        install_system_dependencies=False,
    )

    async def scenario() -> None:
        handle = await tools._ensure_handle()
        await tools._prepare(handle)

    asyncio.run(scenario())
    assert tools._sent_tools == set()
