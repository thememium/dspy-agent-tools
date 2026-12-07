"""Shared fakes and helpers for the sandbox tests."""

from __future__ import annotations

import os
import subprocess
import sys
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from types import SimpleNamespace
from typing import ClassVar

import cloudpickle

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


_FAKES: list[FakeSandbox] = []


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
        network_probe_exit: int = 0,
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
        self.network_probe_exit = network_probe_exit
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
        if args[0] == "-c" and "os.unshare" in args[1]:
            return SimpleNamespace(
                stdout_text="",
                stderr_text="unshare unavailable",
                exit_code=self.network_probe_exit,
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


class FakeNetworkProfile(StrEnum):
    PUBLIC = "public"
    PRIVATE = "private"
    HOST = "host"


@dataclass(frozen=True)
class FakeNetwork:
    kind: str
    profiles: tuple[FakeNetworkProfile, ...] = ()

    @classmethod
    def none(cls) -> FakeNetwork:
        return cls("none")

    @classmethod
    def allow_all(cls) -> FakeNetwork:
        return cls("all")

    @classmethod
    def from_profiles(cls, *profiles: FakeNetworkProfile) -> FakeNetwork:
        return cls("profiles", profiles)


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


def package_origin() -> str:
    """Report where the guest imported dspy_agent_tools from."""
    import dspy_agent_tools

    return dspy_agent_tools.__file__


def _family_tool(module: str):
    def tool() -> str:
        """Family marker."""
        return "ok"

    tool.__module__ = module
    return tool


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


class FakeSandboxNotFoundError(Exception):
    """Raised by the fake when no sandbox has the requested name."""


class FakeMicrosandbox:
    created: ClassVar[list[dict]] = []
    existing: ClassVar[dict[str, FakeSandbox]] = {}
    reattach_calls: ClassVar[list[str]] = []

    @classmethod
    async def create(cls, name: str, **kwargs) -> FakeSandbox:
        handle = FakeSandbox(Path(kwargs.pop("root")))
        cls.created.append({"name": name, **kwargs, "handle": handle})
        return handle

    @classmethod
    async def get_running(cls, name: str) -> FakeSandbox:
        cls.reattach_calls.append(name)
        try:
            return cls.existing[name]
        except KeyError as exc:
            raise FakeSandboxNotFoundError(name) from exc
