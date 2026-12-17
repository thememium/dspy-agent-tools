"""Tests for the guest worker protocol and call transport."""

from __future__ import annotations

import sys
from pathlib import Path

import cloudpickle
import pytest

from dspy_agent_tools import MCP, Sandbox
from dspy_agent_tools.sandbox import Provisioning, SandboxError, SandboxToolError

from .helpers import (
    FakeSandbox,
    add,
    cloudpickle_origin,
    explode,
    greet,
    not_serializable,
    package_origin,
)


async def test_async_call_runs_in_sandbox(tmp_path):
    handle = FakeSandbox(tmp_path)
    tools = Sandbox([greet], sandbox=handle, path=tmp_path)

    assert await tools[0].acall(name="ada") == "hello ada"


def test_cleanup_ignores_remove_failures(tmp_path):
    handle = FakeSandbox(tmp_path, fail_remove=True)
    tools = Sandbox([add], sandbox=handle, path=tmp_path)

    assert tools[0](a=1, b=2) == 3


async def test_empty_catalog_skips_registration(fake_msb, tmp_path):
    tools = Sandbox(
        [],
        path=tmp_path,
        provisioning=Provisioning(
            install_package=False,
            install_dependencies=False,
            install_system_dependencies=False,
        ),
    )

    handle = await tools._ensure_handle()
    await tools._prepare(handle)
    assert tools._sent_tools == set()


def test_guest_tools_serialize_without_host_package_reference(tmp_path):
    handle = FakeSandbox(tmp_path)
    tools = Sandbox([add], sandbox=handle, path=tmp_path)

    assert tools._originals["add"] is add
    assert b"dspy_agent_tools" not in cloudpickle.dumps(tools._originals["add"])


def test_guest_imports_uploaded_cloudpickle(tmp_path):
    handle = FakeSandbox(tmp_path)
    tools = Sandbox([cloudpickle_origin], sandbox=handle, path=tmp_path)

    origin = tools[0]()

    assert ".zip/cloudpickle/__init__.py" in origin


def test_guest_imports_uploaded_package(tmp_path):
    handle = FakeSandbox(tmp_path)
    tools = Sandbox([package_origin], sandbox=handle, path=tmp_path)

    origin = tools[0]()

    assert ".zip/dspy_agent_tools/__init__.py" in origin


def test_host_serialization_failure(monkeypatch, tmp_path):

    def broken(_value):
        raise TypeError("cannot pack")

    monkeypatch.setattr(cloudpickle, "dumps", broken)
    handle = FakeSandbox(tmp_path)
    tools = Sandbox([add], sandbox=handle, path=tmp_path)

    with pytest.raises(SandboxError, match="could not be serialized"):
        tools[0](a=1, b=2)


def test_inspect_failure_falls_back_to_timeout(tmp_path):
    handle = FakeSandbox(tmp_path, drop_response=True, inspect_error=True)
    tools = Sandbox([add], sandbox=handle, path=tmp_path, timeout=0.3)

    with pytest.raises(SandboxError, match="timed out"):
        tools[0](a=1, b=2)


def test_missing_response_times_out(tmp_path):
    handle = FakeSandbox(tmp_path, drop_response=True)
    tools = Sandbox([add], sandbox=handle, path=tmp_path, timeout=1)

    with pytest.raises(SandboxError, match="timed out"):
        tools[0](a=1, b=2)


async def test_prepare_provisions_without_a_tool_call(tmp_path):
    handle = FakeSandbox(tmp_path)
    tools = Sandbox([add], sandbox=handle, path=tmp_path)

    await tools.prepare()
    await tools.prepare()

    assert tools._prepared is True
    assert len(handle.detached) == 1
    assert handle.execs  # Python resolution happened


async def test_rejected_registration_falls_back(tmp_path):
    handle = FakeSandbox(tmp_path, reject_register=True)
    tools = Sandbox(
        [add],
        sandbox=handle,
        path=tmp_path,
        provisioning=Provisioning(
            install_package=False,
            install_dependencies=False,
            install_system_dependencies=False,
        ),
    )

    handle = await tools._ensure_handle()
    await tools._prepare(handle)
    assert tools._sent_tools == set()


def test_request_write_failure_wraps(tmp_path):
    handle = FakeSandbox(tmp_path, write_error=True)
    tools = Sandbox([add], sandbox=handle, path=tmp_path)

    with pytest.raises(SandboxError, match="failed in the sandbox: write failed"):
        tools[0](a=1, b=2)


def test_result_that_cannot_serialize_is_a_tool_error(tmp_path):
    handle = FakeSandbox(tmp_path)
    tools = Sandbox([not_serializable], sandbox=handle, path=tmp_path)

    with pytest.raises(SandboxToolError, match="not serializable"):
        tools[0]()


def test_sync_call_runs_in_sandbox(tmp_path):
    handle = FakeSandbox(tmp_path)
    tools = Sandbox([add], sandbox=handle, path=tmp_path)

    assert [tool.name for tool in tools] == ["add"]
    assert tools[0](a=2, b=3) == 5
    assert handle.detached[0]["args"][-2:] == [
        tools._cloudpickle_path,
        tools._package_path,
    ]
    assert handle.detached[0]["env"] == {
        "DSPY_AGENT_TOOLS_SANDBOX": "1",
        "DSPY_AGENT_TOOLS_ISOLATE_NETWORK": "1",
    }
    paths = handle.fs.paths()
    assert tools._cloudpickle_path in paths
    assert tools._package_path in paths
    assert handle.fs._local(tools._cloudpickle_path).read_bytes().startswith(b"PK")
    assert handle.fs._local(tools._package_path).read_bytes().startswith(b"PK")
    assert not any(path.endswith(".pkl") for path in paths)
    assert any(call[1] == "pip" for call in handle.pip_calls)


def test_tool_errors_carry_remote_traceback(tmp_path):
    handle = FakeSandbox(tmp_path)
    tools = Sandbox([explode], sandbox=handle, path=tmp_path)

    with pytest.raises(SandboxToolError) as caught:
        tools[0]()

    assert caught.value.tool == "explode"
    assert "ValueError: kaboom" in caught.value.error
    assert "Traceback" in caught.value.remote_traceback
    assert "explode failed in the sandbox" in str(caught.value)


def test_unreadable_response_is_a_sandbox_error(tmp_path):
    handle = FakeSandbox(tmp_path, corrupt_response=True)
    tools = Sandbox([add], sandbox=handle, path=tmp_path)

    with pytest.raises(SandboxError, match="unreadable result"):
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


def test_worker_ready_timeout(monkeypatch, tmp_path):
    import dspy_agent_tools.sandbox.worker as worker_module

    monkeypatch.setattr(worker_module, "_WORKER_READY_TIMEOUT", 0.2)
    handle = FakeSandbox(tmp_path, worker_start=False)
    tools = Sandbox([add], sandbox=handle, path=tmp_path)

    with pytest.raises(SandboxError, match="did not start"):
        tools[0](a=1, b=2)


def test_worker_start_failure_wraps_in_sandbox_error(tmp_path):
    handle = FakeSandbox(tmp_path, detached_error=RuntimeError("no runtime"))
    tools = Sandbox([add], sandbox=handle, path=tmp_path)

    with pytest.raises(SandboxError, match="no runtime"):
        tools[0](a=1, b=2)


def test_mcp_tools_run_inside_the_guest(tmp_path):
    server = Path(__file__).parents[1] / "fixtures" / "mcp_server.py"
    mcp = MCP(command=sys.executable, args=[str(server)])
    handle = FakeSandbox(tmp_path)
    tools = Sandbox(
        mcp,
        sandbox=handle,
        path=tmp_path,
        provisioning=Provisioning(
            python=sys.executable,
            install_package=False,
            install_dependencies=False,
            install_system_dependencies=False,
        ),
    )
    mcp.close()  # discovery only; the guest opens its own session
    try:
        by_name = {tool.name: tool for tool in tools}

        assert by_name["echo"](text="guest") == "guest"
        assert tools.host_tools == frozenset()
        assert tools._extras == {"mcp"}
        assert tools._sent_tools == {"add", "echo"}
    finally:
        tools.close()


def test_cli_tools_run_inside_the_guest(tmp_path):
    from tests.cli.helpers import make

    cli = make(tmp_path)
    handle = FakeSandbox(tmp_path)
    tools = Sandbox(
        cli,
        sandbox=handle,
        path=tmp_path,
        provisioning=Provisioning(
            python=sys.executable,
            install_package=False,
            install_dependencies=False,
            install_system_dependencies=False,
        ),
    )
    try:
        by_name = {tool.name: tool for tool in tools}

        assert by_name["fake_run_command"](command="status").startswith("status ok")
        assert tools._sent_tools == {"fake_run_command", "fake_get_command_help"}
    finally:
        tools.close()
