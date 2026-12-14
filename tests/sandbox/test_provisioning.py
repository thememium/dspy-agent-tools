"""Tests for guest provisioning and dependency installation."""

from __future__ import annotations

import pytest

from dspy_agent_tools import Sandbox
from dspy_agent_tools.sandbox import Provisioning, SandboxError

from .helpers import (
    FakeSandbox,
    _family_tool,
    add,
)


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


def test_ensurepip_failure_raises(tmp_path):
    handle = FakeSandbox(tmp_path, pip_exits=[1], pip_no_module=True, ensurepip_exit=1)
    tools = Sandbox([add], sandbox=handle, path=tmp_path)

    with pytest.raises(SandboxError, match="Installing guest packages failed"):
        tools[0](a=1, b=2)


def test_ensurepip_retry(tmp_path):
    handle = FakeSandbox(tmp_path, pip_exits=[1, 0], pip_no_module=True)
    tools = Sandbox([add], sandbox=handle, path=tmp_path)

    assert tools[0](a=1, b=2) == 3
    assert any(call[1] == "ensurepip" for call in handle.pip_calls)
    assert sum(1 for call in handle.pip_calls if call[1] == "pip") == 2


def test_explicit_python_interpreter(tmp_path):
    handle = FakeSandbox(tmp_path)
    tools = Sandbox(
        [add],
        sandbox=handle,
        path=tmp_path,
        provisioning=Provisioning(python="custom-python"),
    )

    assert tools[0](a=1, b=2) == 3
    assert handle.execs[-1]["cmd"] == "custom-python"


def test_explicit_system_packages_always_install(tmp_path):
    handle = FakeSandbox(tmp_path)
    tools = Sandbox(
        [add],
        sandbox=handle,
        path=tmp_path,
        provisioning=Provisioning(
            install_system_dependencies=False, system_packages=["git"]
        ),
    )

    tools[0](a=1, b=2)
    assert "git" in handle.shells[0]["script"]


def test_pip_failure_raises(tmp_path):
    handle = FakeSandbox(tmp_path, pip_exits=[1])
    tools = Sandbox([add], sandbox=handle, path=tmp_path)

    with pytest.raises(SandboxError, match="Installing guest packages failed"):
        tools[0](a=1, b=2)


def test_provisioning_can_be_disabled(tmp_path):
    handle = FakeSandbox(tmp_path)
    tools = Sandbox(
        [add],
        sandbox=handle,
        path=tmp_path,
        provisioning=Provisioning(install_package=False, install_dependencies=False),
    )

    assert tools[0](a=1, b=2) == 3
    assert handle.pip_calls == []
    paths = handle.fs.paths()
    assert tools._cloudpickle_path in paths
    assert tools._package_path not in paths


def test_python_mismatch_can_be_allowed(tmp_path):
    handle = FakeSandbox(tmp_path, python_version=(3, 12))
    tools = Sandbox(
        [add],
        sandbox=handle,
        path=tmp_path,
        provisioning=Provisioning(allow_python_mismatch=True),
    )

    assert tools[0](a=1, b=2) == 3


def test_python_probe_failures_fall_through(tmp_path):
    missing = FakeSandbox(tmp_path, probe_error_for="python3.13")
    assert Sandbox([add], sandbox=missing, path=tmp_path)[0](a=1, b=2) == 3

    nonzero = FakeSandbox(tmp_path, probe_exit_for="python3.13")
    assert Sandbox([add], sandbox=nonzero, path=tmp_path)[0](a=1, b=2) == 3

    garbage = FakeSandbox(tmp_path, probe_stdout="not-a-version\n")
    with pytest.raises(SandboxError, match="no Python interpreter found"):
        Sandbox([add], sandbox=garbage, path=tmp_path)[0](a=1, b=2)

    absent = FakeSandbox(tmp_path, probe_error_for="only-python")
    tools = Sandbox(
        [add],
        sandbox=absent,
        path=tmp_path,
        provisioning=Provisioning(python="only-python"),
    )
    with pytest.raises(SandboxError, match="no Python interpreter found"):
        tools[0](a=1, b=2)


def test_python_version_mismatch_raises(tmp_path):
    handle = FakeSandbox(tmp_path, python_version=(3, 12))
    tools = Sandbox([add], sandbox=handle, path=tmp_path)

    with pytest.raises(SandboxError, match="needs Python 3.13"):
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


def test_satisfied_requirements_skip_pip(tmp_path):
    handle = FakeSandbox(tmp_path, metadata_exit=0)
    tools = Sandbox([add], sandbox=handle, path=tmp_path)

    assert tools[0](a=1, b=2) == 3
    assert handle.pip_calls == []
    assert handle.metadata_calls
    assert any("rgapi==" in spec for spec in handle.metadata_calls[-1])


def test_setup_commands_run_before_pip(tmp_path):
    handle = FakeSandbox(tmp_path)
    tools = Sandbox(
        [add],
        sandbox=handle,
        path=tmp_path,
        provisioning=Provisioning(
            setup=["apt-get update", "apt-get install -y ripgrep"]
        ),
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
    tools = Sandbox(
        [add], sandbox=handle, path=tmp_path, provisioning=Provisioning(setup=["false"])
    )

    with pytest.raises(SandboxError, match="setup command failed"):
        tools[0](a=1, b=2)


def test_system_package_install_failure_raises(tmp_path):
    handle = FakeSandbox(tmp_path, shell_exits=[1])
    tools = Sandbox(
        [_family_tool("dspy_agent_tools.bash.exec")],
        sandbox=handle,
        path=tmp_path,
    )

    with pytest.raises(SandboxError, match="Installing guest system packages failed"):
        tools[0]()


def test_system_packages_can_be_disabled(tmp_path):
    handle = FakeSandbox(tmp_path)
    tools = Sandbox(
        [_family_tool("dspy_agent_tools.bash.exec")],
        sandbox=handle,
        path=tmp_path,
        provisioning=Provisioning(install_system_dependencies=False),
    )

    tools[0]()
    assert handle.shells == []


def test_user_packages_are_installed(tmp_path):
    handle = FakeSandbox(tmp_path)
    tools = Sandbox(
        [add],
        sandbox=handle,
        path=tmp_path,
        provisioning=Provisioning(packages=["pandas"]),
    )

    tools[0](a=1, b=2)
    assert "pandas" in handle.pip_calls[0]
