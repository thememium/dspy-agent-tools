"""Tests for the sandbox network setting."""

from __future__ import annotations

import pytest

from dspy_agent_tools import Sandbox
from dspy_agent_tools.sandbox import SandboxError

from .helpers import FakeNetwork, FakeNetworkProfile, FakeSandbox, add


def test_default_blocks_tool_network_but_still_provisions(fake_msb, tmp_path):
    tools = Sandbox([add], sandbox="python:3.13", path=tmp_path)

    assert tools[0](a=1, b=2) == 3

    created = fake_msb.created[-1]
    assert "network" not in created
    assert created["handle"].detached[0]["env"] == {
        "DSPY_AGENT_TOOLS_SANDBOX": "1",
        "DSPY_AGENT_TOOLS_ISOLATE_NETWORK": "1",
    }


def test_true_allows_public_internet(fake_msb, tmp_path):
    tools = Sandbox([add], sandbox="python:3.13", path=tmp_path, network=True)

    assert tools[0](a=1, b=2) == 3

    created = fake_msb.created[-1]
    assert created["network"] == FakeNetwork(
        "profiles", (FakeNetworkProfile.PUBLIC,)
    )
    assert created["handle"].detached[0]["env"] == {
        "DSPY_AGENT_TOOLS_SANDBOX": "1"
    }


def test_named_profiles_and_lists(fake_msb, tmp_path):
    tools = Sandbox(
        [add],
        sandbox="python:3.13",
        path=tmp_path,
        network=["public", "private"],
    )

    assert tools[0](a=1, b=2) == 3

    created = fake_msb.created[-1]
    assert created["network"] == FakeNetwork(
        "profiles", (FakeNetworkProfile.PUBLIC, FakeNetworkProfile.PRIVATE)
    )
    assert "DSPY_AGENT_TOOLS_ISOLATE_NETWORK" not in created["handle"].detached[0][
        "env"
    ]


def test_none_and_all_policies(fake_msb, tmp_path):
    for value, expected in (("none", FakeNetwork("none")), ("all", FakeNetwork("all"))):
        tools = Sandbox(
            [add], sandbox="python:3.13", path=tmp_path, network=value
        )
        assert tools[0](a=1, b=2) == 3
        assert fake_msb.created[-1]["network"] == expected


def test_native_network_is_passed_through(fake_msb, tmp_path):
    policy = FakeNetwork("custom")
    tools = Sandbox([add], sandbox="python:3.13", path=tmp_path, network=policy)

    assert tools[0](a=1, b=2) == 3
    assert fake_msb.created[-1]["network"] is policy


def test_live_handle_rejects_network_override(tmp_path):
    handle = FakeSandbox(tmp_path)

    with pytest.raises(ValueError, match="network can only be applied"):
        Sandbox([add], sandbox=handle, path=tmp_path, network=True)


def test_network_is_reserved_in_sandbox_options(tmp_path):
    with pytest.raises(ValueError, match="Pass 'network'"):
        Sandbox(
            [add],
            sandbox="python:3.13",
            path=tmp_path,
            sandbox_options={"network": None},
        )


def test_invalid_network_values_are_rejected(tmp_path):
    with pytest.raises(TypeError, match="Sandbox network"):
        Sandbox([add], sandbox="python:3.13", path=tmp_path, network=object())[0](
            a=1, b=2
        )

    with pytest.raises(ValueError, match="network profile"):
        Sandbox([add], sandbox="python:3.13", path=tmp_path, network="loopback")[
            0
        ](a=1, b=2)


def test_isolation_probe_failure_is_actionable(tmp_path):
    handle = FakeSandbox(tmp_path, network_probe_exit=1)
    tools = Sandbox([add], sandbox=handle, path=tmp_path)

    with pytest.raises(SandboxError, match="Pass network=True"):
        tools[0](a=1, b=2)
