"""Tests for the sandbox network setting."""

from __future__ import annotations

import pytest
from microsandbox import Network, NetworkProfile, OutboundProxy, TlsConfig
from microsandbox.types import DnsConfig

from dspy_agent_tools import Sandbox
from dspy_agent_tools.sandbox import SandboxError
from dspy_agent_tools.sandbox.network import _network_option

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
    assert created["network"] == FakeNetwork("profiles", (FakeNetworkProfile.PUBLIC,))
    assert created["handle"].detached[0]["env"] == {"DSPY_AGENT_TOOLS_SANDBOX": "1"}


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
    assert (
        "DSPY_AGENT_TOOLS_ISOLATE_NETWORK" not in created["handle"].detached[0]["env"]
    )


def test_none_and_all_policies(fake_msb, tmp_path):
    for value, expected in (("none", FakeNetwork("none")), ("all", FakeNetwork("all"))):
        tools = Sandbox([add], sandbox="python:3.13", path=tmp_path, network=value)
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
        Sandbox([add], sandbox="python:3.13", path=tmp_path, network="loopback")[0](
            a=1, b=2
        )


def test_isolation_probe_failure_is_actionable(tmp_path):
    handle = FakeSandbox(tmp_path, network_probe_exit=1)
    tools = Sandbox([add], sandbox=handle, path=tmp_path)

    with pytest.raises(SandboxError, match="Pass network=True"):
        tools[0](a=1, b=2)


def test_network_mapping_accepts_dns_tls_proxy_and_policy_fields():
    network, options = _network_option(
        {
            "profile": "public",
            "deny_domains": ["ads.example.com"],
            "dns": {"nameservers": ["1.1.1.1"], "query_timeout_ms": 3000},
            "tls": {"bypass": ["*.example.com"]},
            "proxy": "socks5://127.0.0.1:1080",
            "intercept_tls": True,
        },
        Network,
        NetworkProfile,
    )

    assert isinstance(network, Network)
    assert network.policy is not None
    assert network.deny_domains == ("ads.example.com",)
    assert isinstance(network.dns, DnsConfig)
    assert network.dns.nameservers == ("1.1.1.1",)
    assert network.dns.query_timeout_ms == 3000
    assert isinstance(network.tls, TlsConfig)
    assert network.tls.bypass == ("*.example.com",)
    assert isinstance(options["proxy"], OutboundProxy)
    assert options["proxy"].protocol == "socks5"
    assert options["proxy"].address == "127.0.0.1:1080"
    assert options["intercept_tls"] is True


def test_network_mapping_accepts_instances_and_proxy_credentials():
    dns = DnsConfig(nameservers=("1.0.0.1",))
    tls = TlsConfig(bypass=("pinned.example.com",))
    proxy = OutboundProxy.socks5("127.0.0.1:1080")

    network, options = _network_option(
        {"dns": dns, "tls": tls, "proxy": proxy},
        Network,
        NetworkProfile,
    )

    assert network is not None
    assert network.dns is dns
    assert network.tls is tls
    assert options["proxy"] is proxy

    _, credential_options = _network_option(
        {
            "proxy": {
                "protocol": "socks5",
                "address": "127.0.0.1:1080",
                "username": "sandbox",
                "password_env": "SOCKS5_PASSWORD",
            }
        },
        Network,
        NetworkProfile,
    )
    assert credential_options["proxy"].username == "sandbox"
    assert credential_options["proxy"].password is not None


def test_network_mapping_reaches_create_options(monkeypatch, tmp_path):
    import microsandbox

    created: dict[str, object] = {}

    async def create(name: str, **kwargs: object) -> FakeSandbox:
        created.update(kwargs)
        return FakeSandbox(tmp_path)

    monkeypatch.setattr(microsandbox.Sandbox, "create", staticmethod(create))
    tools = Sandbox(
        [add],
        image="python:3.13",
        path=tmp_path,
        network={
            "profile": "public",
            "proxy": "socks5://127.0.0.1:1080",
            "intercept_tls": True,
        },
    )

    assert tools[0](a=1, b=2) == 3
    assert isinstance(created["network"], Network)
    assert isinstance(created["proxy"], OutboundProxy)
    assert created["proxy"].protocol == "socks5"
    assert created["intercept_tls"] is True


def test_network_mapping_conflicts_with_sandbox_options(monkeypatch, tmp_path):
    import microsandbox

    async def create(name: str, **kwargs: object) -> FakeSandbox:
        return FakeSandbox(tmp_path)

    monkeypatch.setattr(microsandbox.Sandbox, "create", staticmethod(create))
    tools = Sandbox(
        [add],
        image="python:3.13",
        path=tmp_path,
        network={"proxy": "socks5://127.0.0.1:1080"},
        sandbox_options={"proxy": OutboundProxy.socks5("127.0.0.1:1081")},
    )

    with pytest.raises(ValueError, match="not both"):
        tools[0](a=1, b=2)


def test_network_mapping_rejects_unknown_keys():
    with pytest.raises(ValueError, match="Unknown Sandbox network"):
        _network_option({"dnsx": {}}, Network, NetworkProfile)

    with pytest.raises(ValueError, match="Unknown Sandbox network dns"):
        _network_option({"dns": {"nameserver": []}}, Network, NetworkProfile)

    with pytest.raises(ValueError, match="either 'profile'"):
        _network_option(
            {"profile": "public", "policy": "private"},
            Network,
            NetworkProfile,
        )
