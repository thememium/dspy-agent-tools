"""Tests for passing microsandbox secrets through the wrapper."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest
from microsandbox import Secret as NativeSecret
from microsandbox import SecretEntry, SecretSubstitution, ViolationAction

from dspy_agent_tools import Sandbox
from dspy_agent_tools.sandbox import SandboxError, Secret
from dspy_agent_tools.sandbox.secrets import _secrets_option

from .helpers import FakeSandbox, add


def test_secret_reads_host_value_and_forwards_allow(fake_msb, monkeypatch, tmp_path):
    monkeypatch.setenv("GITHUB_TOKEN", "s3cret")
    tools = Sandbox(
        [add],
        image="python:3.13",
        path=tmp_path,
        network=True,
        secrets=[Secret(env="GITHUB_TOKEN", allow=["api.github.com"])],
    )

    asyncio.run(tools.ensure_sandbox())

    (entry,) = fake_msb.created[-1]["secrets"]
    assert isinstance(entry, SecretEntry)
    assert entry.env_var == "GITHUB_TOKEN"
    assert entry.value == "s3cret"
    assert entry.allow == ("api.github.com",)
    assert entry.substitution == SecretSubstitution()


def test_explicit_value_skips_host_environment(fake_msb, monkeypatch, tmp_path):
    monkeypatch.delenv("GITHUB_TOKEN", raising=False)
    tools = Sandbox(
        [add],
        image="python:3.13",
        path=tmp_path,
        secrets=Secret(env="GITHUB_TOKEN", value="inline"),
    )

    asyncio.run(tools.ensure_sandbox())

    entry = fake_msb.created[-1]["secrets"][0]
    assert entry.value == "inline"


def test_mapping_form_accepts_aliases(fake_msb, tmp_path):
    tools = Sandbox(
        [add],
        image="python:3.13",
        path=tmp_path,
        secrets={
            "env_var": "TOKEN",
            "value": "inline",
            "allowed_hosts": ["api.example.com"],
            "passthrough": ["api.anthropic.com"],
        },
    )

    asyncio.run(tools.ensure_sandbox())

    entry = fake_msb.created[-1]["secrets"][0]
    assert entry.env_var == "TOKEN"
    assert entry.allow == ("api.example.com",)
    assert entry.passthrough == ("api.anthropic.com",)


def test_native_secret_entry_passes_through(fake_msb, tmp_path):
    native = NativeSecret.env("TOKEN", value="inline", allow=["api.github.com"])
    tools = Sandbox([add], image="python:3.13", path=tmp_path, secrets=native)

    asyncio.run(tools.ensure_sandbox())

    assert fake_msb.created[-1]["secrets"] == [native]


def test_substitution_and_violation_actions(fake_msb, tmp_path):
    tools = Sandbox(
        [add],
        image="python:3.13",
        path=tmp_path,
        secrets=[
            Secret(
                env="TOKEN",
                value="inline",
                substitution={"header_fields": "authorization", "query": True},
                violation_action="block",
            ),
            Secret(
                env="OTHER",
                value="inline",
                substitution=SecretSubstitution(body=True),
            ),
        ],
        secret_violation_action="block-and-terminate",
    )

    asyncio.run(tools.ensure_sandbox())

    created = fake_msb.created[-1]
    first, second = created["secrets"]
    assert first.substitution == SecretSubstitution(
        header_fields=("authorization",), query=True
    )
    assert first.violation_action is ViolationAction.BLOCK
    assert second.substitution == SecretSubstitution(body=True)
    assert created["secret_violation_action"] is ViolationAction.BLOCK_AND_TERMINATE


def test_missing_host_value_raises_before_create(fake_msb, monkeypatch, tmp_path):
    monkeypatch.delenv("MISSING_TOKEN", raising=False)
    tools = Sandbox(
        [add],
        image="python:3.13",
        path=tmp_path,
        secrets=[Secret(env="MISSING_TOKEN")],
    )

    with pytest.raises(SandboxError, match="MISSING_TOKEN"):
        asyncio.run(tools.ensure_sandbox())

    assert fake_msb.created == []


def test_live_handle_rejects_secrets(tmp_path):
    handle = FakeSandbox(tmp_path)

    with pytest.raises(ValueError, match="secrets"):
        Sandbox(
            [add],
            sandbox=handle,
            secrets=[Secret(env="TOKEN", value="inline")],
        )


def test_secret_violation_action_requires_secrets(tmp_path):
    with pytest.raises(ValueError, match="requires secrets"):
        Sandbox(
            [add],
            image="python:3.13",
            path=tmp_path,
            secret_violation_action="block",
        )


def test_reserved_sandbox_options(tmp_path):
    for key in ("secrets", "secret_violation_action"):
        with pytest.raises(ValueError, match=key):
            Sandbox(
                [add],
                image="python:3.13",
                path=tmp_path,
                sandbox_options={key: []},
            )


@pytest.mark.parametrize(
    "secrets, message",
    [
        ("GITHUB_TOKEN", "not str"),
        ([1], "must be Secret instances"),
        ({"env": "TOKEN", "value": "v", "unknown": True}, "Unknown Sandbox"),
        (
            {"env": "TOKEN", "env_var": "TOKEN", "value": "v"},
            "not both",
        ),
        ({"env": "TOKEN", "value": "v", "substitution": "headers"}, "substitution"),
        (
            {"env": "TOKEN", "value": "v", "substitution": {"unknown": True}},
            "Unknown Sandbox secret substitution",
        ),
        (
            {"env": "TOKEN", "value": "v", "violation_action": "explode"},
            "violation_action",
        ),
        ({"env": "", "value": "v"}, "non-empty"),
    ],
)
def test_invalid_secret_specs(fake_msb, tmp_path, secrets, message):
    with pytest.raises((TypeError, ValueError), match=message):
        tools = Sandbox([add], image="python:3.13", path=tmp_path, secrets=secrets)
        asyncio.run(tools.ensure_sandbox())


def test_duck_typed_non_secret_is_rejected(fake_msb, tmp_path):
    tools = Sandbox(
        [add],
        image="python:3.13",
        path=tmp_path,
        secrets=[SimpleNamespace(env_var="TOKEN", value="inline")],
    )

    with pytest.raises(TypeError, match="must be Secret instances"):
        asyncio.run(tools.ensure_sandbox())


def test_empty_specs_and_action(fake_msb):
    assert _secrets_option((), None) == (None, None)
    assert _secrets_option((), ViolationAction.BLOCK) == (
        None,
        ViolationAction.BLOCK,
    )
