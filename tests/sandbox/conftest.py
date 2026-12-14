"""Fixtures for the split sandbox test package."""

from __future__ import annotations

import sys
import types
from typing import Any, cast

import pytest
from microsandbox import Secret, SecretEntry, SecretSubstitution, ViolationAction

from . import helpers
from .helpers import (
    FakeImage,
    FakeMicrosandbox,
    FakeNetwork,
    FakeNetworkProfile,
    FakeRegistryAuth,
    FakeSandbox,
    FakeVolume,
)


@pytest.fixture(autouse=True)
def cleanup_fake_sandboxes():
    yield
    while helpers._FAKES:
        helpers._FAKES.pop().kill()


@pytest.fixture
def fake_msb(monkeypatch, tmp_path):
    FakeMicrosandbox.created = []
    FakeMicrosandbox.existing = {}
    FakeMicrosandbox.reattach_calls = []
    FakeImage.cached = set()
    FakeImage.loaded = []
    FakeImage.load_error = False
    module = types.ModuleType("microsandbox")
    fake_module = cast(Any, module)
    fake_module.Sandbox = FakeMicrosandbox
    fake_module.SandboxNotFoundError = helpers.FakeSandboxNotFoundError
    fake_module.Volume = FakeVolume
    fake_module.Image = FakeImage
    fake_module.RegistryAuth = FakeRegistryAuth
    fake_module.Network = FakeNetwork
    fake_module.NetworkProfile = FakeNetworkProfile
    fake_module.Secret = Secret
    fake_module.SecretEntry = SecretEntry
    fake_module.SecretSubstitution = SecretSubstitution
    fake_module.ViolationAction = ViolationAction
    monkeypatch.setitem(sys.modules, "microsandbox", module)

    original_create = FakeMicrosandbox.create.__func__

    async def create(cls, name: str, **kwargs) -> FakeSandbox:
        kwargs["root"] = tmp_path
        return await original_create(cls, name, **kwargs)

    monkeypatch.setattr(FakeMicrosandbox, "create", classmethod(create))
    return FakeMicrosandbox
