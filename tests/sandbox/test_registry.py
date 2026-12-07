"""Tests for private registry credentials."""

from __future__ import annotations

import base64
import json
from types import SimpleNamespace

from dspy_agent_tools import Registry, Sandbox
from dspy_agent_tools.sandbox.sandbox import (
    _docker_registry_auth,
    _registry_host,
)

from .helpers import (
    FakeRegistryAuth,
    add,
)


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
        image="python:3.13",
        registry=Registry(),
        path=tmp_path,
    )

    assert tools[0](a=1, b=2) == 3
    auth = fake_msb.created[-1]["registry_auth"]
    assert (auth.username, auth.password) == ("hub", "token")


def test_registry_auth_explicit_forms(fake_msb, tmp_path):
    tools = Sandbox(
        [add],
        image="registry.example.com/app:1",
        registry=Registry(auth=("user", "secret")),
        path=tmp_path,
    )
    assert tools[0](a=1, b=2) == 3
    auth = fake_msb.created[-1]["registry_auth"]
    assert (auth.username, auth.password) == ("user", "secret")

    mapping = Sandbox(
        [add],
        image="registry.example.com/app:1",
        registry=Registry(auth={"username": "mapped", "password": "pw"}),
        path=tmp_path,
    )
    assert mapping[0](a=1, b=2) == 3
    auth = fake_msb.created[-1]["registry_auth"]
    assert (auth.username, auth.password) == ("mapped", "pw")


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
    tools = Sandbox([add], image="registry.example.com/app:1", path=tmp_path)

    assert tools[0](a=1, b=2) == 3
    auth = fake_msb.created[-1]["registry_auth"]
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
    tools = Sandbox([add], image="registry.example.com/app:1", path=tmp_path)

    assert tools[0](a=1, b=2) == 3
    auth = fake_msb.created[-1]["registry_auth"]
    assert (auth.username, auth.password) == ("helper", "token")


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
        image="registry.example.com/app:1",
        path=tmp_path,
    )

    assert tools[0](a=1, b=2) == 3
    auth = fake_msb.created[-1]["registry_auth"]
    assert isinstance(auth, FakeRegistryAuth)
    assert (auth.username, auth.password) == ("user", "secret")


def test_registry_auth_invalid_utf8(monkeypatch, tmp_path):
    config = tmp_path / "docker"
    config.mkdir()
    encoded = base64.b64encode(b"\xff\xfe").decode()
    (config / "config.json").write_text(
        json.dumps({"auths": {"registry.example.com": {"auth": encoded}}})
    )
    monkeypatch.setenv("DOCKER_CONFIG", str(config))
    assert _docker_registry_auth("registry.example.com/app:1") is None


def test_registry_auth_skips_discovery_for_non_string_image(fake_msb, tmp_path):
    tools = Sandbox([add], image=object(), path=tmp_path)

    assert tools[0](a=1, b=2) == 3
    assert "registry_auth" not in fake_msb.created[-1]


def test_registry_auth_object_is_passed_through(fake_msb, tmp_path):
    auth = FakeRegistryAuth("direct", "value")
    tools = Sandbox(
        [add],
        image="registry.example.com/app:1",
        registry=Registry(auth=auth),
        path=tmp_path,
    )

    assert tools[0](a=1, b=2) == 3
    assert fake_msb.created[-1]["registry_auth"] is auth


def test_registry_config_missing_or_invalid(monkeypatch, tmp_path):
    monkeypatch.setenv("DOCKER_CONFIG", str(tmp_path / "missing"))
    assert _docker_registry_auth("registry.example.com/app:1") is None

    config = tmp_path / "docker"
    config.mkdir()
    (config / "config.json").write_text("not json")
    monkeypatch.setenv("DOCKER_CONFIG", str(config))
    assert _docker_registry_auth("registry.example.com/app:1") is None


def test_registry_helper_exception_is_ignored(fake_msb, monkeypatch, tmp_path):
    import dspy_agent_tools.sandbox.registry as sandbox_module

    config = tmp_path / "docker"
    config.mkdir()
    (config / "config.json").write_text(json.dumps({"credsStore": "test"}))
    monkeypatch.setenv("DOCKER_CONFIG", str(config))

    def explode(*args, **kwargs):
        raise OSError("no helper")

    monkeypatch.setattr(sandbox_module.subprocess, "run", explode)
    tools = Sandbox([add], image="registry.example.com/app:1", path=tmp_path)

    assert tools[0](a=1, b=2) == 3
    assert "registry_auth" not in fake_msb.created[-1]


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
    tools = Sandbox([add], image="registry.example.com/app:1", path=tmp_path)

    assert tools[0](a=1, b=2) == 3
    assert "registry_auth" not in fake_msb.created[-1]


def test_registry_host_detection():
    assert _registry_host("python:3.13") == "docker.io"
    assert _registry_host("library/python:3.13") == "docker.io"
    assert _registry_host("123456789.dkr.ecr.us-east-1.amazonaws.com/app:1") == (
        "123456789.dkr.ecr.us-east-1.amazonaws.com"
    )
    assert _registry_host("us-docker.pkg.dev/project/repo:1") == "us-docker.pkg.dev"
    assert _registry_host("localhost:5000/app:1") == "localhost:5000"


def test_registry_invalid_auth_entry(monkeypatch, tmp_path):
    config = tmp_path / "docker"
    config.mkdir()
    (config / "config.json").write_text(
        json.dumps({"auths": {"registry.example.com": {"auth": "!!!"}}})
    )
    monkeypatch.setenv("DOCKER_CONFIG", str(config))
    assert _docker_registry_auth("registry.example.com/app:1") is None


def test_registry_options_are_forwarded(fake_msb, tmp_path):
    tools = Sandbox(
        [add],
        image="registry.example.com/app:1",
        registry=Registry(auth=("user", "secret"), insecure=True, ca_certs=b"cert"),
        path=tmp_path,
    )
    assert tools[0](a=1, b=2) == 3
    created = fake_msb.created[-1]
    assert created["registry_insecure"] is True
    assert created["registry_ca_certs"] == [b"cert"]
