"""Tests for deterministic policy bundle loading."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import pytest

from dspy_agent_tools.policy import (
    PolicyBundle,
    PolicyConfigurationError,
    PolicySchemaError,
)

SCHEMA = "namespace Agent { entity Principal; entity Resource; }"
POLICY = "permit (principal, action, resource);"
OTHER = '@id("other")\n' + POLICY


def write_bundle(root: Path, *, extra: bool = False) -> None:
    root.mkdir(parents=True, exist_ok=True)
    (root / "a.dw").write_text(POLICY)
    (root / "b.dw").write_text(OTHER)
    (root / "schema.cedarschema").write_text(SCHEMA)
    if extra:
        (root / "event.dwschema").write_text("event <A>::response {}")
        (root / "providers.json").write_text("{}")


def test_directory_loads_deterministically(tmp_path: Path):
    write_bundle(tmp_path, extra=True)
    bundle = PolicyBundle.from_directory(tmp_path)

    assert [name for name, _ in bundle.policies] == ["a.dw", "b.dw"]
    assert bundle.policy_schema == SCHEMA
    assert bundle.policy_schema_name == "schema.cedarschema"
    assert bundle.event_schema_name == "event.dwschema"
    assert bundle.policy_source.startswith(POLICY)
    assert bundle.policy_ids == ("other",)
    assert bundle.files == (
        "a.dw",
        "b.dw",
        "schema.cedarschema",
        "event.dwschema",
        "providers.json",
    )
    assert bundle.policy_hash.startswith("sha256:")
    assert bundle.root == tmp_path.resolve()


def test_hash_is_independent_of_directory(tmp_path: Path):
    first = tmp_path / "first"
    second = tmp_path / "second"
    write_bundle(first)
    write_bundle(second)
    assert (
        PolicyBundle.from_directory(first).policy_hash
        == PolicyBundle.from_directory(second).policy_hash
    )


def test_ambiguous_schemas_are_rejected(tmp_path: Path):
    write_bundle(tmp_path)
    (tmp_path / "other.cedarschema").write_text(SCHEMA)
    with pytest.raises(PolicyConfigurationError, match="ambiguous policy schema"):
        PolicyBundle.from_directory(tmp_path)


def test_ambiguous_event_schemas_are_rejected(tmp_path: Path):
    write_bundle(tmp_path)
    (tmp_path / "event1.dwschema").write_text("event <A>::response {}")
    (tmp_path / "event2.dwschema").write_text("event <A>::response {}")
    with pytest.raises(PolicyConfigurationError, match="ambiguous event schema"):
        PolicyBundle.from_directory(tmp_path)


def test_explicit_schema_path_is_relative_to_directory(tmp_path: Path):
    write_bundle(tmp_path)
    (tmp_path / "nested.cedarschema").write_text(SCHEMA)
    bundle = PolicyBundle.from_directory(
        tmp_path,
        policy_schema="nested.cedarschema",
        event_schema=None,
    )
    assert bundle.policy_schema_name == "nested.cedarschema"


def test_missing_schema_is_rejected(tmp_path: Path):
    (tmp_path / "a.dw").write_text(POLICY)
    with pytest.raises(PolicyConfigurationError, match="no .cedarschema"):
        PolicyBundle.from_directory(tmp_path)


def test_empty_directory_is_rejected(tmp_path: Path):
    with pytest.raises(PolicyConfigurationError, match="no .dw policy files"):
        PolicyBundle.from_directory(tmp_path)


def test_missing_directory_is_rejected(tmp_path: Path):
    with pytest.raises(PolicyConfigurationError, match="not found"):
        PolicyBundle.from_directory(tmp_path / "absent")


def test_duplicate_ids_across_files_are_rejected(tmp_path: Path):
    (tmp_path / "a.dw").write_text('@id("dup")\n' + POLICY)
    (tmp_path / "b.dw").write_text('@id("dup")\n' + POLICY)
    (tmp_path / "schema.cedarschema").write_text(SCHEMA)
    with pytest.raises(PolicySchemaError, match="duplicate policy id 'dup'"):
        PolicyBundle.from_directory(tmp_path)


def test_duplicate_ids_in_one_file_are_rejected(tmp_path: Path):
    (tmp_path / "a.dw").write_text('@id("dup")\n' + POLICY + '\n@id("dup")\n' + POLICY)
    (tmp_path / "schema.cedarschema").write_text(SCHEMA)
    with pytest.raises(PolicySchemaError, match="duplicate policy id 'dup'"):
        PolicyBundle.from_directory(tmp_path)


def test_from_files_loads_explicit_order(tmp_path: Path):
    write_bundle(tmp_path)
    bundle = PolicyBundle.from_files(
        tmp_path / "b.dw",
        tmp_path / "a.dw",
        policy_schema=tmp_path / "schema.cedarschema",
    )
    assert [name for name, _ in bundle.policies] == ["a.dw", "b.dw"]
    assert bundle.root == tmp_path.resolve()
    assert bundle.event_schema is None


def test_from_files_requires_unique_basenames(tmp_path: Path):
    first = tmp_path / "one"
    second = tmp_path / "two"
    first.mkdir()
    second.mkdir()
    (first / "policy.dw").write_text(POLICY)
    (second / "policy.dw").write_text(POLICY)
    with pytest.raises(PolicyConfigurationError, match="names must be unique"):
        PolicyBundle.from_files(
            first / "policy.dw",
            second / "policy.dw",
            policy_schema=tmp_path / "missing.cedarschema",
        )


def test_from_files_requires_a_source(tmp_path: Path):
    with pytest.raises(PolicyConfigurationError, match="at least one policy file"):
        PolicyBundle.from_files(policy_schema=tmp_path / "schema.cedarschema")


def test_from_files_rejects_missing_file(tmp_path: Path):
    with pytest.raises(PolicyConfigurationError, match="file not found"):
        PolicyBundle.from_files(
            tmp_path / "absent.dw",
            policy_schema=tmp_path / "schema.cedarschema",
        )


def test_symlinked_policy_is_rejected(tmp_path: Path):
    write_bundle(tmp_path)
    os.symlink(tmp_path / "a.dw", tmp_path / "linked.dw")
    with pytest.raises(PolicyConfigurationError, match="symlink"):
        PolicyBundle.from_directory(tmp_path)


def test_invalid_utf8_is_rejected(tmp_path: Path):
    (tmp_path / "a.dw").write_bytes(b"\xff\xfe")
    (tmp_path / "schema.cedarschema").write_text(SCHEMA)
    with pytest.raises(PolicyConfigurationError, match="not UTF-8"):
        PolicyBundle.from_directory(tmp_path)


def test_manifest_must_match_every_file(tmp_path: Path):
    write_bundle(tmp_path)
    digest = hashlib.sha256((tmp_path / "a.dw").read_bytes()).hexdigest()
    (tmp_path / "manifest.json").write_text(json.dumps({"files": {"a.dw": digest}}))
    with pytest.raises(PolicyConfigurationError, match="does not cover"):
        PolicyBundle.from_directory(tmp_path)


def test_valid_manifest_is_loaded(tmp_path: Path):
    write_bundle(tmp_path)
    files = {
        path.name: hashlib.sha256(path.read_bytes()).hexdigest()
        for path in tmp_path.iterdir()
    }
    (tmp_path / "manifest.json").write_text(json.dumps({"files": files}))
    bundle = PolicyBundle.from_directory(tmp_path, require_manifest=True)
    assert dict(bundle.manifest) == files


def test_manifest_hash_mismatch_is_rejected(tmp_path: Path):
    write_bundle(tmp_path)
    files = {
        "a.dw": "0" * 64,
        "b.dw": hashlib.sha256((tmp_path / "b.dw").read_bytes()).hexdigest(),
        "schema.cedarschema": hashlib.sha256(
            (tmp_path / "schema.cedarschema").read_bytes()
        ).hexdigest(),
    }
    (tmp_path / "manifest.json").write_text(json.dumps({"files": files}))
    with pytest.raises(PolicyConfigurationError, match="sha256 mismatch"):
        PolicyBundle.from_directory(tmp_path)


def test_manifest_rejects_unknown_file(tmp_path: Path):
    write_bundle(tmp_path)
    files = {
        path.name: hashlib.sha256(path.read_bytes()).hexdigest()
        for path in tmp_path.iterdir()
    }
    files["extra.dw"] = "0" * 64
    (tmp_path / "manifest.json").write_text(json.dumps({"files": files}))
    with pytest.raises(PolicyConfigurationError, match="unknown extra.dw"):
        PolicyBundle.from_directory(tmp_path)


def test_manifest_required(tmp_path: Path):
    write_bundle(tmp_path)
    with pytest.raises(PolicyConfigurationError, match="manifest required"):
        PolicyBundle.from_directory(tmp_path, require_manifest=True)


def test_manifest_rejects_escaped_path(tmp_path: Path):
    write_bundle(tmp_path)
    (tmp_path / "manifest.json").write_text(
        json.dumps({"files": {"../outside.dw": "0" * 64}})
    )
    with pytest.raises(PolicyConfigurationError, match="escapes the bundle"):
        PolicyBundle.from_directory(tmp_path, require_manifest=True)


def test_manifest_rejects_invalid_json(tmp_path: Path):
    write_bundle(tmp_path)
    (tmp_path / "manifest.json").write_text("{")
    with pytest.raises(PolicyConfigurationError, match="invalid manifest.json"):
        PolicyBundle.from_directory(tmp_path)


def test_manifest_rejects_wrong_shape(tmp_path: Path):
    write_bundle(tmp_path)
    (tmp_path / "manifest.json").write_text(json.dumps({"files": []}))
    with pytest.raises(PolicyConfigurationError, match="must be an object"):
        PolicyBundle.from_directory(tmp_path)


def test_manifest_rejects_bad_digest(tmp_path: Path):
    write_bundle(tmp_path)
    (tmp_path / "manifest.json").write_text(json.dumps({"files": {}}))
    # Empty coverage is reported first; use a matching name with a bad digest.
    files = {
        path.name: "sha256:not-a-digest"
        for path in tmp_path.iterdir()
        if path.name != "manifest.json"
    }
    (tmp_path / "manifest.json").write_text(json.dumps({"files": files}))
    with pytest.raises(PolicyConfigurationError, match="invalid sha256"):
        PolicyBundle.from_directory(tmp_path)


def test_from_source_round_trip():
    bundle = PolicyBundle.from_source('@id("x")\n' + POLICY, policy_schema=SCHEMA)
    assert bundle.policy_ids == ("x",)
    assert bundle.files == ("<memory>", "<schema>")
    assert bundle.policy_source == '@id("x")\n' + POLICY


def test_from_source_requires_text():
    with pytest.raises(PolicyConfigurationError, match="non-empty text"):
        PolicyBundle.from_source(" ", policy_schema=SCHEMA)
    with pytest.raises(PolicyConfigurationError, match="non-empty text"):
        PolicyBundle.from_source(POLICY, policy_schema=" ")


def test_from_source_rejects_duplicate_ids():
    source = '@id("x")\n' + POLICY + '\n@id("x")\n' + POLICY
    with pytest.raises(PolicySchemaError, match="duplicate policy id"):
        PolicyBundle.from_source(source, policy_schema=SCHEMA)


def test_from_files_loads_providers_from_common_parent(tmp_path: Path):
    write_bundle(tmp_path, extra=True)
    bundle = PolicyBundle.from_files(
        tmp_path / "a.dw",
        tmp_path / "b.dw",
        policy_schema=tmp_path / "schema.cedarschema",
    )
    assert dict(bundle.extras)["providers.json"] == "{}"


def test_explicit_schema_symlink_is_rejected(tmp_path: Path):
    write_bundle(tmp_path)
    os.symlink(tmp_path / "schema.cedarschema", tmp_path / "linked.cedarschema")
    with pytest.raises(PolicyConfigurationError, match="symlink"):
        PolicyBundle.from_files(
            tmp_path / "a.dw",
            policy_schema=tmp_path / "linked.cedarschema",
        )


def test_read_oserror_is_wrapped(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    write_bundle(tmp_path)

    def boom(self):
        raise OSError("permission denied")

    monkeypatch.setattr(Path, "read_bytes", boom)
    with pytest.raises(PolicyConfigurationError, match="cannot read"):
        PolicyBundle.from_directory(tmp_path)


def test_from_files_uses_common_parent(tmp_path: Path):
    first = tmp_path / "one"
    second = tmp_path / "two"
    first.mkdir()
    second.mkdir()
    (first / "a.dw").write_text(POLICY)
    (second / "b.dw").write_text(POLICY)
    schema = tmp_path / "schema.cedarschema"
    schema.write_text(SCHEMA)
    bundle = PolicyBundle.from_files(
        first / "a.dw",
        second / "b.dw",
        policy_schema=schema,
    )
    assert bundle.root == tmp_path.resolve()


def test_manifest_rejects_non_string_digest(tmp_path: Path):
    write_bundle(tmp_path)
    (tmp_path / "manifest.json").write_text(json.dumps({"files": {"a.dw": 1}}))
    with pytest.raises(
        PolicyConfigurationError, match="string path to a string digest"
    ):
        PolicyBundle.from_directory(tmp_path)


def test_manifest_covers_providers_file(tmp_path: Path):
    write_bundle(tmp_path, extra=True)
    files = {
        path.name: hashlib.sha256(path.read_bytes()).hexdigest()
        for path in tmp_path.iterdir()
    }
    (tmp_path / "manifest.json").write_text(json.dumps({"files": files}))
    bundle = PolicyBundle.from_directory(tmp_path, require_manifest=True)
    assert dict(bundle.manifest)["providers.json"] == files["providers.json"]
