"""Native request-context projection used by the Dogwood backend."""

from __future__ import annotations

import pytest

from dspy_agent_tools.policy.backends.context import (
    detected_group,
    nest_context_schema,
    project_policy_source,
    resolve_group,
    runtime_bundle,
)
from dspy_agent_tools.policy.bundle import PolicyBundle
from dspy_agent_tools.policy.exceptions import PolicyConfigurationError

FLAT_SCHEMA = """entity User; entity Resource;
action "x" appliesTo {
  principal: [User],
  resource: [Resource],
  context: {
    flag?: Long,
    name: String
  }
};
"""

NESTED_SCHEMA = """namespace Agent {
  type Input = { amount: Long };
  entity User;
  entity Resource;
  action "x" appliesTo {
    principal: [User],
    resource: [Resource],
    context: {
      input: Input
    }
  };
}
"""


def test_flat_schema_resolves_to_input_group():
    assert detected_group(FLAT_SCHEMA) is None
    assert resolve_group(FLAT_SCHEMA, "auto") == "input"
    nested = nest_context_schema(FLAT_SCHEMA, "input")
    assert "context: {\n    input: {" in nested
    assert detected_group(nested) == "input"


def test_nested_schema_is_detected_and_not_reprojected():
    assert detected_group(NESTED_SCHEMA) == "input"
    assert resolve_group(NESTED_SCHEMA, "auto") is None


def test_policy_projection_preserves_strings_and_comments():
    source = (
        "permit (principal, action, resource) when { context.flag <= 5 };\n"
        "// context.flag stays in this comment\n"
        "permit (principal, action, resource) "
        'when { context.name == "https://x" };\n'
    )
    projected = project_policy_source(source, "input")
    assert "context.input.flag <= 5" in projected
    assert "// context.flag stays" in projected
    assert 'context.input.name == "https://x"' in projected
    assert project_policy_source(projected, "input") == projected


DECORATED_SCHEMA = """entity User @doc("a \\" b"); entity Resource;
// a "quoted" comment with a brace } and context: { nope }
action "x" appliesTo {
  principal: [User],
  resource: [Resource],
  context : {
    @doc("a \\" brace } // not a comment")
    // } still a comment with a " quote
    name: String
  }
};
"""

EMPTY_CONTEXT_SCHEMA = """entity User;
action "x" appliesTo {
  context: {}
};
"""

UNTERMINATED_SCHEMA = """entity User;
action "x" appliesTo {
  context: {
    name: String
"""


def test_resolve_group_rejects_non_string_and_unknown_shapes():
    with pytest.raises(PolicyConfigurationError):
        resolve_group(FLAT_SCHEMA, None)  # ty: ignore[invalid-argument-type]
    assert resolve_group(FLAT_SCHEMA, "") is None
    with pytest.raises(PolicyConfigurationError, match="already nests"):
        resolve_group(NESTED_SCHEMA, "other")


def test_nest_context_schema_skips_empty_and_nested_blocks():
    assert nest_context_schema(NESTED_SCHEMA, "input") == NESTED_SCHEMA
    assert nest_context_schema(EMPTY_CONTEXT_SCHEMA, "input") == EMPTY_CONTEXT_SCHEMA


def test_nest_context_schema_rejects_invalid_group():
    with pytest.raises(PolicyConfigurationError):
        nest_context_schema(FLAT_SCHEMA, "not-a-group")


def test_policy_projection_handles_escaped_quotes():
    source = 'permit (principal, action, resource) when { context.name == "a\\"b" };\n'
    projected = project_policy_source(source, "input")
    assert 'context.input.name == "a\\"b"' in projected


def test_decorated_schema_parses_comments_strings_and_whitespace():
    assert detected_group(DECORATED_SCHEMA) is None
    nested = nest_context_schema(DECORATED_SCHEMA, "input")
    assert "context : {\n    input: {" in nested
    assert detected_group(nested) == "input"


def test_unterminated_context_block_is_left_alone():
    assert nest_context_schema(UNTERMINATED_SCHEMA, "input") == UNTERMINATED_SCHEMA


def test_resolve_group_rejects_invalid_identifier():
    with pytest.raises(PolicyConfigurationError):
        resolve_group(FLAT_SCHEMA, "not-a-group")


def test_runtime_bundle_projects_policies_and_schema():
    bundle = PolicyBundle(
        policies=(
            (
                "main.dw",
                'permit (principal, action, resource) when { context.name == "x" };',
            ),
        ),
        policy_schema=FLAT_SCHEMA,
        policy_schema_name="schema.cedarschema",
        policy_hash="a" * 64,
    )
    projected = runtime_bundle(bundle, "auto")
    assert 'context.input.name == "x"' in projected.policies[0][1]
    assert "input: {" in projected.policy_schema
    assert projected.policy_hash == bundle.policy_hash
    assert runtime_bundle(bundle, "") is bundle
