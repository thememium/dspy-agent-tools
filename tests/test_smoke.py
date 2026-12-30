"""Smoke tests for the built distribution.

Run by the publish workflow against the artifacts in dist/:
    uv run --isolated --no-project --with dist/*.whl tests/test_smoke.py
    uv run --isolated --no-project --with dist/*.tar.gz tests/test_smoke.py

The package under test comes from the installed artifact (--with), not the
local checkout. Also runnable standalone or via pytest.
"""

import importlib.metadata
import sys
from pathlib import Path

import dspy_agent_tools

DATA_EXPORTS = {"DEFAULT_DOCKERFILE"}

TYPE_EXPORTS = {"RLMHook"}

EXPECTED_EXPORTS = {
    "ApprovalRequest",
    "Durable",
    "DurableAgent",
    "DurableFunction",
    "Event",
    "EventType",
    "Human",
    "Argument",
    "Browser",
    "BrowserSession",
    "BrowserTools",
    "Build",
    "CLI",
    "DEFAULT_DOCKERFILE",
    "CLITools",
    "Command",
    "CloudpickleSerializer",
    "Option",
    "MCP",
    "MCPOAuth",
    "MCPTools",
    "MemoryStore",
    "Skill",
    "SkillTools",
    "Skills",
    "Toolbox",
    "ToolSpec",
    "ToolResult",
    "ToolError",
    "Trace",
    "tool",
    "Worker",
    "bash_curl",
    "bash_exec",
    "bash_fetch",
    "bash_find",
    "bash_find_batch",
    "bash_glob",
    "bash_glob_batch",
    "bash_ls",
    "bash_ripgrep",
    "bash_ripgrep_batch",
    "browser",
    "browser_close",
    "browser_cookies",
    "browser_evaluate",
    "browser_network",
    "browser_wait_response",
    "browser_pdf",
    "browser_save_tabs",
    "browser_restore_tabs",
    "browser_open",
    "browser_record_start",
    "browser_record_stop",
    "browser_screenshot",
    "browser_snapshot",
    "browser_tabs",
    "delete_file",
    "edit_file",
    "Patch",
    "Provisioning",
    "QuestionRequest",
    "Registry",
    "Run",
    "Sandbox",
    "Schedule",
    "Secret",
    "read_file",
    "web_news",
    "web_search",
    "write_file",
    "OtelConfig",
    "PostExecutionHook",
    "PostExecutionOutput",
    "PostIterationHook",
    "PostIterationOutput",
    "PreExecutionHook",
    "PreExecutionOutput",
    "PreIterationHook",
    "PreIterationOutput",
    "RLMHook",
    "Spec",
    "SpecSession",
    "SpecTool",
    "SpeculationConfig",
    "SpeculationPolicy",
    "Speculator",
    "StreamTurn",
    "TracingConfig",
    "disable_rlm_hooks",
    "disable_rlm_speculation",
    "enable_rlm_hooks",
    "enable_rlm_hooks_with_tracing",
    "enable_rlm_speculation",
    "mlflow",
    "otel",
    "speculate",
    "speculative",
}


def test_public_api_imports():
    """Top-level import pulls in every tool module; exports are usable."""
    expected = set(EXPECTED_EXPORTS)
    for name in ("DurableObjectModule", "DurableClassModule"):
        if name in dspy_agent_tools.__all__:
            expected.add(name)
    assert set(dspy_agent_tools.__all__) == expected
    for name in expected:
        value = getattr(dspy_agent_tools, name)
        if name in DATA_EXPORTS:
            assert Path(value).is_file(), name
        elif name in TYPE_EXPORTS:
            assert value is not None, name
        else:
            assert callable(value), name


def test_hook_export_missing_attribute_reports_upgrade():
    import dspy_rlm_hooks

    cached = dspy_agent_tools.__dict__.pop("otel", None)
    original = dspy_rlm_hooks.otel
    delattr(dspy_rlm_hooks, "otel")
    try:
        try:
            dspy_agent_tools.__getattr__("otel")
        except AttributeError as exc:
            assert "upgrade dspy-rlm-hooks" in str(exc)
        else:
            raise AssertionError("expected AttributeError for missing hook export")
    finally:
        dspy_rlm_hooks.otel = original
        if cached is not None:
            dspy_agent_tools.__dict__["otel"] = cached


def test_distribution_metadata():
    assert importlib.metadata.version("dspy-agent-tools")
    assert importlib.metadata.metadata("dspy-agent-tools")["Summary"]


if __name__ == "__main__":
    test_public_api_imports()
    test_hook_export_missing_attribute_reports_upgrade()
    test_distribution_metadata()
    print("smoke test passed")
    sys.exit(0)
