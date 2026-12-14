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

EXPECTED_EXPORTS = {
    "ApprovalRequest",
    "BackendCapabilities",
    "BackendDecision",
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
    "MCPTools",
    "Skill",
    "SkillTools",
    "Skills",
    "Toolbox",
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
    "Policy",
    "PolicyAuditError",
    "PolicyBackend",
    "PolicyBackendError",
    "PolicyBundle",
    "PolicyConfigurationError",
    "PolicyDecision",
    "PolicyDenied",
    "PolicyError",
    "PolicyEvent",
    "PolicyRequest",
    "PolicySchemaError",
    "PolicyScope",
    "PolicySession",
    "PolicySessionError",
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
}


def test_public_api_imports():
    """Top-level import pulls in every tool module; exports are usable."""
    assert set(dspy_agent_tools.__all__) == EXPECTED_EXPORTS
    for name in EXPECTED_EXPORTS:
        value = getattr(dspy_agent_tools, name)
        if name in DATA_EXPORTS:
            assert Path(value).is_file(), name
        else:
            assert callable(value), name


def test_distribution_metadata():
    assert importlib.metadata.version("dspy-agent-tools")
    assert importlib.metadata.metadata("dspy-agent-tools")["Summary"]


if __name__ == "__main__":
    test_public_api_imports()
    test_distribution_metadata()
    print("smoke test passed")
    sys.exit(0)
