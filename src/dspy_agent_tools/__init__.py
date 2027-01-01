from __future__ import annotations

from typing import TYPE_CHECKING, Any

from .bash import (
    bash_curl,
    bash_exec,
    bash_fetch,
    bash_find,
    bash_find_batch,
    bash_glob,
    bash_glob_batch,
    bash_ls,
    bash_ripgrep,
    bash_ripgrep_batch,
)
from .browser import (
    Browser,
    BrowserSession,
    BrowserTools,
    browser,
    browser_close,
    browser_cookies,
    browser_evaluate,
    browser_network,
    browser_open,
    browser_pdf,
    browser_record_start,
    browser_record_stop,
    browser_restore_tabs,
    browser_save_tabs,
    browser_screenshot,
    browser_snapshot,
    browser_tabs,
    browser_wait_response,
)
from .cli import CLI, Argument, CLITools, Command, Option
from .durable import (
    ApprovalRequest,
    CloudpickleSerializer,
    Durable,
    DurableAgent,
    DurableFunction,
    Event,
    EventType,
    Human,
    QuestionRequest,
    Run,
    Schedule,
    Worker,
)
from .durable._dbos import has_dbos_extra, has_dbos_with_dspy
from .files import delete_file, edit_file, read_file, write_file
from .mcp import MCP, MCPOAuth, MCPTools
from .memory import MemoryStore
from .patch import Patch
from .patch.adapter_native import (
    install_adapter_native_compat as _install_adapter_native,
)
from .patch.adapter_parse import install_adapter_parse_compat as _install_adapter_parse
from .patch.adapter_retry import (
    install_adapter_empty_response_retry as _install_empty_response_retry,
)
from .patch.patch import _install_react_defaults, _install_rlm_defaults
from .sandbox import (
    DEFAULT_DOCKERFILE,
    Build,
    Provisioning,
    Registry,
    Sandbox,
    Secret,
)
from .search import web_news, web_search
from .skills import Skill, Skills, SkillTools
from .spec import ToolSpec, tool
from .toolbox import Toolbox
from .toolbox.execution import ToolError, ToolResult, Trace
from .tracing import install_tracing as _install_dspy_tracing

if TYPE_CHECKING:
    from dspy_rlm_hooks import OtelConfig as OtelConfig
    from dspy_rlm_hooks import PostExecutionHook as PostExecutionHook
    from dspy_rlm_hooks import PostExecutionOutput as PostExecutionOutput
    from dspy_rlm_hooks import PostIterationHook as PostIterationHook
    from dspy_rlm_hooks import PostIterationOutput as PostIterationOutput
    from dspy_rlm_hooks import PreExecutionHook as PreExecutionHook
    from dspy_rlm_hooks import PreExecutionOutput as PreExecutionOutput
    from dspy_rlm_hooks import PreIterationHook as PreIterationHook
    from dspy_rlm_hooks import PreIterationOutput as PreIterationOutput
    from dspy_rlm_hooks import RLMHook as RLMHook
    from dspy_rlm_hooks import Spec as Spec
    from dspy_rlm_hooks import SpecSession as SpecSession
    from dspy_rlm_hooks import SpecTool as SpecTool
    from dspy_rlm_hooks import SpeculationConfig as SpeculationConfig
    from dspy_rlm_hooks import SpeculationPolicy as SpeculationPolicy
    from dspy_rlm_hooks import Speculator as Speculator
    from dspy_rlm_hooks import StreamTurn as StreamTurn
    from dspy_rlm_hooks import TracingConfig as TracingConfig
    from dspy_rlm_hooks import disable_rlm_hooks as disable_rlm_hooks
    from dspy_rlm_hooks import disable_rlm_speculation as disable_rlm_speculation
    from dspy_rlm_hooks import enable_rlm_hooks as enable_rlm_hooks
    from dspy_rlm_hooks import (
        enable_rlm_hooks_with_tracing as enable_rlm_hooks_with_tracing,
    )
    from dspy_rlm_hooks import enable_rlm_speculation as enable_rlm_speculation
    from dspy_rlm_hooks import mlflow as mlflow
    from dspy_rlm_hooks import otel as otel
    from dspy_rlm_hooks import speculate as speculate
    from dspy_rlm_hooks import speculative as speculative

    from .durable import DurableClassModule as DurableClassModule
    from .durable import DurableObjectModule as DurableObjectModule

__all__ = [
    "CLI",
    "DEFAULT_DOCKERFILE",
    "MCP",
    "ApprovalRequest",
    "Argument",
    "Browser",
    "BrowserSession",
    "BrowserTools",
    "Build",
    "CLITools",
    "CloudpickleSerializer",
    "Command",
    "Durable",
    "DurableAgent",
    "DurableFunction",
    "Event",
    "EventType",
    "Human",
    "MCPOAuth",
    "MCPTools",
    "MemoryStore",
    "Option",
    "Patch",
    "Provisioning",
    "QuestionRequest",
    "Registry",
    "Run",
    "Sandbox",
    "Schedule",
    "Secret",
    "Skill",
    "SkillTools",
    "Skills",
    "ToolError",
    "ToolResult",
    "ToolSpec",
    "Toolbox",
    "Trace",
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
    "browser_open",
    "browser_pdf",
    "browser_record_start",
    "browser_record_stop",
    "browser_restore_tabs",
    "browser_save_tabs",
    "browser_screenshot",
    "browser_snapshot",
    "browser_tabs",
    "browser_wait_response",
    "delete_file",
    "edit_file",
    "read_file",
    "tool",
    "web_news",
    "web_search",
    "write_file",
]

# RLM lifecycle hooks, tracing helpers, and speculation API from
# dspy-rlm-hooks, re-exported lazily so importing the package stays cheap.
_HOOK_EXPORTS = (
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
)
__all__.extend(_HOOK_EXPORTS)

if has_dbos_extra():
    __all__.append("DurableObjectModule")
if has_dbos_with_dspy():
    __all__.append("DurableClassModule")


def __getattr__(name: str) -> Any:
    if name == "DurableObjectModule":
        from .durable import DurableObjectModule

        return DurableObjectModule
    if name == "DurableClassModule":
        from .durable import DurableClassModule

        return DurableClassModule
    if name in _HOOK_EXPORTS:
        import dspy_rlm_hooks

        try:
            value = getattr(dspy_rlm_hooks, name)
        except AttributeError as exc:
            raise AttributeError(
                f"dspy_rlm_hooks has no attribute {name!r}; upgrade dspy-rlm-hooks"
            ) from exc
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


# Importing dspy-agent-tools makes newly constructed dspy.RLM agents inherit
# RLM hooks and speculative tool calling automatically, and newly constructed
# dspy.ReAct / dspy.ReActV2 agents inherit speculative tool calling.
# It also enables OpenTelemetry spans for plain DSPy calls when a provider is set.
_install_rlm_defaults()
_install_react_defaults()
_install_adapter_parse()
_install_empty_response_retry()
_install_adapter_native()
_install_dspy_tracing()
