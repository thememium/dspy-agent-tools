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

if TYPE_CHECKING:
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
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
