"""Sandbox call errors."""

from __future__ import annotations


class SandboxError(RuntimeError):
    """A call could not run inside the sandbox."""


class SandboxToolError(SandboxError):
    """The wrapped tool raised inside the sandbox."""

    def __init__(self, tool: str, error: str, remote_traceback: str) -> None:
        self.tool = tool
        self.error = error
        self.remote_traceback = remote_traceback
        remote = remote_traceback.strip()
        detail = f"{error}\n{remote}" if remote else error
        super().__init__(f"{tool} failed in the sandbox:\n{detail}")
