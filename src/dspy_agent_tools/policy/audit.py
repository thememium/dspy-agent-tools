"""Policy audit events and the JSONL sink."""

from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Any, Protocol


class AuditSink(Protocol):
    """Destination for policy-grade audit records.

    ``emit`` must be durable enough for the deployment: a failure before a
    tool executes stops the call. A failure after execution marks the session
    unhealthy instead of rerunning the tool.
    """

    def emit(self, event: dict[str, Any]) -> None: ...


class NullAuditSink:
    """Default sink; policy decisions still reach ``PolicyDecision`` callers."""

    def emit(self, event: dict[str, Any]) -> None:
        del event


class JsonlAuditSink:
    """Append one JSON object per line with a lock across threads."""

    def __init__(self, path: str | Path, *, create_parents: bool = True) -> None:
        self.path = Path(path).expanduser()
        if create_parents:
            self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._closed = False

    def emit(self, event: dict[str, Any]) -> None:
        """Write *event* as one line; raise ``OSError`` on failure."""
        line = json.dumps(event, ensure_ascii=False, default=str)
        with self._lock:
            if self._closed:
                raise OSError(f"audit sink is closed: {self.path}")
            with self.path.open("a", encoding="utf-8") as handle:
                handle.write(line + "\n")

    def close(self) -> None:
        """Prevent further writes. Safe to call repeatedly."""
        with self._lock:
            self._closed = True
