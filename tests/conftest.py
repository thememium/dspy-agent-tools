"""Suite-wide isolation from host process instrumentation.

Coding-agent harnesses and other launchers may export ``NODE_OPTIONS`` with a
``--require`` preload. Deno honors ``NODE_OPTIONS`` too, but runs the preload
inside its permission sandbox, where the hook's environment access aborts
Deno's health check before dspy's RLM interpreter can start. No test depends on
the host's Node instrumentation, so tests run without it.
"""

from __future__ import annotations

import pytest


@pytest.fixture(autouse=True)
def _strip_node_preload_options(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("NODE_OPTIONS", raising=False)
