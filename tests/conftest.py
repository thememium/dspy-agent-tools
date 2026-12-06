"""Test-run environment isolation."""

from __future__ import annotations

import os
from collections.abc import Generator

import pytest


@pytest.fixture(scope="session", autouse=True)
def _sanitize_node_options() -> Generator[None]:
    """Drop ambient Node preloads before DSPy starts Deno.

    ``dspy.RLM`` runs code in Deno. Deno inherits ``NODE_OPTIONS`` from the
    test process and refuses env access from an inherited preload hook, which
    fails the interpreter health check. Host tooling (editors, agent
    harnesses) sets that variable for its own Node processes; tests must not
    depend on it.
    """
    original = os.environ.pop("NODE_OPTIONS", None)
    yield
    if original is not None:
        os.environ["NODE_OPTIONS"] = original
