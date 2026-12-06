"""Crash fixture for policy history reconstruction during durable replay.

Usage: python policy_recovery_app.py first|recover

The first process completes ``first`` (amount 20) and dies inside ``crash``.
Recovery replays the completed ``first`` tool step, which reclaims 20 units in
the fresh in-process backend, then ``final`` requests another 20 and is denied
by the 30-unit cap. Without checkpoint replay the final call would be allowed.
"""

from __future__ import annotations

import os
import pathlib
import sys
from typing import Any

import dspy

from dspy_agent_tools import Durable, Policy, PolicyBundle, Run
from dspy_agent_tools.policy import (
    BackendCapabilities,
    BackendDecision,
    PolicyEvent,
    PolicyRequest,
    PolicyScope,
)

HERE = pathlib.Path(os.environ["DURABLE_DIR"])
APP = os.environ["DURABLE_APP"]
MODE = sys.argv[1]
CALLS = HERE / "calls.txt"
WID = HERE / "wid.txt"
CRASHED = HERE / "crashed"


class Session:
    def __init__(self) -> None:
        self.total = 0

    def authorize(self, request: PolicyRequest) -> BackendDecision:
        amount = int(request.input.get("amount", 0))
        self.total += amount
        allowed = self.total <= 30
        return BackendDecision(
            allowed,
            "Allow" if allowed else "Deny",
            reasons=() if allowed else ("over the 30-unit cap",),
        )

    def observe(self, event: PolicyEvent) -> None:
        return None

    def close(self) -> None:
        return None


class Backend:
    name = "crash-history"
    capabilities = BackendCapabilities(temporal=True, replayable=True)

    def __init__(self) -> None:
        self.sessions: list[Session] = []

    def validate(self, bundle: PolicyBundle) -> tuple[str, ...]:
        return ()

    def open(self, bundle: PolicyBundle, scope: PolicyScope) -> Session:
        session = Session()
        self.sessions.append(session)
        return session


def record(label: str) -> None:
    with CALLS.open("a") as handle:
        handle.write(f"{label}\n")


def first(amount: int) -> str:
    """Complete one charge."""
    record("first")
    return "first"


def crash(amount: int = 0) -> str:
    """Crash the first process after ``first`` is checkpointed."""
    record("crash")
    if MODE == "first" and not CRASHED.exists():
        CRASHED.write_text("1")
        os._exit(17)
    return "crash"


def final(amount: int) -> str:
    """Charge again; recovery must deny this."""
    record("final")
    return "final"


class Sequence(dspy.Module):
    def __init__(self) -> None:
        super().__init__()
        self.tools = {
            "first": dspy.Tool(first),
            "crash": dspy.Tool(crash),
            "final": dspy.Tool(final),
        }

    def forward(self, question: str) -> Any:
        del question
        self.tools["first"](amount=20)
        self.tools["crash"](amount=0)
        self.tools["final"](amount=20)
        return dspy.Prediction(answer="allowed")


Durable.configure(
    name=APP,
    database_url=f"sqlite:///{HERE / 'db.sqlite'}",
    log_level="WARNING",
)
policy = Policy(
    PolicyBundle.from_source(
        "permit (principal, action, resource);",
        policy_schema="namespace Agent { entity Principal; entity Resource; }",
    ),
    backend=Backend(),
)
agent = Durable(
    Sequence(),
    name="policy-recoverer",
    policy=policy,
    policy_principal="dev",
    policy_resource="repo",
)

if MODE == "first":
    run = agent.start(question="?")
    WID.write_text(run.id)
    try:
        print(run.result().answer)
    except Exception as exc:  # noqa: BLE001 - the process exits in the tool first
        print(f"failed: {exc}")
else:
    Durable.launch()
    try:
        print(Run.get(WID.read_text().strip()).result().answer)
    except Exception:  # noqa: BLE001 - denial is the expected recovery outcome
        print("denied")
Durable.shutdown()
