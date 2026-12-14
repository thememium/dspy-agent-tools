"""Tests for requirement pinning and guest archives."""

from __future__ import annotations

from dspy_agent_tools.sandbox.sandbox import (
    _exact_pin,
    _pin_requirement,
)


def test_exact_pin_only_accepts_plain_equality():
    assert _exact_pin("pandas==2.2.3") == ("pandas", "2.2.3")
    assert _exact_pin("pandas==2.2.3; python_version > '3'") == ("pandas", "2.2.3")
    assert _exact_pin("pandas>=2") is None
    assert _exact_pin("pandas==2.*") is None
    assert _exact_pin("==broken") is None


def test_pin_requirement_falls_back_when_not_installed():
    assert (
        _pin_requirement("definitely-not-installed>=1") == "definitely-not-installed>=1"
    )
    assert _pin_requirement("==broken") == "==broken"
