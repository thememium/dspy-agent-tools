"""Tests for rendering browser snapshot nodes."""

from dspy_agent_tools.browser.snapshot.render import _render_nodes


class TestRenderNodes:
    def test_render_empty_nodes(self):
        assert _render_nodes([]) == ""
