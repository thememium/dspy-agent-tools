"""Tests for browser JavaScript evaluation."""

import pytest


class TestEvaluate:
    def test_returns_value(self, session):
        session._get_tab()
        session._tab.script_response = {
            "result": {"result": {"type": "string", "value": "Example"}}
        }
        result = session.evaluate("return document.title")
        assert result == {
            "status": "ok",
            "action": "evaluate",
            "result": "Example",
            "type": "string",
            "url": "https://example.com/page",
            "title": "Example",
        }

    def test_undefined_returns_none(self, session):
        session._get_tab()
        session._tab.script_response = {"result": {"result": {"type": "undefined"}}}
        result = session.evaluate("return undefined")
        assert result["result"] is None
        assert result["type"] == "undefined"

    def test_unserializable_value(self, session):
        session._get_tab()
        session._tab.script_response = {
            "result": {"result": {"type": "number", "unserializableValue": "NaN"}}
        }
        result = session.evaluate("return NaN")
        assert result["result"] == "NaN"

    def test_description_fallback(self, session):
        session._get_tab()
        session._tab.script_response = {
            "result": {
                "result": {
                    "type": "object",
                    "description": "Object",
                }
            }
        }
        result = session.evaluate("return {}")
        assert result["result"] == "Object"

    def test_javascript_exception(self, session):
        session._get_tab()
        session._tab.script_response = {
            "result": {
                "result": {"type": "object"},
                "exceptionDetails": {
                    "text": "Uncaught",
                    "exception": {"description": "Error: boom"},
                },
            }
        }
        result = session.evaluate("throw new Error('boom')")
        assert result["status"] == "error"
        assert "JavaScript error: Error: boom" in result["error"]

    def test_exception_without_description(self, session):
        session._get_tab()
        session._tab.script_response = {
            "result": {
                "result": {"type": "object"},
                "exceptionDetails": {"text": "Uncaught"},
            }
        }
        result = session.evaluate("throw 1")
        assert result["status"] == "error"
        assert "Uncaught" in result["error"]

    def test_requires_script(self, session):
        session._get_tab()
        result = session.evaluate("   ")
        assert result["status"] == "error"
        assert "non-empty" in result["error"]

    def test_numeric_script_is_rejected(self, session):
        session._get_tab()
        result = session.evaluate(2)
        assert result["status"] == "error"
        assert "non-empty" in result["error"]

    @pytest.mark.parametrize("response", [[], {"result": []}])
    def test_unexpected_response(self, session, response):
        session._get_tab()
        session._tab.script_response = response
        result = session.evaluate("return 1")
        assert result["status"] == "error"
        assert "unexpected script response" in result["error"]
