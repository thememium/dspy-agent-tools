"""Evaluate JavaScript in the active browser tab."""

from __future__ import annotations

from typing import Any

from .. import actions, config, errors, session


def _evaluate_tab(tab: Any, script: config.TextArg, await_promise: bool) -> dict:
    if not isinstance(script, str) or not script.strip():
        raise errors._ToolError("evaluate requires a non-empty JavaScript string")
    response = tab.execute_script(
        script,
        return_by_value=True,
        await_promise=await_promise,
        allow_unsafe_eval_blocked_by_csp=True,
    )
    value = actions._remote_value(response)
    payload = response.get("result", {})
    remote = payload.get("result", {})
    data: dict[str, Any] = {
        "result": value,
        "type": remote.get("type"),
    }
    data.update(session._page_info(tab))
    return data


def _evaluate(
    session: session.BrowserSession, script: config.TextArg, await_promise: bool
) -> dict:
    try:
        data = session._run(lambda tab: _evaluate_tab(tab, script, await_promise))
    except Exception as exc:  # noqa: BLE001 - returned as tool status
        return errors._error("evaluate", exc)
    return {"status": "ok", "action": "evaluate", **data}
