"""Adapter parse compatibility fixes for brittle LM output formats.

Malformed-but-recoverable LM output shapes are repaired:

* Repeated non-list XML output fields (for example a model emitting the current
  ReAct turn's ``<tool_calls>`` and then the next turn's ``<tool_calls>`` in one
  response).  Keep the first field block and discard later ones, trailing
  prose, and stray fragments left between blocks — matching ``ChatAdapter``'s
  duplicate-field behavior.
* Closing-tag damage around an otherwise complete field payload, such as
  ``</tool_calls>`` followed by trailing prose on the same line or a missing
  closing tag after a complete JSON tool-call object.
* A bare tool-call JSON object such as ``{"name": "...", "args": {...}}``
  (optionally without ``next_thought`` or XML/JSON field wrappers).  Recover it
  into a valid ``ToolCalls`` output field.
* An empty ``Reasoning`` XML leaf (``<next_thought></next_thought>``).
"""

from __future__ import annotations

import functools
import json
import re
from typing import Any, cast, get_args, get_origin

_LIST_ORIGINS = (list, tuple, set, frozenset)
_INSTALLED = False
_TAG_ATTRS = r"""(?:\s+key=(?:"[^"]*"|'[^']*'))?\s*>"""


def _non_list_output_fields(signature: Any) -> list[str]:
    """Output field names whose values are not XML element lists."""
    names: list[str] = []
    for name, field in getattr(signature, "output_fields", {}).items():
        annotation = field.annotation
        if get_origin(annotation) in _LIST_ORIGINS or annotation in _LIST_ORIGINS:
            continue
        # Optional[list[...]] is still an XML element list.
        args = [arg for arg in get_args(annotation) if arg is not type(None)]
        if len(args) == 1 and (
            get_origin(args[0]) in _LIST_ORIGINS or args[0] in _LIST_ORIGINS
        ):
            continue
        names.append(name)
    return names


def _fields_with_annotation(signature: Any, annotation: Any) -> frozenset[str]:
    return frozenset(
        name
        for name, field in getattr(signature, "output_fields", {}).items()
        if field.annotation is annotation or annotation in get_args(field.annotation)
    )


def _first_field_block(
    completion: str,
    name: str,
    *,
    json_field: bool,
    reasoning_field: bool,
) -> tuple[int, int, str] | None:
    """Return ``(start, end, block)`` for the first ``<name>`` block, repaired."""
    escaped = re.escape(name)
    opening = re.search(rf"<{escaped}{_TAG_ATTRS}", completion)
    if opening is None:
        return None
    start = opening.start()
    body_start = opening.end()
    if json_field:
        body = completion[body_start:]
        stripped = body.lstrip()
        if stripped[:1] in ("{", "["):
            payload_start = body_start + len(body) - len(stripped)
            try:
                _, payload_end = json.JSONDecoder().raw_decode(
                    completion, payload_start
                )
            except (json.JSONDecodeError, ValueError):
                payload_end = None
            if payload_end is not None:
                close = re.search(rf"</{escaped}\s*>", completion[payload_end:])
                end = payload_end + close.end() if close is not None else payload_end
                payload = completion[payload_start:payload_end]
                # JSON unicode escapes keep the decoded value identical while XML
                # never sees ``<``/``&`` from a string (3.4 parses leaves with ET).
                payload = payload.replace("&", "\\u0026").replace("<", "\\u003c")
                return start, end, f"<{name}>\n{payload}\n</{name}>"
    close = re.search(rf"</{escaped}\s*>", completion[body_start:])
    if close is None:
        return None
    close_start = body_start + close.start()
    end = body_start + close.end()
    if reasoning_field and not completion[body_start:close_start].strip():
        return start, end, f"<{name}>\n<content></content>\n</{name}>"
    return start, end, completion[start:end]


def _keep_first_field_blocks(
    completion: str,
    names: list[str],
    *,
    json_fields: frozenset[str] = frozenset(),
    reasoning_fields: frozenset[str] = frozenset(),
) -> str | None:
    """Keep the first block of each field and discard duplicates, prose, and junk."""
    blocks: list[tuple[int, int, str]] = []
    for name in names:
        found = _first_field_block(
            completion,
            name,
            json_field=name in json_fields,
            reasoning_field=name in reasoning_fields,
        )
        if found is not None:
            blocks.append(found)
    if not blocks:
        return None
    blocks.sort(key=lambda block: block[0])
    kept: list[str] = []
    last_end = -1
    for start, end, block in blocks:
        if start < last_end:
            continue
        kept.append(block)
        last_end = end
    repaired = "\n\n".join(kept)
    return repaired if repaired != completion.strip() else None


def _is_tool_calls_annotation(annotation: Any, tool_calls_type: type[Any]) -> bool:
    return annotation is tool_calls_type or any(
        arg is tool_calls_type for arg in get_args(annotation)
    )


def _tool_calls_field_name(signature: Any, tool_calls_type: type[Any]) -> str | None:
    for name, field in getattr(signature, "output_fields", {}).items():
        if _is_tool_calls_annotation(field.annotation, tool_calls_type):
            return name
    return None


def _load_json_payload(completion: str) -> Any | None:
    text = completion.strip()
    if text.startswith("```"):
        text = re.sub(r"^```[A-Za-z0-9_-]*\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    if not text.startswith(("{", "[")):
        return None
    try:
        parsed = json.loads(text)
    except (json.JSONDecodeError, TypeError):
        try:
            import json_repair

            parsed = json_repair.loads(text)
        except (ImportError, ValueError, TypeError):
            return None
    return parsed if isinstance(parsed, (dict, list)) else None


def _normalize_tool_calls(payload: Any) -> list[dict[str, Any]] | None:
    if isinstance(payload, dict):
        if "tool_calls" in payload:
            raw_calls = payload["tool_calls"]
            calls = [raw_calls] if isinstance(raw_calls, dict) else raw_calls
        elif isinstance(payload.get("name"), str):
            calls = [payload]
        else:
            return None
    elif isinstance(payload, list):
        calls = payload
    else:
        return None

    if not isinstance(calls, list) or not calls:
        return None
    normalized: list[dict[str, Any]] = []
    for call in calls:
        if not isinstance(call, dict) or not isinstance(call.get("name"), str):
            return None
        item = {k: call[k] for k in ("id", "name", "args", "continuation") if k in call}
        args = call.get("args", call.get("arguments"))
        if args is None:
            item["args"] = {}
        elif isinstance(args, str):
            try:
                decoded = json.loads(args)
            except json.JSONDecodeError:
                return None
            if not isinstance(decoded, dict):
                return None
            item["args"] = decoded
        elif isinstance(args, dict):
            item["args"] = args
        else:
            return None
        normalized.append(item)
    return normalized


def _recover_tool_calls(
    signature: Any,
    completion: str,
    tool_calls_type: type[Any],
    reasoning_type: type[Any],
    parse_value: Any,
    apply_defaults: Any,
) -> dict[str, Any] | None:
    tool_calls_name = _tool_calls_field_name(signature, tool_calls_type)
    if tool_calls_name is None:
        return None
    payload = _load_json_payload(completion)
    if payload is None:
        return None
    calls = _normalize_tool_calls(payload)
    if calls is None:
        return None
    output_fields = getattr(signature, "output_fields", {})
    values: dict[str, Any] = {}
    try:
        if isinstance(payload, dict):
            for name in output_fields:
                if name != tool_calls_name and name in payload:
                    values[name] = parse_value(
                        payload[name], output_fields[name].annotation
                    )
        values[tool_calls_name] = parse_value(
            {"tool_calls": calls}, output_fields[tool_calls_name].annotation
        )
        for name, field in output_fields.items():
            if name in values:
                continue
            if field.annotation is str or field.annotation is reasoning_type:
                values[name] = parse_value("", field.annotation)
        values = apply_defaults(signature, values)
    except (ValueError, TypeError):
        return None
    if values.keys() != output_fields.keys():
        return None
    return values


def _wrap_parse(
    original: Any,
    parse_error: type[BaseException],
    *,
    is_xml: bool,
    tool_calls_type: type[Any],
    reasoning_type: type[Any],
    parse_value: Any,
    apply_defaults: Any,
) -> Any:
    @functools.wraps(original)
    def parse(self: Any, signature: Any, completion: str) -> dict[str, Any]:
        if not is_xml:
            try:
                return original(self, signature, completion)
            except parse_error:
                recovered = _recover_tool_calls(
                    signature,
                    completion,
                    tool_calls_type,
                    reasoning_type,
                    parse_value,
                    apply_defaults,
                )
                if recovered is not None:
                    return recovered
                raise

        repaired = _keep_first_field_blocks(
            completion,
            _non_list_output_fields(signature),
            json_fields=_fields_with_annotation(signature, tool_calls_type),
            reasoning_fields=_fields_with_annotation(signature, reasoning_type),
        )
        if repaired is None:
            recovered = _recover_tool_calls(
                signature,
                completion,
                tool_calls_type,
                reasoning_type,
                parse_value,
                apply_defaults,
            )
            if recovered is not None:
                return recovered
        candidate = repaired if repaired is not None else completion
        try:
            return original(self, signature, candidate)
        except parse_error:
            recovered = _recover_tool_calls(
                signature,
                completion,
                tool_calls_type,
                reasoning_type,
                parse_value,
                apply_defaults,
            )
            if recovered is None and candidate != completion:
                recovered = _recover_tool_calls(
                    signature,
                    candidate,
                    tool_calls_type,
                    reasoning_type,
                    parse_value,
                    apply_defaults,
                )
            if recovered is not None:
                return recovered
            raise

    return parse


def install_adapter_parse_compat() -> None:
    """Patch standard DSPy adapter parsers once for recoverable output shapes."""
    global _INSTALLED
    if _INSTALLED:
        return
    try:
        from dspy.adapters.chat_adapter import ChatAdapter
        from dspy.adapters.json_adapter import JSONAdapter
        from dspy.adapters.types.reasoning import Reasoning
        from dspy.adapters.types.tool import ToolCalls
        from dspy.adapters.utils import apply_output_field_defaults, parse_value
        from dspy.adapters.xml_adapter import XMLAdapter
        from dspy.utils.exceptions import AdapterParseError
    except ImportError:  # pragma: no cover - dspy is a required dependency
        return
    for cls in (ChatAdapter, JSONAdapter, XMLAdapter):
        original = getattr(cls, "parse", None)
        if original is None or getattr(
            original, "__dspy_agent_tools_parse_compat__", False
        ):
            continue
        wrapped = _wrap_parse(
            original,
            AdapterParseError,
            is_xml=cls is XMLAdapter,
            tool_calls_type=ToolCalls,
            reasoning_type=Reasoning,
            parse_value=parse_value,
            apply_defaults=apply_output_field_defaults,
        )
        wrapped.__dspy_agent_tools_parse_compat__ = True
        cast(Any, cls).parse = wrapped
    _INSTALLED = True
