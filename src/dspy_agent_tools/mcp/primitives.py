"""Normalized MCP prompts, resources, and URI-template helpers."""

from __future__ import annotations

import base64
import re
from dataclasses import dataclass
from typing import Any
from urllib.parse import quote


@dataclass(frozen=True, slots=True)
class MCPPromptArgument:
    """One argument accepted by an MCP prompt."""

    name: str
    title: str | None = None
    description: str | None = None
    required: bool = False


@dataclass(frozen=True, slots=True)
class MCPPrompt:
    """Metadata for one advertised MCP prompt."""

    name: str
    title: str | None = None
    description: str | None = None
    arguments: tuple[MCPPromptArgument, ...] = ()


@dataclass(frozen=True, slots=True)
class MCPResource:
    """Metadata for one advertised static MCP resource."""

    name: str
    uri: str
    title: str | None = None
    description: str | None = None
    mime_type: str | None = None
    size: int | None = None


@dataclass(frozen=True, slots=True)
class MCPResourceTemplate:
    """Metadata for one advertised MCP resource template."""

    name: str
    uri_template: str
    title: str | None = None
    description: str | None = None
    mime_type: str | None = None


@dataclass(frozen=True, slots=True)
class MCPPromptMessage:
    """One rendered message from an MCP prompt."""

    role: str
    content: str | dict[str, Any]


@dataclass(frozen=True, slots=True)
class MCPPromptResult:
    """Rendered messages for one MCP prompt."""

    messages: tuple[MCPPromptMessage, ...] = ()
    description: str | None = None

    @property
    def text(self) -> str | None:
        """The single text message's content, when there is exactly one."""
        if len(self.messages) == 1 and isinstance(self.messages[0].content, str):
            return self.messages[0].content
        return None


@dataclass(frozen=True, slots=True)
class MCPResourceContent:
    """One content item returned by an MCP resource read."""

    uri: str
    mime_type: str | None = None
    text: str | None = None
    blob: bytes | None = None


@dataclass(frozen=True, slots=True)
class MCPResourceResult:
    """Contents returned by one MCP resource read."""

    contents: tuple[MCPResourceContent, ...] = ()

    @property
    def text(self) -> str | None:
        """The single text content, when the result has exactly one text item."""
        if len(self.contents) == 1 and self.contents[0].text is not None:
            return self.contents[0].text
        return None


def _field(value: Any, *names: str, default: Any = None) -> Any:
    """Read the first present attribute among snake_case and camelCase names."""
    for name in names:
        if hasattr(value, name):
            return getattr(value, name)
    return default


def _content(value: Any) -> str | dict[str, Any]:
    """Normalize one MCP content block for prompt messages."""
    if isinstance(value, str):
        return value
    if isinstance(value, dict):
        return value
    text = getattr(value, "text", None)
    if isinstance(text, str):
        return text
    dump = getattr(value, "model_dump", None)
    if callable(dump):
        return dump(mode="json", by_alias=True, exclude_none=True)
    return {"type": getattr(value, "type", type(value).__name__)}


def prompt_from_mcp(value: Any) -> MCPPrompt:
    """Normalize an SDK prompt definition."""
    arguments = tuple(
        MCPPromptArgument(
            name=str(_field(argument, "name", default="")),
            title=_field(argument, "title"),
            description=_field(argument, "description"),
            required=bool(_field(argument, "required", default=False)),
        )
        for argument in (_field(value, "arguments", default=None) or ())
    )
    return MCPPrompt(
        name=str(_field(value, "name", default="")),
        title=_field(value, "title"),
        description=_field(value, "description"),
        arguments=arguments,
    )


def resource_from_mcp(value: Any) -> MCPResource:
    """Normalize an SDK static resource definition."""
    return MCPResource(
        name=str(_field(value, "name", default="")),
        uri=str(_field(value, "uri", default="")),
        title=_field(value, "title"),
        description=_field(value, "description"),
        mime_type=_field(value, "mime_type", "mimeType"),
        size=_field(value, "size"),
    )


def resource_template_from_mcp(value: Any) -> MCPResourceTemplate:
    """Normalize an SDK resource template definition."""
    return MCPResourceTemplate(
        name=str(_field(value, "name", default="")),
        uri_template=str(_field(value, "uri_template", "uriTemplate", default="")),
        title=_field(value, "title"),
        description=_field(value, "description"),
        mime_type=_field(value, "mime_type", "mimeType"),
    )


def prompt_result_from_mcp(value: Any) -> MCPPromptResult:
    """Normalize an SDK prompt result."""
    messages = tuple(
        MCPPromptMessage(
            role=str(_field(message, "role", default="")),
            content=_content(_field(message, "content")),
        )
        for message in (_field(value, "messages", default=None) or ())
    )
    return MCPPromptResult(
        messages=messages,
        description=_field(value, "description"),
    )


def resource_result_from_mcp(value: Any) -> MCPResourceResult:
    """Normalize an SDK resource read result."""
    contents: list[MCPResourceContent] = []
    for item in _field(value, "contents", default=None) or ():
        text = _field(item, "text")
        blob = _field(item, "blob")
        if isinstance(blob, str):
            blob = base64.b64decode(blob)
        contents.append(
            MCPResourceContent(
                uri=str(_field(item, "uri", default="")),
                mime_type=_field(item, "mime_type", "mimeType"),
                text=text if isinstance(text, str) else None,
                blob=blob if isinstance(blob, bytes) else None,
            )
        )
    return MCPResourceResult(contents=tuple(contents))


def prompt_value(result: MCPPromptResult) -> Any:
    """The value an agent-facing tool returns for a rendered prompt."""
    if len(result.messages) == 1 and isinstance(result.messages[0].content, str):
        return result.messages[0].content
    return [
        {"role": message.role, "content": message.content}
        for message in result.messages
    ]


def resource_value(result: MCPResourceResult) -> Any:
    """The value an agent-facing tool returns for a resource read."""
    values = [
        content.text if content.text is not None else content.blob
        for content in result.contents
    ]
    if not values:
        return None
    return values[0] if len(values) == 1 else values


def prompt_schema(prompt: MCPPrompt) -> dict[str, Any]:
    """Build the JSON input schema for an MCP prompt tool."""
    properties: dict[str, Any] = {}
    required: list[str] = []
    for argument in prompt.arguments:
        spec: dict[str, Any] = {"type": "string"}
        if argument.description:
            spec["description"] = argument.description
        properties[argument.name] = spec
        if argument.required:
            required.append(argument.name)
    return _object_schema(properties, required)


def template_schema(template: str) -> dict[str, Any]:
    """Build the JSON input schema for an MCP resource template tool."""
    properties: dict[str, Any] = {}
    required: list[str] = []
    for name, is_required in template_variables(template):
        properties[name] = {"type": "string"}
        if is_required:
            required.append(name)
    return _object_schema(properties, required)


def _object_schema(properties: dict[str, Any], required: list[str]) -> dict[str, Any]:
    return {
        "type": "object",
        "properties": properties,
        "required": required,
        "additionalProperties": False,
    }


_EXPRESSION = re.compile(r"\{([^{}]*)\}")
_OPERATORS = "+#./;?&"
_QUERY_OPERATORS = ("?", "&")
_UNRESERVED_SAFE = "-._~"
_RESERVED_SAFE = "-._~:/?#[]@!$&'()*+,;=%"


@dataclass(frozen=True, slots=True)
class _TemplateExpression:
    operator: str
    variables: tuple[tuple[str, int | None], ...]


def _parse_template(template: str) -> list[str | _TemplateExpression]:
    parts: list[str | _TemplateExpression] = []
    position = 0
    for match in _EXPRESSION.finditer(template):
        if match.start() > position:
            parts.append(template[position : match.start()])
        body = match.group(1)
        operator = body[0] if body and body[0] in _OPERATORS else ""
        if operator:
            body = body[1:]
        variables: list[tuple[str, int | None]] = []
        for raw in body.split(","):
            spec = raw.strip()
            if not spec:
                continue
            prefix = None
            if spec.endswith("*"):
                spec = spec[:-1]
            elif ":" in spec:
                name, _, count = spec.partition(":")
                if count.isdigit():
                    prefix = int(count)
                    spec = name
            variables.append((spec, prefix))
        parts.append(_TemplateExpression(operator, tuple(variables)))
        position = match.end()
    if position < len(template):
        parts.append(template[position:])
    return parts


def template_variables(template: str) -> tuple[tuple[str, bool], ...]:
    """Variable names in template order, each paired with whether it is required."""
    found: dict[str, bool] = {}
    for part in _parse_template(template):
        if isinstance(part, _TemplateExpression):
            required = part.operator not in _QUERY_OPERATORS
            for name, _prefix in part.variables:
                found[name] = found.get(name, False) or required
    return tuple(found.items())


def expand_uri_template(template: str, values: dict[str, Any]) -> str:
    """Expand an RFC 6570 URI template with scalar values."""
    expanded: list[str] = []
    for part in _parse_template(template):
        if isinstance(part, str):
            expanded.append(part)
        else:
            expanded.append(_expand_expression(part, values))
    return "".join(expanded)


def _expand_expression(expression: _TemplateExpression, values: dict[str, Any]) -> str:
    operator = expression.operator
    reserved = operator in ("+", "#")
    prefix = {
        "": "",
        "+": "",
        "#": "#",
        ".": ".",
        "/": "/",
        ";": ";",
        "?": "?",
        "&": "&",
    }[operator]
    separator = {
        "": ",",
        "+": ",",
        "#": ",",
        ".": ".",
        "/": "/",
        ";": ";",
        "?": "&",
        "&": "&",
    }[operator]
    items: list[str] = []
    for name, count in expression.variables:
        value = values.get(name)
        if value is None:
            continue
        text = str(value)
        if count is not None:
            text = text[:count]
        encoded = quote(text, safe=_RESERVED_SAFE if reserved else _UNRESERVED_SAFE)
        if operator in (";", "?", "&"):
            if operator == ";" and not encoded:
                items.append(name)
            else:
                items.append(f"{name}={encoded}")
        else:
            items.append(encoded)
    if not items:
        return ""
    return prefix + separator.join(items)


def uri_matches_template(template: str, uri: str) -> bool:
    """Whether ``uri`` could be an instance of ``template``."""
    pattern = "".join(
        re.escape(part) if isinstance(part, str) else ".*"
        for part in _parse_template(template)
    )
    return re.fullmatch(pattern, uri) is not None
