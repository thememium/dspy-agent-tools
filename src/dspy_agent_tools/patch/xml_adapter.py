"""Tolerate repeated non-list output fields emitted by XML models.

DSPy 3.5's XMLAdapter rejects repeated elements for non-list output fields, so a
model that writes the next ReAct turn in the same response (a ``<tool_calls>``
or ``<next_thought>`` block for the current step followed by another for the
next step) makes the whole response unparseable.  Like ``ChatAdapter`` for
duplicate text field headers, keep the first block and discard the later ones.
"""

from __future__ import annotations

import functools
import re
from typing import Any, cast, get_args, get_origin

#: Output annotations whose values are serialized as repeated XML elements.
_LIST_ORIGINS = (list, tuple, set, frozenset)
_INSTALLED = False


def _block_pattern(name: str) -> re.Pattern[str]:
    escaped = re.escape(name)
    return re.compile(
        rf"<{escaped}(?:\s+key=(?:\"[^\"]*\"|'[^']*'))?\s*>.*?</{escaped}\s*>",
        re.DOTALL,
    )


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


def _keep_first_field_blocks(completion: str, names: list[str]) -> str | None:
    """Drop later ``<field>...</field>`` blocks for each name, keeping the first."""
    text = completion
    changed = False
    for name in names:
        matches = list(_block_pattern(name).finditer(text))
        if len(matches) < 2:
            continue
        parts = [text[: matches[0].end()]]
        last = matches[0].end()
        for match in matches[1:]:
            parts.append(text[last : match.start()])
            last = match.end()
        parts.append(text[last:])
        text = "".join(parts)
        changed = True
    return text if changed else None


def install_xml_adapter_repeated_fields_compat() -> None:
    """Patch ``XMLAdapter.parse`` once to keep the first repeated output field."""
    global _INSTALLED
    if _INSTALLED:
        return
    try:
        from dspy.adapters.xml_adapter import XMLAdapter
        from dspy.utils.exceptions import AdapterParseError
    except ImportError:  # pragma: no cover - dspy is a required dependency
        return
    original: Any = XMLAdapter.parse
    if getattr(original, "__dspy_agent_tools_repeated_fields__", False):
        _INSTALLED = True
        return

    @functools.wraps(original)
    def parse(self: Any, signature: Any, completion: str) -> Any:
        try:
            return original(self, signature, completion)
        except AdapterParseError:
            repaired = _keep_first_field_blocks(
                completion, _non_list_output_fields(signature)
            )
            if repaired is not None:
                return original(self, signature, repaired)
            raise

    cast(Any, parse).__dspy_agent_tools_repeated_fields__ = True
    cast(Any, XMLAdapter).parse = parse
    _INSTALLED = True
