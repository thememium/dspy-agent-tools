"""Render memory records as readable text or JSON-safe dictionaries."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from typing import Any


def record_data(record: Any) -> dict[str, Any]:
    """Return one memory record as a JSON-serializable dict."""
    if isinstance(record, Mapping):
        return dict(record)
    model_dump = getattr(record, "model_dump", None)
    if callable(model_dump):
        return dict(model_dump(mode="json"))
    legacy_dump = getattr(record, "dict", None)
    if callable(legacy_dump):
        return dict(legacy_dump())
    return dict(vars(record))


def records_data(records: Sequence[Any]) -> list[dict[str, Any]]:
    return [record_data(record) for record in records]


def _score_text(score: Any) -> str | None:
    if score is None or isinstance(score, bool):
        return None
    try:
        return f"{float(score):.2f}"
    except (TypeError, ValueError):
        return None


def _entry_text(
    record: Mapping[str, Any],
    index: int,
    *,
    include_relevance: bool = True,
    include_status: bool = False,
) -> str:
    header = f"[{index}] {record.get('memory_type') or 'memory'}"
    if include_relevance:
        score = _score_text(record.get("relevance_score"))
        if score is not None:
            header += f" | relevance: {score}"
    if include_status and record.get("is_active") is not None:
        header += " | active" if record.get("is_active") else " | inactive"
    lines = [header, f"ID: {record.get('id', '')}"]
    replaces_id = record.get("replaces_id")
    if replaces_id:
        lines.append(f"Replaces: {replaces_id}")
    content = record.get("content")
    if content is not None:
        lines.append(str(content))
    return "\n".join(lines)


def render_records(
    records: Sequence[Any],
    *,
    heading: str = "Found",
    empty: str = "No memories found.",
) -> str:
    data = records_data(records)
    if not data:
        return empty
    count = len(data)
    noun = "memory" if count == 1 else "memories"
    lines = [f"{heading} {count} {noun}", ""]
    for index, record in enumerate(data, 1):
        if index > 1:
            lines.append("")
        lines.append(_entry_text(record, index))
    return "\n".join(lines)


def render_record(record: Any) -> str:
    data = record_data(record)
    lines = [
        f"Type: {data.get('memory_type') or 'memory'}",
        f"ID: {data.get('id', '')}",
    ]
    score = _score_text(data.get("relevance_score"))
    if score is not None:
        lines.append(f"Relevance: {score}")
    content = data.get("content")
    if content is not None:
        lines.append(str(content))
    metadata = data.get("metadata")
    if metadata:
        lines.append(
            "Metadata: " + json.dumps(metadata, ensure_ascii=False, sort_keys=True)
        )
    scope = data.get("scope")
    if scope:
        lines.append("Scope: " + json.dumps(scope, ensure_ascii=False, sort_keys=True))
    replaces_id = data.get("replaces_id")
    if replaces_id:
        lines.append(f"Replaces: {replaces_id}")
    if data.get("is_active") is False:
        lines.append("Status: inactive")
    return "\n".join(lines)


def render_history(records: Sequence[Any], memory_id: str) -> str:
    data = records_data(records)
    if not data:
        return f"No memory history found for {memory_id}."
    lines = [f"History for {memory_id} ({len(data)} versions)", ""]
    for index, record in enumerate(data, 1):
        if index > 1:
            lines.append("")
        lines.append(
            _entry_text(
                record,
                index,
                include_relevance=False,
                include_status=True,
            )
        )
    return "\n".join(lines)


def not_found_text(memory_id: str) -> str:
    return f"Memory not found: {memory_id}"


def deleted_text(memory_id: str) -> str:
    return f"Deleted memory {memory_id}"
