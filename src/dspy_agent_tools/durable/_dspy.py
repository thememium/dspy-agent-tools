"""Shared DSPy helpers for durable module base classes."""

from __future__ import annotations

import copyreg
import importlib
from typing import TYPE_CHECKING, Any, Never

import dspy
from dspy.signatures.signature import SignatureMeta, make_signature

if TYPE_CHECKING:
    from dspy.primitives.module import ProgramMeta

    class _DurableModuleMeta(ProgramMeta):
        # ProgramMeta.__call__(*args, **kwargs) hides subclass __init__
        # signatures from constructors and from ref()'s ParamSpec inference.
        __call__: Never  # type: ignore[override]

else:
    _DurableModuleMeta = type(dspy.Module)


def _resolve_importable_signature(
    module_name: str, qualname: str
) -> type[dspy.Signature]:
    obj: Any = importlib.import_module(module_name)
    for part in qualname.split("."):
        obj = getattr(obj, part)
    return obj


def _rebuild_dynamic_signature(
    fields: dict[str, Any],
    instructions: str | None,
    name: str,
) -> type[dspy.Signature]:
    return make_signature(fields, instructions, signature_name=name)


def _reduce_dspy_signature(
    cls: SignatureMeta,
) -> tuple[Any, tuple[Any, ...]]:
    """Pickle a Signature class by reference, rebuilding dynamically built ones.

    DSPy builds predictor signatures dynamically (e.g. ``StringSignature``), so a
    dynamic Signature class cannot be pickled by reference. DBOS checkpoints
    workflow/step values (including Predictions, whose ``Completions`` embed the
    predictor's Signature) with pickle. Importable signatures keep their class
    identity; dynamic ones are rebuilt from their fields and instructions.
    """
    try:
        resolved = _resolve_importable_signature(cls.__module__, cls.__qualname__)
    except (ImportError, AttributeError):
        resolved = None
    if resolved is cls:
        return (_resolve_importable_signature, (cls.__module__, cls.__qualname__))
    signature_cls: Any = cls
    return (
        _rebuild_dynamic_signature,
        (
            dict(signature_cls.model_fields),
            signature_cls.instructions,
            signature_cls.__name__,
        ),
    )


copyreg.pickle(SignatureMeta, _reduce_dspy_signature)
