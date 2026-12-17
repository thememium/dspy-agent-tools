"""DSPy module base class for DBOS durable objects.

``DurableDSPyModule`` combines DBOS's durable object state and workflow model
with DSPy's module interface. A concrete subclass is decorated with
``@DBOS.durable_object(name)``, builds its DSPy program in ``__init__``, and
implements ``forward`` as a DBOS workflow. Steps isolate LM and tool calls.

Importing this module registers a ``copyreg`` reducer for DSPy signature
metaclasses so DBOS's pickle serializer can checkpoint predictions whose
completions embed dynamically generated signatures.
"""

from __future__ import annotations

import copyreg
import importlib
from typing import Any

try:
    import dspy
    from dspy.signatures.signature import SignatureMeta, make_signature
except ImportError as exc:  # pragma: no cover - depends on the environment
    raise ImportError(
        "DurableDSPyModule requires DSPy. Install it with "
        '`uv add "dspy-agent-tools[dbos]"`.'
    ) from exc

try:
    from dbos import DurableObject
except ImportError as exc:  # pragma: no cover - depends on the environment
    raise ImportError(
        "DurableDSPyModule requires DBOS 3.8 or newer. Install it with "
        '`uv add "dspy-agent-tools[dbos]"`.'
    ) from exc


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


class DurableDSPyModule(DurableObject, dspy.Module):
    """Base for a class that is both a DBOS durable object and a DSPy module.

    Decorate the concrete subclass with ``@Durable.durable_object(name)`` and
    build the program in its ``__init__`` after calling ``super().__init__()``.

    Two usage modes are supported:

    - **Standalone durable object**: decorate ``forward`` with
      ``@DBOS.workflow()`` and call ``Class.ref(object_id)(...)``. Put LM/tool
      work in ``@DBOS.step()`` methods for individual checkpoints.
    - **Combined with Durable**: obtain the instance with
      ``Class.ref(object_id)`` and wrap it with ``Durable(instance, name=...)``.
      Durable owns the workflow and automatically checkpoints predictors,
      tools, and durable-object state operations in that same workflow. If
      ``forward`` or ``aforward`` is decorated with ``@Durable.workflow()`` or
      ``@DBOS.workflow()``, the wrapper is unwrapped so it still runs in the
      same workflow instead of nesting a child workflow.
    """

    def __init__(self) -> None:
        DurableObject.__init__(self)
        dspy.Module.__init__(self)


__all__ = ["DurableDSPyModule"]
