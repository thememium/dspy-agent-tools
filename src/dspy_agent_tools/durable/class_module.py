"""DSPy module base class for DBOS class workflows."""

from __future__ import annotations

try:
    import dspy

    from ._dspy import _DurableModuleMeta
except ImportError as exc:  # pragma: no cover - depends on the environment
    raise ImportError(
        "DurableClassModule requires DSPy. Install it with "
        '`uv add "dspy-agent-tools[dbos]"`.'
    ) from exc

try:
    from dbos import DBOSConfiguredInstance
except ImportError as exc:  # pragma: no cover - depends on the environment
    raise ImportError(
        "DurableClassModule requires DBOS. Install it with "
        '`uv add "dspy-agent-tools[dbos]"`.'
    ) from exc


class DurableClassModule(
    DBOSConfiguredInstance, dspy.Module, metaclass=_DurableModuleMeta
):
    """Base for a DSPy module whose instance methods are DBOS class workflows.

    Decorate the concrete subclass with ``@DBOS.dbos_class()``, construct every
    instance before ``DBOS.launch()``, and give each instance a unique
    ``config_name``. Implement workflow methods as ``@DBOS.workflow()`` instance
    methods and put LM/tool work in ``@DBOS.step()`` methods.

    Importing this module registers the same ``SignatureMeta`` pickle reducer
    as :class:`DurableObjectModule` so DBOS can checkpoint ``dspy.Prediction``
    values with dynamic signatures.
    """

    def __init__(self, config_name: str = "default") -> None:
        DBOSConfiguredInstance.__init__(self, config_name=config_name)
        dspy.Module.__init__(self)


__all__ = ["DurableClassModule"]
