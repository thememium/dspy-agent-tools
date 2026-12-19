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

import asyncio
import copyreg
import functools
import importlib
from collections.abc import Callable, Iterable, Mapping
from typing import TYPE_CHECKING, Any, ClassVar, Never, ParamSpec, TypeVar, cast

try:
    import dspy
    from dspy.signatures.signature import SignatureMeta, make_signature
except ImportError as exc:  # pragma: no cover - depends on the environment
    raise ImportError(
        "DurableDSPyModule requires DSPy. Install it with "
        '`uv add "dspy-agent-tools[dbos]"`.'
    ) from exc

try:
    from dbos import DurableObject, DurableObjectState, WorkflowSerializationFormat
except ImportError as exc:  # pragma: no cover - depends on the environment
    raise ImportError(
        "DurableDSPyModule requires DBOS 3.8 or newer. Install it with "
        '`uv add "dspy-agent-tools[dbos]"`.'
    ) from exc

_P = ParamSpec("_P")
_T = TypeVar("_T", bound="DurableDSPyModule")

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


class _AsyncSafeState:
    """Proxy for durable-object state that also accepts sync calls in asyncio."""

    def __init__(self, state: DurableObjectState) -> None:
        self._state = state

    @staticmethod
    def _in_loop() -> bool:
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            return False
        return True

    def _run(self, method: str, *args: Any, **kwargs: Any) -> Any:
        from .tool import run_coroutine

        return run_coroutine(getattr(self._state, method)(*args, **kwargs))

    def get(self, key: str, default: Any = None) -> Any:
        if self._in_loop():
            return self._run("get_async", key, default)
        return self._state.get(key, default)

    def set(
        self,
        key: str,
        value: Any,
        *,
        serialization_type: WorkflowSerializationFormat = WorkflowSerializationFormat.DEFAULT,
    ) -> None:
        if self._in_loop():
            self._run("set_async", key, value, serialization_type=serialization_type)
            return
        self._state.set(key, value, serialization_type=serialization_type)

    def get_many(self, keys: Iterable[str]) -> dict[str, Any]:
        if self._in_loop():
            return self._run("get_many_async", keys)
        return self._state.get_many(keys)

    def set_many(
        self,
        values: Mapping[str, Any],
        *,
        serialization_type: WorkflowSerializationFormat = WorkflowSerializationFormat.DEFAULT,
    ) -> None:
        if self._in_loop():
            self._run("set_many_async", values, serialization_type=serialization_type)
            return
        self._state.set_many(values, serialization_type=serialization_type)

    def clear(self, key: str) -> None:
        if self._in_loop():
            self._run("clear_async", key)
            return
        self._state.clear(key)

    def clear_all(self) -> None:
        if self._in_loop():
            self._run("clear_all_async")
            return
        self._state.clear_all()

    def keys(self) -> list[str]:
        if self._in_loop():
            return self._run("keys_async")
        return self._state.keys()

    async def get_async(self, key: str, default: Any = None) -> Any:
        return await self._state.get_async(key, default)

    async def set_async(
        self,
        key: str,
        value: Any,
        *,
        serialization_type: WorkflowSerializationFormat = WorkflowSerializationFormat.DEFAULT,
    ) -> None:
        await self._state.set_async(key, value, serialization_type=serialization_type)

    async def get_many_async(self, keys: Iterable[str]) -> dict[str, Any]:
        return await self._state.get_many_async(keys)

    async def set_many_async(
        self,
        values: Mapping[str, Any],
        *,
        serialization_type: WorkflowSerializationFormat = WorkflowSerializationFormat.DEFAULT,
    ) -> None:
        await self._state.set_many_async(values, serialization_type=serialization_type)

    async def clear_async(self, key: str) -> None:
        await self._state.clear_async(key)

    async def clear_all_async(self) -> None:
        await self._state.clear_all_async()

    async def keys_async(self) -> list[str]:
        return await self._state.keys_async()

    def __getattr__(self, name: str) -> Any:
        return getattr(self._state, name)


class DurableDSPyModule(DurableObject, dspy.Module, metaclass=_DurableModuleMeta):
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
      same workflow instead of nesting a child workflow. In async ``aforward``
      methods, both async state methods and synchronous ``state.get/set``-style
      calls are supported.

    Constructor arguments can be passed through ``Class.ref(object_id, *args,
    **kwargs)``. They are cached per class and object ID and replayed when DBOS
    rebuilds the object in the same process. A new process must supply the
    same arguments again before DBOS rebuilds the object.
    """

    _ref_init_args: ClassVar[
        dict[tuple[type[Any], str], tuple[tuple[Any, ...], dict[str, Any]]]
    ] = {}

    if TYPE_CHECKING:
        # DurableObject.__new__(*args, **kwargs) makes every subclass callable
        # with arbitrary arguments, which hides the subclass __init__ signature
        # from constructor checking and from ref()'s ParamSpec inference.
        __new__: Any

    def __init__(self) -> None:
        DurableObject.__init__(self)
        dspy.Module.__init__(self)

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        original_init = cls.__init__
        if original_init is DurableDSPyModule.__init__ or getattr(
            original_init, "__durable_ref_wrapped__", False
        ):
            return

        @functools.wraps(original_init)
        def __init__(self: Any, *args: Any, **init_kwargs: Any) -> None:
            if args or init_kwargs:
                original_init(self, *args, **init_kwargs)
                return
            if vars(self).get("_durable_ref_initializing", False):
                original_init(self)
                return
            saved = type(self)._ref_init_args.get((type(self), self._dbos_object_id))
            if saved is None:
                original_init(self)
                return
            vars(self)["_durable_ref_initializing"] = True
            try:
                original_init(self, *saved[0], **saved[1])
            finally:
                vars(self).pop("_durable_ref_initializing", None)

        vars(__init__)["__durable_ref_wrapped__"] = True
        cls.__init__ = __init__

    @classmethod  # pyright: ignore[reportArgumentType]
    def ref(
        cls: Callable[_P, _T],
        object_id: str,
        *args: _P.args,
        **kwargs: _P.kwargs,
    ) -> _T:
        """Return the object with ``object_id``, forwarding constructor arguments.

        DBOS reconstructs durable objects with ``ref(object_id)`` and no
        constructor arguments. Arguments passed here are cached per class and
        object ID so that reconstruction during recovery or queue execution in
        the same process reuses them. A new process must supply the same
        arguments again before DBOS rebuilds the object.

        Static type checkers treat the remaining arguments exactly like the
        subclass ``__init__`` parameters.
        """
        owner = cast("type[DurableDSPyModule]", cls)
        if args or kwargs:
            owner._ref_init_args[(owner, object_id)] = (args, kwargs)
        return cast(_T, super(DurableDSPyModule, owner).ref(object_id))

    @property
    def state(self) -> DurableObjectState:
        """Durable object state with async-loop-safe synchronous methods."""
        return cast(DurableObjectState, _AsyncSafeState(self._dbos_state))


__all__ = ["DurableDSPyModule"]
