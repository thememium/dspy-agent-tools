"""Durable wrappers for DSPy agents and arbitrary Python callables."""

from __future__ import annotations

import copy
import functools
import importlib
import inspect
import logging
from collections.abc import Callable, Coroutine, Iterable, Mapping, Sequence
from contextlib import ExitStack
from datetime import datetime
from typing import (
    TYPE_CHECKING,
    Any,
    Generic,
    Literal,
    NoReturn,
    ParamSpec,
    TypeVar,
    overload,
)

from ..spec import spec_of
from ._dbos import dbos_version as installed_dbos_version
from ._dbos import load_dbos
from ._tracing import set_span_attributes
from .context import (
    check_pause,
    check_pause_async,
    current_facade_agent,
    current_operation_id,
    emit,
    facade_agent_scope,
    in_workflow,
    in_workflow_body,
    next_operation_id,
    operation_scope,
    set_workflow_event,
    workflow_state,
)
from .events import EventType
from .exceptions import (
    AgentExecutionError,
    DuplicateAgentName,
    DurableError,
    NotInWorkflow,
)
from .runtime import runtime
from .schedule import (
    Schedule,
    ScheduleConflict,
    apply_entries,
    apply_entries_async,
    merge_context,
    pick_option,
    register,
    register_entry,
    register_entry_async,
)
from .tool import (
    _running_loop,
    call_tool,
    call_tool_async,
    checkpoint_value,
    is_durable_tool,
    is_workflow_tool,
    jsonable,
    mark_workflow_tool,
    summarize,
    tool_name,
    unwrap_workflow_method,
    wrap_tool,
)

if TYPE_CHECKING:
    import dbos as _dbos_module
    from dbos import (
        DBOSClient,
        Debouncer,
        DurableObject,
        EnqueueOptions,
        Queue,
        StepOptions,
        WorkflowHandle,
        WorkflowHandleAsync,
        WorkflowSerializationFormat,
    )
    from dbos._context import StepStatus as _StepStatus
    from dspy import Module, Tool

    from .function import DurableFunction
    from .run import Run

logger = logging.getLogger(__name__)

_F = TypeVar("_F", bound=Callable[..., Any])
_P = ParamSpec("_P")
_R = TypeVar("_R")
_DO = TypeVar("_DO", bound="DurableObject")

_AGENTS: dict[str, DurableAgent] = {}
_AUTO_COUNTS: dict[str, int] = {}
_INTERNAL_TOOLS = frozenset({"finish", "submit"})
_LLM_CHECKPOINT = "__durable_llm_checkpoint__"


def _is_dspy_module(value: Any) -> bool:
    try:
        import dspy
    except ImportError:  # pragma: no cover - depends on the environment
        return False
    return isinstance(value, dspy.Module)


def _auto_name(agent: Any) -> str:
    base = f"{type(agent).__module__}.{type(agent).__qualname__}"
    count = _AUTO_COUNTS.get(base, 0) + 1
    _AUTO_COUNTS[base] = count
    return base if count == 1 else f"{base}#{count}"


def _auto_factory_name(factory: Any) -> str:
    name = getattr(factory, "__qualname__", getattr(factory, "__name__", "factory"))
    base = f"{getattr(factory, '__module__', 'function')}.{name}"
    count = _AUTO_COUNTS.get(base, 0) + 1
    _AUTO_COUNTS[base] = count
    return base if count == 1 else f"{base}#{count}"


def _factory_requires_args(params: Mapping[str, inspect.Parameter]) -> bool:
    return any(
        parameter.default is inspect.Parameter.empty
        and parameter.kind
        in (
            inspect.Parameter.POSITIONAL_ONLY,
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
            inspect.Parameter.KEYWORD_ONLY,
        )
        for parameter in params.values()
    )


def _workflow_name(agent_name: str, version: str | None = None) -> str:
    base = f"dspy-agent:{agent_name}"
    return f"{base}@{version}" if version else base


def _submodules(module: Any) -> list[Any]:
    """Return every DSPy submodule, including the root, for instrumentation."""
    named = getattr(module, "named_sub_modules", None)
    if callable(named):
        return [submodule for _, submodule in named()]
    return [module]


def _module_call_target(module: Any) -> Any | None:
    """Resolve a callable that bypasses an outer workflow wrapper on forward.

    A ``DurableObjectModule`` can decorate ``forward``/``aforward`` with a DBOS
    workflow or a ``Durable.workflow`` wrapper for standalone durable-object
    use. When wrapped with ``Durable(...)``, call the plain underlying method so
    the Durable workflow owns the run instead of starting a nested workflow.
    """
    method = "forward"
    class_attr = inspect.getattr_static(type(module), method, None)
    if class_attr is None:
        method = "aforward"
        class_attr = inspect.getattr_static(type(module), method, None)
    if class_attr is None:
        return None
    from .function import DurableFunction

    if isinstance(class_attr, DurableFunction):
        function = class_attr.function
        if hasattr(function, "__get__"):
            return function.__get__(module, type(module))
        return function
    bound = getattr(module, method, None)
    if bound is None:
        return None
    plain = unwrap_workflow_method(bound)
    if plain is not None:
        return plain
    return bound if method == "aforward" else None


def _step_options(
    name: str,
    retries: int,
    retry_on: Callable[[BaseException], bool] | None = None,
) -> StepOptions:
    from dbos import StepOptions

    return StepOptions(
        name=name,
        retries_allowed=retries > 0,
        max_attempts=retries + 1,
        should_retry=retry_on,
    )


def _callbacks(value: Any) -> list[Callable[..., Any]]:
    if value is None:
        return []
    if callable(value):
        return [value]
    return list(value)


def _add_unique(callbacks: list[Callable[..., Any]], callback: Any) -> None:
    if callable(callback) and all(existing is not callback for existing in callbacks):
        callbacks.append(callback)


def _agent_for_name(name: str) -> DurableAgent | None:
    direct = _AGENTS.get(name)
    if direct is not None:
        return direct
    prefix = f"{name}@"
    return next(
        (agent for key, agent in _AGENTS.items() if key.startswith(prefix)),
        None,
    )


class DurableAgent:
    """A DSPy module whose predictions and tool calls are checkpointed.

    Example:
        >>> import dspy
        >>> from dspy_agent_tools import Durable
        >>> agent = Durable(
        ...     dspy.ReAct("question -> answer", tools=[]),
        ...     name="researcher",
        ... )
        >>> result = agent(question="What is new in DBOS?")
        >>> result.answer
    """

    def __init__(
        self,
        module: Module | None = None,
        *,
        factory: Callable[..., Module] | None = None,
        name: str | None = None,
        version: str | None = None,
        tenant: str | None = None,
        queue: str | None = None,
        retries: int = 0,
        retry_on: Callable[[BaseException], bool] | None = None,
        approvals: Iterable[Any] | None = None,
        lm: Any = None,
        recover: Any = None,
        verbose: bool | None = None,
    ) -> None:
        if module is None and factory is None:
            raise TypeError("Durable() requires a dspy.Module or a factory")
        if module is not None and factory is not None:
            raise TypeError("pass either a dspy.Module or factory=..., not both")
        factory_params: dict[str, inspect.Parameter] = {}
        if factory is not None:
            try:
                factory_params = dict(inspect.signature(factory).parameters)
            except (TypeError, ValueError):
                factory_params = {}
            module = None if _factory_requires_args(factory_params) else factory()
        if module is not None and not _is_dspy_module(module):
            raise TypeError(
                f"Durable() expected a dspy.Module or a callable, got "
                f"{type(module).__name__}"
            )
        assert module is not None or factory is not None
        load_dbos()
        if verbose is not None:
            runtime().set_verbose(verbose)
        self.module = module
        self._factory = factory
        self._factory_params = factory_params
        self.name = name or (
            _auto_name(module) if module is not None else _auto_factory_name(factory)
        )
        self.version = version
        self.tenant = tenant
        self.queue = queue
        self.retries = max(0, int(retries))
        self.retry_on = retry_on
        self._lm = lm
        self._approval_names = {tool_name(item) for item in (approvals or ())}
        self._approval_targets = tuple(approvals or ())
        self._base_recover_callbacks = _callbacks(recover)

        if module is not None:
            owner = getattr(module, "__durable_agent__", None)
            if owner is not None and owner != self.name:
                raise DurableError(
                    f"this module is already wrapped as {owner!r}; wrap each agent once"
                )
            vars(module)["__durable_agent__"] = self.name

        key = f"{self.name}@{self.version}" if self.version else self.name
        existing = _AGENTS.get(key)
        if existing is not None and existing is not self:
            raise DuplicateAgentName(
                f"a durable agent named {self.name!r} already exists; choose a "
                "stable, unique name=... for each agent"
            )
        _AGENTS[key] = self

        if module is not None:
            self._instrument(module)
        self._register_workflows()
        if queue:
            runtime().register_queue(queue)

    def _split_factory_inputs(
        self, inputs: Mapping[str, Any]
    ) -> tuple[tuple[Any, ...], dict[str, Any], dict[str, Any]]:
        if self._factory is None or not self._factory_params:
            return (), {}, dict(inputs)
        positional: list[Any] = []
        keywords: dict[str, Any] = {}
        consumed: set[str] = set()
        for name, parameter in self._factory_params.items():
            if parameter.kind is inspect.Parameter.POSITIONAL_ONLY:
                if name in inputs:
                    positional.append(inputs[name])
                    consumed.add(name)
                elif parameter.default is not inspect.Parameter.empty:
                    positional.append(parameter.default)
                else:
                    break
            elif (
                parameter.kind
                in (
                    inspect.Parameter.POSITIONAL_OR_KEYWORD,
                    inspect.Parameter.KEYWORD_ONLY,
                )
                and name in inputs
            ):
                keywords[name] = inputs[name]
                consumed.add(name)
        module_inputs = {
            key: value for key, value in inputs.items() if key not in consumed
        }
        return tuple(positional), keywords, module_inputs

    # ------------------------------------------------------------------
    # Registration and instrumentation
    # ------------------------------------------------------------------
    def _register_workflows(self) -> None:
        from dbos import DBOS

        run_name = _workflow_name(self.name, self.version)
        scheduled_name = f"{run_name}:scheduled"

        @DBOS.workflow(name=run_name)
        def run(**inputs: Any) -> Any:
            return self._execute(**inputs)

        @DBOS.workflow(name=scheduled_name)
        def scheduled(scheduled_at: datetime, context: Any) -> Any:
            return self._execute(**(self._scheduled_inputs(scheduled_at, context)))

        self._run_workflow_name = run_name
        self._scheduled_workflow_name = scheduled_name
        self._run_workflow = run
        self._scheduled_workflow = scheduled

    def _scheduled_inputs(self, scheduled_at: datetime, context: Any) -> dict[str, Any]:
        if context is None:
            context = {}
        if not isinstance(context, Mapping):
            raise DurableError(
                "a scheduled Durable agent context must be a mapping of inputs"
            )
        inputs = dict(context)
        if self.module is None:
            if "scheduled_time" in self._factory_params and (
                "scheduled_time" not in inputs
            ):
                inputs["scheduled_time"] = scheduled_at
            if "scheduled_at" in self._factory_params and (
                "scheduled_at" not in inputs
            ):
                inputs["scheduled_at"] = scheduled_at
            if "context" in self._factory_params and "context" not in inputs:
                inputs["context"] = context
            return inputs
        target = _module_call_target(self.module)
        if target is None:
            target = inspect.getattr_static(type(self.module), "forward", None)
        if target is not None:
            try:
                params = inspect.signature(target).parameters
            except (TypeError, ValueError):
                params = {}
            if "scheduled_time" in params and "scheduled_time" not in inputs:
                inputs["scheduled_time"] = scheduled_at
            if "scheduled_at" in params and "scheduled_at" not in inputs:
                inputs["scheduled_at"] = scheduled_at
            if "context" in params and "context" not in inputs:
                inputs["context"] = context
        return inputs

    def _instrument(self, module: Module | None = None) -> None:
        module = module or self.module
        assert module is not None
        callbacks = list(self._base_recover_callbacks)
        for submodule in _submodules(module):
            self._patch_tools(submodule, callbacks)
            self._patch_rlm_helpers(submodule)
            self._collect_recovery(submodule, callbacks)
            self._configure_rlm_speculation(submodule)
        self._patch_predictors(module)
        vars(module)["__durable_recovery_callbacks__"] = callbacks

    def _patch_predictors(self, module: Module | None = None) -> None:
        module = module or self.module
        assert module is not None
        try:
            predictors = list(module.named_predictors())
        except AttributeError:  # pragma: no cover - non-standard Module
            return
        for path, predictor in predictors:
            if getattr(predictor, "__durable_predictor__", False):
                continue
            self._patch_predictor(predictor, path)

    def _patch_predictor(self, predictor: Any, path: str) -> None:
        # ``inspect.getattr_static`` bypasses DSPy's ``__getattribute__`` hook
        # that warns when ``forward`` is read directly. We bind the function
        # ourselves so instrumenting a module does not emit that warning.
        original = inspect.getattr_static(predictor, "forward")
        bound_forward = (
            original.__get__(predictor, type(predictor))
            if hasattr(original, "__get__")
            else original
        )
        step_name = f"{self.name}:llm:{path}"

        @functools.wraps(bound_forward)
        def forward(*args: Any, **kwargs: Any) -> Any:
            return self._llm_call(bound_forward, path, step_name, args, kwargs)

        predictor.forward = forward

        original_aforward = inspect.getattr_static(predictor, "aforward", None)
        if original_aforward is not None:
            bound_aforward = (
                original_aforward.__get__(predictor, type(predictor))
                if hasattr(original_aforward, "__get__")
                else original_aforward
            )

            @functools.wraps(bound_aforward)
            async def aforward(*args: Any, **kwargs: Any) -> Any:
                return await self._llm_call_async(
                    bound_aforward, path, step_name, args, kwargs
                )

            predictor.aforward = aforward

        vars(predictor)["__durable_predictor__"] = True

    def _patch_tools(
        self, module: Module | None = None, callbacks: list[Any] | None = None
    ) -> None:
        if callbacks is None:
            callbacks = []
        module = module or self.module
        assert module is not None
        # RLM exposes ``tools`` as a read-only property that returns a copy;
        # its mutable mapping is ``_user_tools``. Prefer that backing store so
        # instrumentation does not try to assign through the property.
        for attribute in ("_user_tools", "tools"):
            tools = getattr(module, attribute, None)
            if isinstance(tools, dict):
                break
        else:
            return
        wrapped: dict[str, Any] = {}
        eligible: set[str] = set()
        for name, tool in tools.items():
            catalog = getattr(
                getattr(tool, "func", tool), "__durable_toolbox_catalog__", None
            )
            if isinstance(catalog, dict):
                wrapped[name] = self._wrap_toolbox_tool(tool, catalog, callbacks)
                continue
            if (
                name in _INTERNAL_TOOLS
                or is_workflow_tool(tool)
                or is_durable_tool(tool)
                or is_durable_tool(getattr(tool, "func", None))
                or getattr(getattr(tool, "func", tool), "__human__", None) is not None
            ):
                wrapped[name] = tool
                func = getattr(tool, "func", tool)
                if getattr(func, "__durable_agent_speculative__", False):
                    eligible.add(name)
                continue
            approval = self._approval_for(name, tool)
            wrapped_tool = wrap_tool(
                tool,
                name=name,
                retries=self.retries,
                retry_on=self.retry_on,
                approval=True if approval else None,
            )
            spec = spec_of(tool)
            if spec.speculative and spec.read_only and not approval:
                func = getattr(wrapped_tool, "func", wrapped_tool)
                vars(func)["__durable_agent_speculative__"] = True
                eligible.add(name)
            wrapped[name] = wrapped_tool
        setattr(module, attribute, wrapped)
        vars(module)["__durable_speculative_tools__"] = frozenset(eligible)

    def _wrap_toolbox_tool(
        self, tool: Any, catalog: dict[str, Any], callbacks: list[Any]
    ) -> Any:
        original = tool.func
        for entry in catalog.values():
            _add_unique(
                callbacks,
                getattr(entry.tool.func, "__durable_recover__", None),
            )

        @functools.wraps(original)
        def dispatch(name: str, arguments: dict[str, Any] | None = None) -> Any:
            entry = catalog.get(name)
            if entry is None:
                folded = str(name).casefold()
                entry = next(
                    (item for key, item in catalog.items() if key.casefold() == folded),
                    None,
                )
            if entry is None:
                raise ValueError(f"Unknown tool {name!r}")
            target = entry.tool.func
            args = arguments or {}
            if (
                getattr(target, "__human__", None) is not None
                or is_durable_tool(target)
                or is_workflow_tool(target)
            ):
                return target(**args)
            return call_tool(
                target,
                (),
                args,
                name=entry.name,
                retries=self.retries,
                retry_on=self.retry_on,
            )

        vars(dispatch)["__durable_tool__"] = True
        result = copy.copy(tool)
        result.func = dispatch
        vars(result)["__durable_tool__"] = True
        return result

    def _approval_for(self, name: str, tool: Any) -> bool:
        if name in self._approval_names:
            return True
        function = getattr(tool, "func", tool)
        return any(
            function is target or getattr(target, "func", None) is function
            for target in self._approval_targets
        )

    def _collect_recovery(self, module: Module, callbacks: list[Any]) -> None:
        for attribute in ("_user_tools", "tools"):
            tools = getattr(module, attribute, None)
            if isinstance(tools, dict):
                for tool in tools.values():
                    function = getattr(tool, "func", tool)
                    _add_unique(
                        callbacks,
                        getattr(function, "__durable_recover__", None),
                    )
                return

    def _module_for_run(
        self,
        factory_positional: tuple[Any, ...] = (),
        factory_keywords: Mapping[str, Any] | None = None,
    ) -> Module:
        if self._factory is None:
            assert self.module is not None
            return self.module
        module = self._factory(*factory_positional, **(factory_keywords or {}))
        if not _is_dspy_module(module):
            raise TypeError(
                f"agent factory returned {type(module).__name__}, expected dspy.Module"
            )
        vars(module)["__durable_agent__"] = self.name
        self._instrument(module)
        return module

    def _patch_rlm_helpers(self, module: Module | None = None) -> None:
        module = module or self.module
        assert module is not None
        prepare = getattr(module, "_prepare_execution_tools", None)
        if not callable(prepare) or getattr(module, "__durable_rlm__", False):
            return

        @functools.wraps(prepare)
        def prepare_durable(*args: Any, **kwargs: Any) -> dict[str, Any]:
            tools = prepare(*args, **kwargs)
            for helper in ("llm_query", "llm_query_batched"):
                function = tools.get(helper)
                if function is None or is_durable_tool(function):
                    continue
                if helper == "llm_query_batched":
                    tools[helper] = self._wrap_batched_llm_helper(
                        function, f"{self.name}:llm:{helper}"
                    )
                else:
                    tools[helper] = self._wrap_llm_helper(
                        function, f"{self.name}:llm:{helper}"
                    )
            return tools

        vars(module)["_prepare_execution_tools"] = prepare_durable
        vars(module)["__durable_rlm__"] = True
        self._patch_facade_call()

    def _wrap_llm_helper(
        self, function: Callable[..., Any], step_name: str
    ) -> Callable[..., Any]:
        @functools.wraps(function)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            return self._llm_call(function, step_name, step_name, args, kwargs)

        vars(wrapper)["__durable_tool__"] = True
        return wrapper

    def _wrap_batched_llm_helper(
        self, function: Callable[..., Any], step_name: str
    ) -> Callable[..., Any]:
        @functools.wraps(function)
        def wrapper(prompts: list[str]) -> list[str]:
            if not in_workflow_body():
                return function(prompts)
            results: list[str] = []
            for index, prompt in enumerate(prompts):
                result = self._llm_call(
                    function,
                    f"{step_name}:{index}",
                    f"{step_name}:{index}",
                    ([prompt],),
                    {},
                )
                results.append(result[0])
            return results

        vars(wrapper)["__durable_tool__"] = True
        return wrapper

    def _patch_facade_call(self) -> None:
        """Instrument sandbox-built sub-agents instead of nesting their steps.

        DSPy's RLM facade invokes a host predictor for ``dspy.Predict`` and
        friends. Instrumenting that predictor keeps each prediction and tool
        call as its own DBOS step, so nested approvals and checkpoints work;
        wrapping the whole sub-agent call in one step would make them nested.
        """
        try:
            from dspy.primitives import facade
        except ImportError:  # pragma: no cover - depends on DSPy internals
            return
        # DSPy 3.5 dropped ``FacadeInvocation``: ``SandboxSession`` now sends a
        # sandbox predictor call to the host as a signature plus inputs
        # (``_serve_lm``), so no host predictor object exists to instrument.
        invocation_type = getattr(facade, "FacadeInvocation", None)
        if invocation_type is None:
            logger.debug(
                "dspy.primitives.facade has no FacadeInvocation (DSPy >= 3.5); "
                "sandbox sub-agent predictions stay outside DBOS steps"
            )
            return
        original = getattr(invocation_type, "call", None)
        if original is None or getattr(original, "__durable_patched__", False):
            return

        @functools.wraps(original)
        def call(invocation: Any, handle: str, inputs: Any = None) -> Any:
            name = current_facade_agent()
            if name is None or not in_workflow_body():
                return original(invocation, handle, inputs)
            agent = _agent_for_name(name)
            predictor = getattr(invocation, "_predictors", {}).get(handle)
            if agent is not None and predictor is not None:
                agent._instrument(predictor)
            return original(invocation, handle, inputs)

        vars(call)["__durable_patched__"] = True
        invocation_type.call = call

    def _configure_rlm_speculation(self, module: Module) -> None:
        """Keep durable speculation limited to explicitly speculative read-only tools.

        Speculative prefetch runs the pure tool outside DBOS; the real call at
        the workflow checkpoint invokes the claim hook inside its own DBOS step,
        so the chosen result is always checkpointed at the exact call point.
        Built-in LLM helpers, approvals, workflow tools, toolbox tools, and
        non-speculative tools stay on their normal durable paths.
        """
        prepare = getattr(module, "_prepare_execution_tools", None)
        if not callable(prepare):
            return
        try:
            hooks = importlib.import_module("dspy_rlm_hooks")
        except ImportError:
            return
        if getattr(hooks, "enable_rlm_speculation", None) is None:
            self._disable_rlm_speculation(module)
            return
        try:
            from ..patch import patch as patch_module

            settings = patch_module._speculation_settings(module)
            if not settings.enabled:
                self._disable_rlm_speculation(module)
                return
            spec = getattr(module, "_speculator", None)
            config = settings.config
            if config is not None and getattr(config, "streaming", False):
                # Streaming speculation replaces generate_action with a
                # streamify wrapper; durable runs keep the original predictor
                # so predictor checkpoint names and replay stay stable.
                model_copy = getattr(config, "model_copy", None)
                if callable(model_copy):
                    updated = model_copy(update={"streaming": False})
                else:
                    updated = copy.copy(config)
                    updated.streaming = False
                settings = patch_module._SpeculationSettings(
                    config=updated,
                    enabled=True,
                )
                patch_module._disable_speculation(module)
                spec = None
                vars(module)[patch_module._SPECULATION_ATTR] = settings
            if spec is None:
                patch_module._ensure_rlm_defaults(module)
                spec = getattr(module, "_speculator", None)
            if spec is None:
                patch_module._enable_speculation(module, settings)
                spec = getattr(module, "_speculator", None)
            if spec is None:
                self._disable_rlm_speculation(module)
                return

            tools = getattr(module, "_user_tools", None)
            if not isinstance(tools, dict):
                tools = getattr(module, "tools", {})
            eligible: dict[str, Any] = {}
            for name in vars(module).get("__durable_speculative_tools__", ()):
                tool = tools.get(name)
                if tool is None:
                    continue
                spec_obj = spec_of(tool)
                if not (spec_obj.speculative and spec_obj.read_only):
                    continue
                eligible[name] = (tool, spec_obj)
            for name in spec.registry.names():
                entry = spec.registry.get(name)
                if entry is None or name in eligible:
                    continue
                entry.speculatable = False
                entry.pure = False
            for name, (tool, spec_obj) in eligible.items():
                func = inspect.unwrap(getattr(tool, "func", tool))
                is_async = inspect.iscoroutinefunction(func)
                entry = spec.registry.get(name)
                latency = float(spec_obj.latency_hint_ms or 1000.0)
                if entry is None:
                    entry = spec.registry.register(
                        name,
                        func,
                        speculatable=True,
                        pure=True,
                        deterministic=bool(spec_obj.deterministic),
                        latency_hint_ms=latency,
                    )
                entry.fn = func
                entry.is_async = is_async
                entry.speculatable = True
                entry.pure = True
                entry.deterministic = bool(spec_obj.deterministic)
                entry.latency_hint_ms = latency
            self._install_durable_claim_hooks(module, spec)
        except Exception:
            logger.debug("could not configure durable RLM speculation", exc_info=True)
            self._disable_rlm_speculation(module)

    def _install_durable_claim_hooks(self, module: Module, spec: Any) -> None:
        if getattr(spec, "_durable_claim_hooks_installed", False):
            return
        original_hooks = spec.hooks
        agent = self

        def hooks() -> dict[str, Any]:
            base = original_hooks()
            eligible = vars(module).get("__durable_speculative_tools__", ())
            for name in eligible:
                hook = base.get(name)
                if hook is not None:
                    base[name] = agent._durable_claim_hook(name, hook)
            return base

        spec.hooks = hooks
        spec._durable_claim_hooks_installed = True

    def _durable_claim_hook(self, name: str, base_hook: Any) -> Any:
        """Run the claim hook inside a durable step at the real call point."""
        if inspect.iscoroutinefunction(base_hook):

            @functools.wraps(base_hook)
            async def async_hook(*args: Any, **kwargs: Any) -> Any:
                async def body(*call_args: Any, **call_kwargs: Any) -> Any:
                    return await base_hook(*call_args, **call_kwargs)

                return await call_tool_async(
                    body,
                    args,
                    kwargs,
                    name=name,
                    retries=self.retries,
                    retry_on=self.retry_on,
                )

            return async_hook

        @functools.wraps(base_hook)
        def hook(*args: Any, **kwargs: Any) -> Any:
            def body(*call_args: Any, **call_kwargs: Any) -> Any:
                return base_hook(*call_args, **call_kwargs)

            return call_tool(
                body,
                args,
                kwargs,
                name=name,
                retries=self.retries,
                retry_on=self.retry_on,
            )

        return hook

    def _disable_rlm_speculation(self, module: Module) -> None:
        try:
            hooks = importlib.import_module("dspy_rlm_hooks")
        except ImportError:
            return
        disable = getattr(hooks, "disable_rlm_speculation", None)
        if disable is None:
            return
        try:
            disable(module)
        except Exception:
            logger.debug("could not disable RLM speculation", exc_info=True)

    # ------------------------------------------------------------------
    # Step bodies
    # ------------------------------------------------------------------
    def _llm_call(
        self,
        function: Callable[..., Any],
        path: str,
        step_name: str,
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
    ) -> Any:
        if not in_workflow_body():
            return function(*args, **kwargs)
        if _running_loop():
            from .tool import run_coroutine

            return run_coroutine(
                self._llm_call_async(function, path, step_name, args, kwargs)
            )
        check_pause()
        operation_id = next_operation_id()
        input_data = {"args": args, "kwargs": kwargs}
        emit(
            EventType.LLM_STARTED,
            predictor=path,
            input=summarize(input_data),
        )
        try:
            from dbos import DBOS

            def body() -> Any:
                import dspy

                from .lm import capture_responses

                with operation_scope(operation_id), capture_responses() as responses:
                    output = function(*args, **kwargs)
                if isinstance(output, dspy.Prediction):
                    # A Prediction is a custom class; DBOS's viewer cannot
                    # decode it as plain data. Checkpoint its fields instead
                    # and rebuild the Prediction on read.
                    rendered = jsonable(output.toDict())
                    output_type = "prediction"
                    usage = jsonable(output.get_lm_usage())
                else:
                    rendered = checkpoint_value(output)
                    output_type = "value"
                    usage = None
                payload = {
                    _LLM_CHECKPOINT: True,
                    "predictor": path,
                    "input": {
                        "args": jsonable(args),
                        "kwargs": jsonable(kwargs),
                    },
                    "output": rendered,
                    "replay_value": runtime().serializer.serialize(
                        checkpoint_value(output)
                    ),
                    "output_type": output_type,
                    "usage": usage,
                    "llm": jsonable(responses),
                }
                set_span_attributes(
                    input=payload["input"],
                    output=payload["output"],
                    llm=payload["llm"],
                )
                return payload

            result = DBOS.run_step(
                _step_options(step_name, self.retries, getattr(self, "retry_on", None)),
                body,
            )
        except BaseException as exc:
            emit(
                EventType.LLM_FAILED,
                predictor=path,
                input=summarize(input_data),
                error=f"{type(exc).__name__}: {exc}",
            )
            raise
        if isinstance(result, dict) and result.get(_LLM_CHECKPOINT) is True:
            value = result["output"]
            if "replay_value" in result:
                output = runtime().serializer.deserialize(result["replay_value"])
            elif result.get("output_type") == "prediction":
                import dspy

                output = dspy.Prediction(**value)
                usage = result.get("usage")
                if usage is not None:
                    output.set_lm_usage(usage)
            else:
                # Older envelopes stored the object itself; unknown values
                # are returned as-is.
                output = value
            raw = result.get("llm", [])
        else:
            # Existing workflows can replay pre-envelope step results.
            output = result
            raw = []
        emit(
            EventType.LLM_COMPLETED,
            predictor=path,
            output=summarize(output),
            llm=summarize(raw),
        )
        return output

    async def _llm_call_async(
        self,
        function: Callable[..., Any],
        path: str,
        step_name: str,
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
    ) -> Any:
        async def call_function() -> Any:
            result = function(*args, **kwargs)
            if inspect.isawaitable(result):
                result = await result
            return result

        if not in_workflow_body():
            return await call_function()
        await check_pause_async()
        operation_id = next_operation_id()
        input_data = {"args": args, "kwargs": kwargs}
        emit(
            EventType.LLM_STARTED,
            predictor=path,
            input=summarize(input_data),
        )
        try:
            from dbos import DBOS

            async def body() -> Any:
                import dspy

                from .lm import capture_responses

                with operation_scope(operation_id), capture_responses() as responses:
                    output = await call_function()
                if isinstance(output, dspy.Prediction):
                    rendered = jsonable(output.toDict())
                    output_type = "prediction"
                    usage = jsonable(output.get_lm_usage())
                else:
                    rendered = checkpoint_value(output)
                    output_type = "value"
                    usage = None
                payload = {
                    _LLM_CHECKPOINT: True,
                    "predictor": path,
                    "input": {
                        "args": jsonable(args),
                        "kwargs": jsonable(kwargs),
                    },
                    "output": rendered,
                    "replay_value": runtime().serializer.serialize(
                        checkpoint_value(output)
                    ),
                    "output_type": output_type,
                    "usage": usage,
                    "llm": jsonable(responses),
                }
                set_span_attributes(
                    input=payload["input"],
                    output=payload["output"],
                    llm=payload["llm"],
                )
                return payload

            result = await DBOS.run_step_async(
                _step_options(step_name, self.retries, getattr(self, "retry_on", None)),
                body,
            )
        except BaseException as exc:
            emit(
                EventType.LLM_FAILED,
                predictor=path,
                input=summarize(input_data),
                error=f"{type(exc).__name__}: {exc}",
            )
            raise
        if isinstance(result, dict) and result.get(_LLM_CHECKPOINT) is True:
            value = result["output"]
            if "replay_value" in result:
                output = runtime().serializer.deserialize(result["replay_value"])
            elif result.get("output_type") == "prediction":
                import dspy

                output = dspy.Prediction(**value)
                usage = result.get("usage")
                if usage is not None:
                    output.set_lm_usage(usage)
            else:
                output = value
            raw = result.get("llm", [])
        else:
            output = result
            raw = []
        emit(
            EventType.LLM_COMPLETED,
            predictor=path,
            output=summarize(output),
            llm=summarize(raw),
        )
        return output

    # ------------------------------------------------------------------
    # Execution
    # ------------------------------------------------------------------
    def _execute(self, **inputs: Any) -> Any:
        factory_positional, factory_keywords, module_inputs = (
            self._split_factory_inputs(inputs)
        )
        if not in_workflow_body():
            return self._call_module(
                self._module_for_run(factory_positional, factory_keywords),
                module_inputs,
            )
        with workflow_state(self.name, self.tenant):
            check_pause()
            input_data = jsonable(inputs)
            emit(EventType.RUN_STARTED, agent=self.name, input=input_data)
            set_workflow_event("agent.input", input_data)
            set_span_attributes(input=input_data)
            try:
                module = self._module_for_run(factory_positional, factory_keywords)
                for recovery in vars(module)["__durable_recovery_callbacks__"]:
                    recovery()
                with facade_agent_scope(self.name):
                    result = self._call_module(module, module_inputs)
            except Exception as exc:
                if type(exc).__name__ == "DBOSWorkflowCancelledError":
                    raise  # pragma: no cover - DBOS cancellation
                logger.exception("durable agent %s failed", self.name)
                error = f"{type(exc).__name__}: {exc}"
                emit(
                    EventType.RUN_FAILED,
                    agent=self.name,
                    input=input_data,
                    error=error,
                )
                set_workflow_event("agent.error", {"error": error})
                raise AgentExecutionError(
                    self.name, type(exc).__name__, str(exc)
                ) from None
            output_data = jsonable(result)
            emit(
                EventType.RUN_COMPLETED,
                agent=self.name,
                input=input_data,
                output=output_data,
            )
            set_workflow_event("agent.output", output_data)
            set_span_attributes(output=output_data)
            return result

    def _call_module(self, module: Module, inputs: dict[str, Any]) -> Any:
        import dspy

        target = _module_call_target(module)
        with dspy.context(allow_tool_async_sync_conversion=True):
            if self._lm is None:
                result = target(**inputs) if target is not None else module(**inputs)
            else:
                with dspy.context(lm=self._lm):
                    result = (
                        target(**inputs) if target is not None else module(**inputs)
                    )
            if inspect.isawaitable(result):
                from .tool import _sync_call_scope, run_coroutine

                with _sync_call_scope():
                    result = run_coroutine(result)
        return result

    # ------------------------------------------------------------------
    # Public execution surface
    # ------------------------------------------------------------------
    def __call__(self, **inputs: Any) -> Any:
        """Run the agent in a durable workflow and wait for the result."""
        return self.start(**inputs).result()

    async def acall(self, **inputs: Any) -> Any:
        """Async variant of :meth:`__call__`."""
        run = await self.astart(**inputs)
        return await run.aresult()

    async def astart(
        self,
        *,
        workflow_id: str | None = None,
        timeout: float | None = None,
        **inputs: Any,
    ) -> Run:
        """Async alias for :meth:`start`; starting is non-blocking."""
        return self.start(workflow_id=workflow_id, timeout=timeout, **inputs)

    def start(
        self,
        *,
        workflow_id: str | None = None,
        timeout: float | None = None,
        **inputs: Any,
    ) -> Run:
        """Start the agent in the background and return its :class:`Run`."""
        runtime().ensure_launched()
        from dbos import SetWorkflowID, SetWorkflowTimeout

        with ExitStack() as stack:
            if workflow_id is not None:
                stack.enter_context(SetWorkflowID(workflow_id))
            if timeout is not None:
                stack.enter_context(SetWorkflowTimeout(timeout))
            handle = load_dbos().DBOS.start_workflow(self._run_workflow, **inputs)
        from .run import Run

        return Run(handle.get_workflow_id(), agent=self.name, tenant=self.tenant)

    def enqueue(
        self,
        *,
        queue: str | None = None,
        delay: float | None = None,
        priority: int | None = None,
        deduplication_id: str | None = None,
        duplication_policy: Literal["reject", "return-existing"] | None = None,
        workflow_id: str | None = None,
        queue_partition_key: str | None = None,
        timeout: float | None = None,
        **inputs: Any,
    ) -> Run:
        """Enqueue the agent on a persistent DBOS queue."""
        queue_name = queue or self.queue
        if not queue_name:
            raise DurableError(
                "enqueue() needs a queue: pass queue=... or create the agent with queue=..."
            )
        runtime().ensure_launched()
        runtime().register_queue(queue_name)
        from dbos import SetEnqueueOptions, SetWorkflowID, SetWorkflowTimeout

        with ExitStack() as stack:
            if any(
                value is not None
                for value in (
                    delay,
                    priority,
                    deduplication_id,
                    duplication_policy,
                    queue_partition_key,
                )
            ):
                stack.enter_context(
                    SetEnqueueOptions(
                        delay_seconds=delay,
                        priority=priority,
                        deduplication_id=deduplication_id,
                        duplication_policy=duplication_policy,
                        queue_partition_key=queue_partition_key,
                    )
                )
            if workflow_id is not None:
                stack.enter_context(SetWorkflowID(workflow_id))
            if timeout is not None:
                stack.enter_context(SetWorkflowTimeout(timeout))
            handle = load_dbos().DBOS.enqueue_workflow(
                queue_name, self._run_workflow, **inputs
            )
        from .run import Run

        return Run(handle.get_workflow_id(), agent=self.name, tenant=self.tenant)

    async def aenqueue(
        self,
        *,
        queue: str | None = None,
        delay: float | None = None,
        priority: int | None = None,
        deduplication_id: str | None = None,
        duplication_policy: Literal["reject", "return-existing"] | None = None,
        workflow_id: str | None = None,
        queue_partition_key: str | None = None,
        timeout: float | None = None,
        **inputs: Any,
    ) -> Run:
        """Async variant of :meth:`enqueue`."""
        import asyncio

        return await asyncio.to_thread(
            lambda: self.enqueue(
                queue=queue,
                delay=delay,
                priority=priority,
                deduplication_id=deduplication_id,
                duplication_policy=duplication_policy,
                workflow_id=workflow_id,
                queue_partition_key=queue_partition_key,
                timeout=timeout,
                **inputs,
            )
        )

    def schedule(
        self,
        *,
        cron: str | None = None,
        schedule: str | None = None,
        inputs: Mapping[str, Any] | None = None,
        context: Mapping[str, Any] | None = None,
        name: str | None = None,
        schedule_name: str | None = None,
        timezone: str | None = None,
        cron_timezone: str | None = None,
        queue: str | None = None,
        queue_name: str | None = None,
        queue_partition_key: str | None = None,
        shard_key: str | None = None,
        automatic_backfill: bool = False,
        on_conflict: ScheduleConflict = "if-changed",
        application_name: str | None = None,
        **schedule_inputs: Any,
    ) -> Schedule:
        """Register a recurring durable execution.

        Safe to call on every startup: identical registrations are kept,
        changed ones replace the existing row, and an explicit
        ``on_conflict="error"`` restores the strict behavior. DBOS option
        aliases (``schedule=``, ``schedule_name=``, ``context=``,
        ``cron_timezone=``, ``queue_name=``) are accepted.
        """
        cron_expr = pick_option("cron", cron, "schedule", schedule, required=True)
        resolved_name = pick_option(
            "name",
            name,
            "schedule_name",
            schedule_name,
            default=f"{self.name}:schedule",
        )
        resolved_timezone = pick_option(
            "timezone", timezone, "cron_timezone", cron_timezone
        )
        resolved_queue = pick_option(
            "queue", queue, "queue_name", queue_name, default=self.queue
        )
        merged_context = merge_context(
            context, inputs, schedule_inputs, allow_scalar=False
        )
        return register(
            name=resolved_name,
            workflow_fn=self._scheduled_workflow,
            cron=cron_expr,
            context=merged_context,
            timezone=resolved_timezone,
            queue=resolved_queue,
            automatic_backfill=automatic_backfill,
            on_conflict=on_conflict,
            application_name=application_name,
            shard_key=shard_key,
            queue_partition_key=queue_partition_key,
        )

    def __repr__(self) -> str:
        module_name = (
            type(self.module).__name__
            if self.module is not None
            else getattr(self._factory, "__name__", "factory")
        )
        return f"DurableAgent(name={self.name!r}, module={module_name})"


def _durable_workflow_target(func: Any) -> Any:
    if getattr(func, "__durable_worker__", False):
        func = getattr(func, "target", func)
    run_workflow = getattr(func, "_run_workflow", None)
    return run_workflow if run_workflow is not None else func


async def _ensure_launched_async() -> None:
    import asyncio

    await asyncio.to_thread(runtime().ensure_launched)


def _durable_target_by_workflow_name(name: str) -> Any | None:
    from .function import _FUNCTIONS

    for target in _FUNCTIONS.values():
        if target._run_workflow_name == name:
            return target
    for target in _AGENTS.values():
        if target._run_workflow_name == name:
            return target
    return None


def _durable_workflow_inputs(
    func: Any, args: tuple[Any, ...], kwargs: dict[str, Any]
) -> dict[str, Any]:
    if not args:
        return dict(kwargs)
    try:
        signature = inspect.signature(func)
    except (TypeError, ValueError) as exc:
        raise TypeError("Durable workflows accept keyword arguments only") from exc
    bound = signature.bind(*args, **kwargs)
    inputs: dict[str, Any] = {}
    for name, parameter in signature.parameters.items():
        if name not in bound.arguments:
            continue
        value = bound.arguments[name]
        if parameter.kind is inspect.Parameter.VAR_POSITIONAL:
            raise TypeError(
                "Durable workflows do not support variadic positional arguments"
            )
        if parameter.kind is inspect.Parameter.VAR_KEYWORD:
            inputs.update(value)
        else:
            inputs[name] = value
    return inputs


class _DurableDebouncer(Generic[_P, _R]):  # noqa: UP046
    """Durable spelling of ``dbos.Debouncer`` bound to a workflow."""

    def __init__(
        self,
        inner: Debouncer[_P, _R],
        workflow: Callable[_P, _R] | None = None,
    ) -> None:
        self._inner = inner
        self._workflow = workflow

    @staticmethod
    def create(
        workflow: Callable[_P, _R],
        *,
        debounce_timeout_sec: float | None = None,
        queue: Queue | str | None = None,
        application_name: str | None = None,
    ) -> _DurableDebouncer[_P, _R]:
        from dbos import Debouncer as DBOSDebouncer

        target = _durable_workflow_target(workflow)
        inner = DBOSDebouncer.create(
            target,
            debounce_timeout_sec=debounce_timeout_sec,
            queue=queue,
            application_name=application_name,
        )
        return _DurableDebouncer(inner, workflow if target is not workflow else None)

    @staticmethod
    def create_async(
        workflow: Callable[_P, Any],
        *,
        debounce_timeout_sec: float | None = None,
        queue: Queue | str | None = None,
        application_name: str | None = None,
    ) -> _DurableDebouncer[_P, Any]:
        from dbos import Debouncer as DBOSDebouncer

        target = _durable_workflow_target(workflow)
        inner = DBOSDebouncer.create_async(
            target,
            debounce_timeout_sec=debounce_timeout_sec,
            queue=queue,
            application_name=application_name,
        )
        return _DurableDebouncer(inner, workflow if target is not workflow else None)

    def debounce(
        self,
        debounce_key: str,
        debounce_period_sec: float,
        *args: _P.args,
        **kwargs: _P.kwargs,
    ) -> WorkflowHandle[_R]:
        runtime().ensure_launched()
        if self._workflow is not None:
            inputs = _durable_workflow_inputs(self._workflow, args, kwargs)
            return self._inner.debounce(debounce_key, debounce_period_sec, **inputs)
        return self._inner.debounce(debounce_key, debounce_period_sec, *args, **kwargs)

    async def debounce_async(
        self,
        debounce_key: str,
        debounce_period_sec: float,
        *args: _P.args,
        **kwargs: _P.kwargs,
    ) -> WorkflowHandleAsync[_R]:
        import asyncio

        await _ensure_launched_async()
        if self._workflow is not None:
            inputs = _durable_workflow_inputs(self._workflow, args, kwargs)
            handle = await asyncio.to_thread(
                self._inner.debounce,
                debounce_key,
                debounce_period_sec,
                **inputs,
            )
            from dbos._dbos import WorkflowHandleAsyncPolling, _get_dbos_instance

            return WorkflowHandleAsyncPolling(
                handle.get_workflow_id(),
                _get_dbos_instance(),
                getattr(handle, "shard_key", None),
            )
        return await self._inner.debounce_async(
            debounce_key, debounce_period_sec, *args, **kwargs
        )

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)


_PASSTHROUGH_NO_ENSURE_LAUNCH = frozenset(
    {
        "alert_handler",
        "dbos_class",
        "default_required_roles",
        "deprecate_patch",
        "deprecate_patch_async",
        "kafka_consumer",
        "migrate",
        "patch",
        "patch_async",
        "required_roles",
        "reset_system_database",
    }
)
_PASSTHROUGH_CACHE: dict[str, Any] = {}


_EXTRA_DBOS_EXPORTS = frozenset({"StepStatus"})


def _dbos_passthrough_attribute(name: str) -> Any:
    dbos_module = load_dbos()
    dbos_cls = dbos_module.DBOS
    try:
        raw = inspect.getattr_static(dbos_cls, name)
    except AttributeError as exc:
        if name == "StepStatus":
            from dbos._context import StepStatus

            return StepStatus
        if name in dir(dbos_module):
            return getattr(dbos_module, name)
        raise AttributeError(
            f"type object 'Durable' has no attribute {name!r}"
        ) from exc
    is_method = isinstance(raw, (classmethod, staticmethod)) or callable(raw)
    if not is_method:
        return getattr(dbos_cls, name)
    if name in _PASSTHROUGH_NO_ENSURE_LAUNCH and name != "alert_handler":
        return getattr(dbos_cls, name)
    cached = _PASSTHROUGH_CACHE.get(name)
    if cached is not None:
        return cached

    def passthrough(*args: Any, **kwargs: Any) -> Any:
        if name == "alert_handler":
            runtime().ensure_instance()
        else:
            runtime().ensure_launched()
        return getattr(dbos_cls, name)(*args, **kwargs)

    target = getattr(dbos_cls, name)
    passthrough.__name__ = name
    passthrough.__qualname__ = f"Durable.{name}"
    passthrough.__doc__ = getattr(target, "__doc__", None)
    try:
        signature_holder: Any = passthrough
        signature_holder.__signature__ = inspect.signature(target)
    except (TypeError, ValueError):
        pass
    _PASSTHROUGH_CACHE[name] = passthrough
    return passthrough


class _DurableMeta(type):
    """Forward any other public DBOS class API through ``Durable``."""

    def __getattr__(cls, name: str) -> Any:
        if name.startswith("_"):
            raise AttributeError(name)
        try:
            dbos_module = load_dbos()
        except ImportError as exc:
            raise AttributeError(name) from exc
        if (
            name not in _EXTRA_DBOS_EXPORTS
            and name not in dir(dbos_module.DBOS)
            and name not in dir(dbos_module)
        ):
            raise AttributeError(f"type object 'Durable' has no attribute {name!r}")
        return _dbos_passthrough_attribute(name)

    def __dir__(cls) -> list[str]:
        names = set(super().__dir__())
        try:
            module = load_dbos()
            names.update(name for name in dir(module.DBOS) if not name.startswith("_"))
            names.update(name for name in dir(module) if not name.startswith("_"))
            names.update(_EXTRA_DBOS_EXPORTS)
        except ImportError:
            pass
        return sorted(names)


class Durable(metaclass=_DurableMeta):
    """Make an existing DSPy agent, function, or tool durable.

    ``Durable(agent)`` detects a ``dspy.Module`` and returns
    :class:`DurableAgent`; a plain callable becomes
    :class:`DurableFunction`. The class also holds the process-wide runtime
    configuration and the small wrapping helpers.

    Example:
        >>> import dspy
        >>> from dspy_agent_tools import Durable, Human, bash_exec, web_search
        >>> Durable.configure(name="my-agents")
        >>> agent = Durable(
        ...     dspy.ReAct(
        ...         "question -> answer",
        ...         tools=[web_search, Human(bash_exec)],
        ...     ),
        ...     name="researcher",
        ... )
        >>> result = agent(question="What is new in DBOS?")
        >>> run = agent.start(question="What is new in DBOS?")
        >>> run.status()
        'SUCCESS'
    """

    if TYPE_CHECKING:  # pragma: no cover - type-only overloads

        @overload
        def __new__(
            cls,
            target: Module,
            *,
            name: str | None = ...,
            version: str | None = ...,
            tenant: str | None = ...,
            queue: str | None = ...,
            retries: int = ...,
            retry_on: Callable[[BaseException], bool] | None = ...,
            approvals: Iterable[Any] | None = ...,
            lm: Any = ...,
            recover: Any = ...,
            verbose: bool | None = ...,
        ) -> DurableAgent: ...

        @overload
        def __new__(
            cls,
            target: Callable[..., Any],
            *,
            name: str | None = ...,
            version: str | None = ...,
            tenant: str | None = ...,
            queue: str | None = ...,
            retries: int = ...,
            concurrency: int | None = ...,
            worker: bool = ...,
            verbose: bool | None = ...,
        ) -> DurableFunction: ...

        @overload
        def __new__(cls, target: None = None, **kwargs: Any) -> NoReturn: ...

        @classmethod
        @overload
        def tool(cls, fn: None = None, **options: Any) -> Callable[[_F], _F]: ...

        @classmethod
        @overload
        def tool(
            cls, fn: _F, *, approval: None = None, when: None = None, **options: Any
        ) -> _F: ...

        @classmethod
        @overload
        def tool(cls, fn: Tool, **options: Any) -> Tool: ...

        @classmethod
        @overload
        def tool(cls, fn: _F, **options: Any) -> Callable[..., Any]: ...

        @classmethod
        @overload
        def workflow_tool(cls, fn: None = None) -> Callable[[_F], _F]: ...

        @classmethod
        @overload
        def workflow_tool(cls, fn: _F) -> _F: ...

        @classmethod
        @overload
        def workflow_tool(cls, fn: Tool) -> Tool: ...

        @classmethod
        @overload
        def worker(
            cls, fn: None = None, **options: Any
        ) -> Callable[[_F], DurableFunction]: ...

        @classmethod
        @overload
        def worker(cls, fn: _F, **options: Any) -> DurableFunction: ...

        @classmethod
        @overload
        def workflow(
            cls, fn: None = None, **options: Any
        ) -> Callable[[_F], DurableFunction]: ...

        @classmethod
        @overload
        def workflow(cls, fn: _F, **options: Any) -> DurableFunction: ...

        @classmethod
        @overload
        def step(cls, fn: None = None, **options: Any) -> Callable[[_F], _F]: ...

        @classmethod
        @overload
        def step(cls, fn: _F, **options: Any) -> _F: ...

        @classmethod
        @overload
        def agent(
            cls, agent: None = None, **kwargs: Any
        ) -> Callable[[Callable[..., Module]], DurableAgent]: ...

        @classmethod
        @overload
        def agent(cls, agent: Module, **kwargs: Any) -> DurableAgent: ...

    def __new__(
        cls,
        target: Any = None,
        **kwargs: Any,
    ) -> Any:
        if target is None:
            raise TypeError("Durable() requires a dspy.Module or a callable")
        if _is_dspy_module(target):
            return DurableAgent(target, **kwargs)
        if callable(target):
            from .function import DurableFunction

            return DurableFunction(target, **kwargs)
        raise TypeError(
            f"Durable() expected a dspy.Module or a callable, got "
            f"{type(target).__name__}"
        )

    @classmethod
    def agent(cls, agent: Module | None = None, **kwargs: Any) -> Any:
        """Wrap an agent, or register a factory with ``@Durable.agent``.

        With a factory, each run constructs a fresh module, which is the right
        shape for agents that own browser or MCP sessions.

        Example:
            >>> @Durable.agent(name="coder", version="v1")
            ... def make_coder():
            ...     return dspy.RLM("task -> summary", tools=[])
        """
        if agent is None:
            return lambda factory: DurableAgent(factory=factory, **kwargs)
        return DurableAgent(agent, **kwargs)

    @classmethod
    def configure(
        cls,
        *,
        name: str | None = None,
        database_url: str | None = None,
        manage_runtime: bool | None = None,
        application_version: str | None = None,
        executor_id: str | None = None,
        log_level: str | None = None,
        enable_otlp: bool | None = None,
        otlp_traces_endpoints: Sequence[str] | None = None,
        verbose: bool | None = None,
        authorizer: (
            Callable[[str, str, str | None, dict[str, Any] | None], bool] | None
        ) = None,
    ) -> None:
        """Configure the process-wide DBOS runtime exactly once at startup.

        ``verbose=False`` (the default) keeps DBOS INFO logs and DSPy's
        direct-``forward`` warning quiet. Set ``verbose=True`` to see them.

        DBOS OpenTelemetry workflow and step spans turn on automatically when
        a ``TracerProvider`` is already installed (for example by
        ``dspy_agent_tools.otel()``) or when ``otlp_traces_endpoints`` is set.
        Pass ``enable_otlp=False`` to opt out or ``enable_otlp=True`` to force
        tracing on; with a configured provider DBOS reuses its exporter, while
        ``otlp_traces_endpoints`` makes DBOS install its own OTLP/HTTP
        exporter.

        Example:
            >>> import os
            >>> from dspy_agent_tools import Durable
            >>> Durable.configure(
            ...     name="my-agents",
            ...     database_url=os.environ["DATABASE_URL"],
            ...     verbose=True,
            ... )
        """
        load_dbos()
        runtime().configure(
            name=name,
            database_url=database_url,
            manage_runtime=manage_runtime,
            application_version=application_version,
            executor_id=executor_id,
            log_level=log_level,
            enable_otlp=enable_otlp,
            otlp_traces_endpoints=otlp_traces_endpoints,
            verbose=verbose,
            authorizer=authorizer,
        )

    @classmethod
    def dbos_version(cls) -> str | None:
        """Return the installed DBOS distribution version, or ``None``."""
        return installed_dbos_version()

    @classmethod
    def launch(cls) -> None:
        """Launch DBOS explicitly instead of on first execution."""
        runtime().launch()

    @classmethod
    def shutdown(cls, *, timeout: float = 10.0) -> None:
        """Stop DBOS and release background threads."""
        runtime().shutdown(timeout=timeout)

    @classmethod
    def destroy(
        cls,
        *,
        destroy_registry: bool = False,
        workflow_completion_timeout_sec: int = 0,
    ) -> None:
        """Pass through to ``DBOS.destroy`` and reset Durable runtime state."""
        runtime().destroy(
            destroy_registry=destroy_registry,
            workflow_completion_timeout_sec=workflow_completion_timeout_sec,
        )

    @classmethod
    def tool(cls, fn: Any = None, **options: Any) -> Any:
        """Checkpoint a single tool, usable directly or as a decorator.

        Example:
            >>> from dspy_agent_tools import Durable, bash_exec
            >>> shell = Durable.tool(bash_exec, retries=2)
            >>> @Durable.tool
            ... def lookup(customer_id: str) -> dict:
            ...     return {"id": customer_id}
        """
        if fn is None:
            return lambda target: wrap_tool(target, **options)
        return wrap_tool(fn, **options)

    @classmethod
    def durable_object(
        cls,
        name: str,
        *,
        serialization_type: WorkflowSerializationFormat | None = None,
        **options: Any,
    ) -> Callable[[type[_DO]], type[_DO]]:
        """Register a ``DurableObjectModule`` subclass as a DBOS durable object.

        This is the ``Durable`` spelling of ``@DBOS.durable_object(name)`` so
        applications do not need to import DBOS directly. Requires DBOS 3.8+.

        Example:
            >>> import dspy
            >>> from dspy_agent_tools import Durable, DurableObjectModule
            >>> @Durable.durable_object("QuestionAgent")
            ... class QuestionAgent(DurableObjectModule):
            ...     def __init__(self) -> None:
            ...         super().__init__()
            ...         self.program = dspy.Predict("question -> answer")
            >>> agent = Durable(QuestionAgent.ref("user-42"), name="question-agent")
        """
        dbos = load_dbos()
        decorator = getattr(dbos.DBOS, "durable_object", None)
        if decorator is None:
            raise ImportError(
                "Durable.durable_object requires DBOS 3.8 or newer. "
                'Install it with `uv add "dspy-agent-tools[dbos]"`.'
            )
        return decorator(name, serialization_type=serialization_type, **options)

    @classmethod
    def workflow_tool(cls, fn: Any = None) -> Any:
        """Mark a tool as workflow-level instead of a checkpointed step.

        Use this for a tool that starts a DBOS workflow, including a durable
        object method wrapped in another callable. The tool runs in the
        workflow body, so its child workflow is recorded instead of failing
        inside ``DBOS.run_step``.

        Durable detects bound durable-object ``@DBOS.workflow`` methods
        automatically; this decorator is for functions that wrap them.

        Example:
            >>> from dspy_agent_tools import Durable
            >>> @Durable.workflow_tool
            ... def bump() -> int:
            ...     return counter.bump()
        """
        if fn is None:
            return mark_workflow_tool
        return mark_workflow_tool(fn)

    @classmethod
    def step(cls, fn: Any = None, **options: Any) -> Any:
        """Checkpoint a plain function as a DBOS step.

        The decorator spelling of :meth:`tool` for code that is not a DSPy
        tool. Inside a durable workflow each call records its inputs and
        output; outside one the function runs normally.

        Example:
            >>> from dspy_agent_tools import Durable
            >>> @Durable.step
            ... def lookup(customer_id: str) -> dict:
            ...     return {"id": customer_id}
        """
        return cls.tool(fn, **options)

    @classmethod
    def worker(cls, fn: Any = None, **options: Any) -> Any:
        """Turn a Python function into a queued durable worker.

        Example:
            >>> from dspy_agent_tools import Durable
            >>> @Durable.worker(queue="indexing", concurrency=5)
            ... def index(repo: str) -> dict:
            ...     return {"repo": repo}
            >>> run = index.enqueue(repo="thememium/dspy-agent-tools")
        """
        from .function import DurableFunction

        if fn is None:
            return lambda target: DurableFunction(target, worker=True, **options)
        return DurableFunction(fn, worker=True, **options)

    @classmethod
    def workflow(cls, fn: Any = None, **options: Any) -> Any:
        """Turn a Python function into a durable workflow.

        The decorator spelling of ``Durable(fn)``. Returns a
        :class:`DurableFunction`, so ``start``, ``enqueue``, ``schedule``, and
        ``Run`` work exactly as they do for ``Durable(fn)``.

        Workflow arguments are keyword arguments: ``main(url=...)``.

        Example:
            >>> from dspy_agent_tools import Durable
            >>> @Durable.workflow(name="pipeline")
            ... def main(*, url: str) -> str:
            ...     return url
            >>> main(url="https://example.com")
        """
        from .function import DurableFunction

        if fn is None:
            return lambda target: DurableFunction(target, **options)
        return DurableFunction(fn, **options)

    @classmethod
    def tools(cls, tools: Iterable[Any], **options: Any) -> list[Any]:
        """Checkpoint a collection of tools."""
        return [wrap_tool(tool, **options) for tool in tools]

    @classmethod
    def schedule(cls, target: Any, **options: Any) -> Schedule:
        """Create a schedule from a durable agent, worker, DBOS workflow, or
        durable-object method."""
        if getattr(target, "__durable_worker__", False) or (
            hasattr(target, "schedule")
            and getattr(target, "_scheduled_workflow_name", None) is not None
        ):
            return target.schedule(**options)
        return register_entry({"workflow_fn": target, **options})

    @classmethod
    def _schedule_entry(
        cls,
        *,
        schedule_name: str | None,
        workflow_fn: Any,
        schedule: str | None,
        context: Any,
        automatic_backfill: bool,
        cron_timezone: str | None,
        queue_name: str | None,
        shard_key: str | None,
        queue_partition_key: str | None,
        application_name: str | None,
        options: Mapping[str, Any],
    ) -> dict[str, Any]:
        entry: dict[str, Any] = {}
        explicit = {
            "schedule_name": schedule_name,
            "workflow_fn": workflow_fn,
            "schedule": schedule,
            "context": context,
            "cron_timezone": cron_timezone,
            "queue_name": queue_name,
            "shard_key": shard_key,
            "queue_partition_key": queue_partition_key,
            "application_name": application_name,
        }
        for key, value in explicit.items():
            if value is not None:
                entry[key] = value
        if automatic_backfill:
            entry["automatic_backfill"] = True
        entry.update(options)
        return entry

    @classmethod
    def create_schedule(
        cls,
        *,
        schedule_name: str | None = None,
        workflow_fn: Any = None,
        schedule: str | None = None,
        context: Any = None,
        automatic_backfill: bool = False,
        cron_timezone: str | None = None,
        queue_name: str | None = None,
        shard_key: str | None = None,
        queue_partition_key: str | None = None,
        application_name: str | None = None,
        on_conflict: ScheduleConflict = "error",
        **options: Any,
    ) -> Schedule:
        """Create one schedule, failing by default when it already exists.

        Mirrors ``DBOS.create_schedule`` and also accepts Durable target
        objects, Durable option aliases, and durable-object methods.
        """
        entry = cls._schedule_entry(
            schedule_name=schedule_name,
            workflow_fn=workflow_fn,
            schedule=schedule,
            context=context,
            automatic_backfill=automatic_backfill,
            cron_timezone=cron_timezone,
            queue_name=queue_name,
            shard_key=shard_key,
            queue_partition_key=queue_partition_key,
            application_name=application_name,
            options=options,
        )
        return register_entry(entry, on_conflict=on_conflict)

    @classmethod
    async def create_schedule_async(
        cls,
        *,
        schedule_name: str | None = None,
        workflow_fn: Any = None,
        schedule: str | None = None,
        context: Any = None,
        automatic_backfill: bool = False,
        cron_timezone: str | None = None,
        queue_name: str | None = None,
        shard_key: str | None = None,
        queue_partition_key: str | None = None,
        application_name: str | None = None,
        on_conflict: ScheduleConflict = "error",
        **options: Any,
    ) -> Schedule:
        """Async variant of :meth:`create_schedule`."""
        entry = cls._schedule_entry(
            schedule_name=schedule_name,
            workflow_fn=workflow_fn,
            schedule=schedule,
            context=context,
            automatic_backfill=automatic_backfill,
            cron_timezone=cron_timezone,
            queue_name=queue_name,
            shard_key=shard_key,
            queue_partition_key=queue_partition_key,
            application_name=application_name,
            options=options,
        )
        return await register_entry_async(entry, on_conflict=on_conflict)

    @classmethod
    def apply_schedules(cls, schedules: Any) -> list[Schedule]:
        """Atomically create or replace a batch of schedules through DBOS.

        Accepts DBOS-style mappings (``schedule_name``, ``workflow_fn``,
        ``schedule``, ``context``, ...) keyed by Durable targets, registered
        DBOS workflows, or durable-object methods. Existing schedules are
        replaced while preserving their status and last-fired time.
        """
        return apply_entries(schedules)

    @classmethod
    async def apply_schedules_async(cls, schedules: Any) -> list[Schedule]:
        """Async variant of :meth:`apply_schedules`."""
        return await apply_entries_async(schedules)

    @classmethod
    def pause_point(cls) -> None:
        """Yield to a pending pause at a safe workflow boundary."""
        if _running_loop():
            raise DurableError(
                "Durable.pause_point() cannot run on an event loop; use "
                "`await Durable.pause_point_async()`."
            )
        check_pause()

    @classmethod
    async def pause_point_async(cls) -> None:
        """Async variant of :meth:`pause_point`."""
        await check_pause_async()

    @classmethod
    def sleep(cls, seconds: float, *, suspend: bool = False) -> None:
        """Sleep durably at workflow level; plain sleep elsewhere.

        DBOS only records a durable sleep in a workflow body. Sleeping inside a
        checkpointed step is rejected because it would create a nested
        operation and break replay boundaries. On an event loop use
        ``await Durable.asleep(seconds, suspend=...)`` instead.
        """
        if in_workflow_body():
            if _running_loop():
                raise DurableError(
                    "Durable.sleep() cannot run on an event loop; use "
                    "`await Durable.asleep(seconds, suspend=...)`."
                )
            load_dbos().DBOS.sleep(seconds, suspend=suspend)
            return
        if in_workflow():
            raise DurableError(
                "Durable.sleep() must run at workflow level, not inside a "
                "checkpointed step; move the sleep out of the tool body"
            )
        import time

        time.sleep(seconds)

    @classmethod
    async def asleep(cls, seconds: float, *, suspend: bool = False) -> None:
        """Async variant of :meth:`sleep`."""
        if in_workflow_body():
            await load_dbos().DBOS.sleep_async(seconds, suspend=suspend)
            return
        if in_workflow():
            raise DurableError(
                "Durable.asleep() must run at workflow level, not inside a "
                "checkpointed step; move the sleep out of the tool body"
            )
        import asyncio

        await asyncio.sleep(seconds)

    @classmethod
    async def sleep_async(cls, seconds: float, *, suspend: bool = False) -> None:
        """DBOS-compatible alias for :meth:`asleep`."""
        await cls.asleep(seconds, suspend=suspend)

    @classmethod
    def start_workflow(
        cls,
        func: Callable[..., _R],
        *args: Any,
        **kwargs: Any,
    ) -> WorkflowHandle[_R]:
        """Pass through to ``DBOS.start_workflow``; accepts Durable targets."""
        runtime().ensure_launched()
        target = _durable_workflow_target(func)
        if target is not func:
            inputs = _durable_workflow_inputs(func, args, kwargs)
            return load_dbos().DBOS.start_workflow(target, **inputs)
        return load_dbos().DBOS.start_workflow(func, *args, **kwargs)

    @classmethod
    async def start_workflow_async(
        cls,
        func: Callable[..., Coroutine[Any, Any, _R]] | Callable[..., _R],
        *args: Any,
        **kwargs: Any,
    ) -> WorkflowHandleAsync[_R]:
        """Pass through to ``DBOS.start_workflow_async``; accepts Durable targets."""
        import asyncio

        await _ensure_launched_async()
        target = _durable_workflow_target(func)
        if target is not func:
            inputs = _durable_workflow_inputs(func, args, kwargs)
            handle = await asyncio.to_thread(
                load_dbos().DBOS.start_workflow, target, **inputs
            )
            from dbos._dbos import WorkflowHandleAsyncPolling, _get_dbos_instance

            return WorkflowHandleAsyncPolling(
                handle.get_workflow_id(),
                _get_dbos_instance(),
                getattr(handle, "shard_key", None),
            )
        return await load_dbos().DBOS.start_workflow_async(func, *args, **kwargs)

    @classmethod
    def enqueue_workflow(
        cls,
        queue_name: str,
        func: Callable[..., _R],
        *args: Any,
        **kwargs: Any,
    ) -> WorkflowHandle[_R]:
        """Pass through to ``DBOS.enqueue_workflow``; accepts Durable targets."""
        runtime().ensure_launched()
        target = _durable_workflow_target(func)
        if target is not func:
            inputs = _durable_workflow_inputs(func, args, kwargs)
            return load_dbos().DBOS.enqueue_workflow(queue_name, target, **inputs)
        return load_dbos().DBOS.enqueue_workflow(queue_name, func, *args, **kwargs)

    @classmethod
    async def enqueue_workflow_async(
        cls,
        queue_name: str,
        func: Callable[..., Coroutine[Any, Any, _R]] | Callable[..., _R],
        *args: Any,
        **kwargs: Any,
    ) -> WorkflowHandleAsync[_R]:
        """Pass through to ``DBOS.enqueue_workflow_async``; accepts Durable targets."""
        import asyncio

        await _ensure_launched_async()
        target = _durable_workflow_target(func)
        if target is not func:
            inputs = _durable_workflow_inputs(func, args, kwargs)
            handle = await asyncio.to_thread(
                load_dbos().DBOS.enqueue_workflow, queue_name, target, **inputs
            )
            from dbos._dbos import WorkflowHandleAsyncPolling, _get_dbos_instance

            return WorkflowHandleAsyncPolling(
                handle.get_workflow_id(),
                _get_dbos_instance(),
                getattr(handle, "shard_key", None),
            )
        return await load_dbos().DBOS.enqueue_workflow_async(
            queue_name, func, *args, **kwargs
        )

    @classmethod
    def enqueue_workflow_with_options(
        cls,
        options: EnqueueOptions,
        *args: Any,
        **kwargs: Any,
    ) -> WorkflowHandle[Any]:
        """Pass through to ``DBOS.enqueue_workflow_with_options``."""
        runtime().ensure_launched()
        workflow_name = options.get("workflow_name")
        if args and isinstance(workflow_name, str):
            target = _durable_target_by_workflow_name(workflow_name)
            if target is not None:
                kwargs = _durable_workflow_inputs(target, args, kwargs)
                args = ()
        return load_dbos().DBOS.enqueue_workflow_with_options(options, *args, **kwargs)

    @classmethod
    async def enqueue_workflow_with_options_async(
        cls,
        options: EnqueueOptions,
        *args: Any,
        **kwargs: Any,
    ) -> WorkflowHandleAsync[Any]:
        """Pass through to ``DBOS.enqueue_workflow_with_options_async``."""
        await _ensure_launched_async()
        workflow_name = options.get("workflow_name")
        if args and isinstance(workflow_name, str):
            target = _durable_target_by_workflow_name(workflow_name)
            if target is not None:
                kwargs = _durable_workflow_inputs(target, args, kwargs)
                args = ()
        return await load_dbos().DBOS.enqueue_workflow_with_options_async(
            options, *args, **kwargs
        )

    Debouncer = _DurableDebouncer

    @classmethod
    def queue(
        cls, name: str, *, concurrency: int | None = None, **options: Any
    ) -> None:
        """Declare a persistent queue before the runtime launches."""
        runtime().register_queue(name, concurrency=concurrency, **options)

    @classmethod
    def get_run(cls, run_id: str) -> Run:
        """Reconnect to a run by workflow ID."""
        from .run import Run

        return Run.get(run_id)

    @classmethod
    def list_runs(cls, **filters: Any) -> list[Run]:
        """List runs, accepting :meth:`Run.list_runs` filters."""
        from .run import Run

        return Run.list_runs(**filters)

    @classmethod
    def get_schedule(cls, name: str) -> Schedule:
        """Look up an existing schedule."""
        return Schedule.get(name)

    @classmethod
    def list_schedules(cls, **filters: Any) -> list[dict[str, Any]]:
        """List schedule rows from the DBOS system database."""
        return [dict(row) for row in runtime().client().list_schedules(**filters)]

    @classmethod
    def pause_schedule(cls, name: str) -> Schedule:
        """Pause a schedule so it stops firing."""
        return Schedule.get(name).pause()

    @classmethod
    def resume_schedule(cls, name: str) -> Schedule:
        """Resume a paused schedule."""
        return Schedule.get(name).resume()

    @classmethod
    def delete_schedule(cls, name: str) -> None:
        """Delete a schedule."""
        Schedule.get(name).delete()

    @classmethod
    def trigger_schedule(cls, name: str) -> Run:
        """Immediately run a schedule once."""
        return Schedule.get(name).trigger()

    @classmethod
    def backfill_schedule(cls, name: str, start: Any, end: Any) -> list[Run]:
        """Queue missed executions of a schedule in ``[start, end)``."""
        return Schedule.get(name).backfill(start, end)

    @classmethod
    async def get_schedule_async(cls, name: str) -> Schedule:
        """Async variant of :meth:`get_schedule`."""
        return Schedule.get(name)

    @classmethod
    async def list_schedules_async(cls, **filters: Any) -> list[dict[str, Any]]:
        """Async variant of :meth:`list_schedules`."""
        rows = await runtime().client().list_schedules_async(**filters)
        return [dict(row) for row in rows]

    @classmethod
    async def pause_schedule_async(cls, name: str) -> Schedule:
        """Async variant of :meth:`pause_schedule`."""
        await runtime().client().pause_schedule_async(name)
        return Schedule.get(name)

    @classmethod
    async def resume_schedule_async(cls, name: str) -> Schedule:
        """Async variant of :meth:`resume_schedule`."""
        await runtime().client().resume_schedule_async(name)
        return Schedule.get(name)

    @classmethod
    async def delete_schedule_async(cls, name: str) -> None:
        """Async variant of :meth:`delete_schedule`."""
        await runtime().client().delete_schedule_async(name)

    @classmethod
    def client(cls) -> DBOSClient:
        """Return a DBOS control-plane client for another application."""
        return runtime().client()

    @classmethod
    def operation_id(cls) -> str:
        """Return the replay-stable ID of the current durable operation."""
        operation_id = current_operation_id()
        if operation_id is None:
            raise NotInWorkflow("operation_id() must be called inside a durable step")
        return operation_id

    @classmethod
    def worker_tools(cls, allowed: Iterable[Any], **options: Any) -> list[Tool]:
        """Expose registered workers to an LLM through orchestration tools."""
        from .worker import worker_tools

        return worker_tools(allowed, **options)

    if TYPE_CHECKING:  # pragma: no cover - static DBOS pass-through signatures
        Debouncer = _dbos_module.Debouncer
        StepStatus = _StepStatus
        alert_handler = _dbos_module.DBOS.alert_handler
        application_version = _dbos_module.DBOS.application_version
        assumed_role = _dbos_module.DBOS.assumed_role
        asyncio_wait = _dbos_module.DBOS.asyncio_wait
        authenticated_roles = _dbos_module.DBOS.authenticated_roles
        authenticated_user = _dbos_module.DBOS.authenticated_user
        cancel_workflow = _dbos_module.DBOS.cancel_workflow
        cancel_workflow_async = _dbos_module.DBOS.cancel_workflow_async
        cancel_workflows = _dbos_module.DBOS.cancel_workflows
        cancel_workflows_async = _dbos_module.DBOS.cancel_workflows_async
        close_stream = _dbos_module.DBOS.close_stream
        close_stream_async = _dbos_module.DBOS.close_stream_async
        dbos_class = _dbos_module.DBOS.dbos_class
        default_required_roles = _dbos_module.DBOS.default_required_roles
        delete_queue = _dbos_module.DBOS.delete_queue
        delete_queue_async = _dbos_module.DBOS.delete_queue_async
        delete_workflow = _dbos_module.DBOS.delete_workflow
        delete_workflow_async = _dbos_module.DBOS.delete_workflow_async
        delete_workflows = _dbos_module.DBOS.delete_workflows
        delete_workflows_async = _dbos_module.DBOS.delete_workflows_async
        deprecate_patch = _dbos_module.DBOS.deprecate_patch
        deprecate_patch_async = _dbos_module.DBOS.deprecate_patch_async
        executor_id = _dbos_module.DBOS.executor_id
        fork_workflow = _dbos_module.DBOS.fork_workflow
        fork_workflow_async = _dbos_module.DBOS.fork_workflow_async
        get_all_events = _dbos_module.DBOS.get_all_events
        get_all_events_async = _dbos_module.DBOS.get_all_events_async
        get_event = _dbos_module.DBOS.get_event
        get_event_async = _dbos_module.DBOS.get_event_async
        get_latest_application_version = (
            _dbos_module.DBOS.get_latest_application_version
        )
        get_latest_application_version_async = (
            _dbos_module.DBOS.get_latest_application_version_async
        )
        get_result = _dbos_module.DBOS.get_result
        get_result_async = _dbos_module.DBOS.get_result_async
        get_workflow_status = _dbos_module.DBOS.get_workflow_status
        get_workflow_status_async = _dbos_module.DBOS.get_workflow_status_async
        import_archived_workflow = _dbos_module.DBOS.import_archived_workflow
        import_archived_workflow_async = (
            _dbos_module.DBOS.import_archived_workflow_async
        )
        kafka_consumer = _dbos_module.DBOS.kafka_consumer
        list_application_versions = _dbos_module.DBOS.list_application_versions
        list_application_versions_async = (
            _dbos_module.DBOS.list_application_versions_async
        )
        list_queued_workflows = _dbos_module.DBOS.list_queued_workflows
        list_queued_workflows_async = _dbos_module.DBOS.list_queued_workflows_async
        list_queues = _dbos_module.DBOS.list_queues
        list_queues_async = _dbos_module.DBOS.list_queues_async
        list_workflow_steps = _dbos_module.DBOS.list_workflow_steps
        list_workflow_steps_async = _dbos_module.DBOS.list_workflow_steps_async
        list_workflows = _dbos_module.DBOS.list_workflows
        list_workflows_async = _dbos_module.DBOS.list_workflows_async
        listen_queues = _dbos_module.DBOS.listen_queues
        load_external_object = _dbos_module.DBOS.load_external_object
        load_external_object_async = _dbos_module.DBOS.load_external_object_async
        logger = _dbos_module.DBOS.logger
        migrate = _dbos_module.DBOS.migrate
        patch = _dbos_module.DBOS.patch
        patch_async = _dbos_module.DBOS.patch_async
        read_stream = _dbos_module.DBOS.read_stream
        read_stream_async = _dbos_module.DBOS.read_stream_async
        read_stream_offset = _dbos_module.DBOS.read_stream_offset
        read_stream_offset_async = _dbos_module.DBOS.read_stream_offset_async
        recover_workflows = _dbos_module.DBOS.recover_workflows
        recover_workflows_async = _dbos_module.DBOS.recover_workflows_async
        recv = _dbos_module.DBOS.recv
        recv_async = _dbos_module.DBOS.recv_async
        register_queue = _dbos_module.DBOS.register_queue
        register_queue_async = _dbos_module.DBOS.register_queue_async
        required_roles = _dbos_module.DBOS.required_roles
        reserve_step = _dbos_module.DBOS.reserve_step
        reset_system_database = _dbos_module.DBOS.reset_system_database
        resume_workflow = _dbos_module.DBOS.resume_workflow
        resume_workflow_async = _dbos_module.DBOS.resume_workflow_async
        resume_workflows = _dbos_module.DBOS.resume_workflows
        resume_workflows_async = _dbos_module.DBOS.resume_workflows_async
        retrieve_queue = _dbos_module.DBOS.retrieve_queue
        retrieve_queue_async = _dbos_module.DBOS.retrieve_queue_async
        retrieve_workflow = _dbos_module.DBOS.retrieve_workflow
        retrieve_workflow_async = _dbos_module.DBOS.retrieve_workflow_async
        rewind_workflow = _dbos_module.DBOS.rewind_workflow
        rewind_workflow_async = _dbos_module.DBOS.rewind_workflow_async
        run_step = _dbos_module.DBOS.run_step
        run_step_async = _dbos_module.DBOS.run_step_async
        send = _dbos_module.DBOS.send
        send_async = _dbos_module.DBOS.send_async
        send_bulk = _dbos_module.DBOS.send_bulk
        send_bulk_async = _dbos_module.DBOS.send_bulk_async
        set_authentication = _dbos_module.DBOS.set_authentication
        set_event = _dbos_module.DBOS.set_event
        set_event_async = _dbos_module.DBOS.set_event_async
        set_latest_application_version = (
            _dbos_module.DBOS.set_latest_application_version
        )
        set_latest_application_version_async = (
            _dbos_module.DBOS.set_latest_application_version_async
        )
        set_workflow_delay = _dbos_module.DBOS.set_workflow_delay
        set_workflow_delay_async = _dbos_module.DBOS.set_workflow_delay_async
        shard_key = _dbos_module.DBOS.shard_key
        span = _dbos_module.DBOS.span
        step_id = _dbos_module.DBOS.step_id
        step_status = _dbos_module.DBOS.step_status
        store_external_object = _dbos_module.DBOS.store_external_object
        store_external_object_async = _dbos_module.DBOS.store_external_object_async
        tracer = _dbos_module.DBOS.tracer
        update_workflow_attributes = _dbos_module.DBOS.update_workflow_attributes
        update_workflow_attributes_async = (
            _dbos_module.DBOS.update_workflow_attributes_async
        )
        wait_first = _dbos_module.DBOS.wait_first
        wait_first_async = _dbos_module.DBOS.wait_first_async
        workflow_id = _dbos_module.DBOS.workflow_id
        write_stream = _dbos_module.DBOS.write_stream
        write_stream_async = _dbos_module.DBOS.write_stream_async
        AsyncSQLAlchemyDatasource = _dbos_module.AsyncSQLAlchemyDatasource
        ClientScheduleInput = _dbos_module.ClientScheduleInput
        DBOS = _dbos_module.DBOS
        DBOSClient = _dbos_module.DBOSClient
        DBOSConfig = _dbos_module.DBOSConfig
        DBOSConfiguredInstance = _dbos_module.DBOSConfiguredInstance
        DBOSContextEnsure = _dbos_module.DBOSContextEnsure
        DBOSContextSetAuth = _dbos_module.DBOSContextSetAuth
        DBOSPortableJSONSerializer = _dbos_module.DBOSPortableJSONSerializer
        DebouncerClient = _dbos_module.DebouncerClient
        DuplicationPolicy = _dbos_module.DuplicationPolicy
        DurableObject = _dbos_module.DurableObject
        DurableObjectState = _dbos_module.DurableObjectState
        EnqueueOptions = _dbos_module.EnqueueOptions
        ExternalObjectRef = _dbos_module.ExternalObjectRef
        ExternalStore = _dbos_module.ExternalStore
        KafkaMessage = _dbos_module.KafkaMessage
        PortableWorkflowError = _dbos_module.PortableWorkflowError
        PropagateOtelContext = _dbos_module.PropagateOtelContext
        Queue = _dbos_module.Queue
        SQLAlchemyDatasource = _dbos_module.SQLAlchemyDatasource
        ScheduleInput = _dbos_module.ScheduleInput
        SendMessage = _dbos_module.SendMessage
        Serializer = _dbos_module.Serializer
        SetEnqueueOptions = _dbos_module.SetEnqueueOptions
        SetShardKey = _dbos_module.SetShardKey
        SetWorkflowAttributes = _dbos_module.SetWorkflowAttributes
        SetWorkflowID = _dbos_module.SetWorkflowID
        SetWorkflowTimeout = _dbos_module.SetWorkflowTimeout
        StepInfo = _dbos_module.StepInfo
        StepOptions = _dbos_module.StepOptions
        StepReservation = _dbos_module.StepReservation
        VersionInfo = _dbos_module.VersionInfo
        WorkflowArchive = _dbos_module.WorkflowArchive
        WorkflowHandle = _dbos_module.WorkflowHandle
        WorkflowHandleAsync = _dbos_module.WorkflowHandleAsync
        WorkflowIDReusePolicy = _dbos_module.WorkflowIDReusePolicy
        WorkflowSchedule = _dbos_module.WorkflowSchedule
        WorkflowSerializationFormat = _dbos_module.WorkflowSerializationFormat
        WorkflowStatus = _dbos_module.WorkflowStatus
        WorkflowStatusString = _dbos_module.WorkflowStatusString
        cli = _dbos_module.cli
        error = _dbos_module.error
        make_pydantic_args_validator = _dbos_module.make_pydantic_args_validator
        pydantic_args_validator = _dbos_module.pydantic_args_validator
        run_dbos_database_migrations = _dbos_module.run_dbos_database_migrations
