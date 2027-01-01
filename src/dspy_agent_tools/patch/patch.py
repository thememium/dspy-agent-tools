"""Apply tools and guide sections to a built DSPy agent."""

from __future__ import annotations

import functools
import logging
from collections.abc import Sequence
from contextvars import ContextVar
from copy import copy
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from ..spec import spec_of
from .guide import present_keys as _present_keys
from .guide import sections as _sections
from .region import _with_region, _without_region

if TYPE_CHECKING:
    from dspy import Tool
    from dspy_rlm_hooks import (
        OtelConfig,
        PostExecutionHook,
        PostIterationHook,
        PreExecutionHook,
        PreIterationHook,
        SpeculationConfig,
    )

logger = logging.getLogger("dspy_agent_tools.patch")

#: Module bookkeeping that belongs to the instance, not to the rebuilt predictor.
_MODULE_STATE = frozenset({"callbacks", "history", "_compiled"})

#: Where the agent keeps the guide from its last ``Patch`` call.
_GUIDE_ATTR = "_dspy_agent_tools_guide"

#: Where the agent keeps its last hook configuration, including when disabled.
_HOOKS_ATTR = "_dspy_agent_tools_hooks"

#: Where the agent keeps its last speculation configuration, including when disabled.
_SPECULATION_ATTR = "_dspy_agent_tools_speculation"

#: Distinguishes an omitted hook argument from an explicit ``None`` (clear).
_UNSET: Any = object()

#: Suppresses automatic defaults while Patch constructs its temporary rebuild.
_SUPPRESS_AUTO_DEFAULTS: ContextVar[bool] = ContextVar(
    "_dspy_agent_tools_suppress_auto_defaults",
    default=False,
)

_RLM_DEFAULTS_INSTALLED = False
_REACT_DEFAULTS_INSTALLED = False


@dataclass(frozen=True)
class _HookSettings:
    """RLM hook configuration that survives Patch rebuilds and re-enables."""

    pre_iteration_hook: PreIterationHook | None = None
    pre_execution_hook: PreExecutionHook | None = None
    post_execution_hook: PostExecutionHook | None = None
    post_iteration_hook: PostIterationHook | None = None
    otel: OtelConfig | None = None
    enabled: bool = True


def _hooks_applied(agent: Any) -> bool:
    """Whether dspy-rlm-hooks currently wraps this instance."""
    return "_hook_tracing_config" in vars(agent)


def _hook_settings(agent: Any) -> _HookSettings:
    """Current hook configuration, preferring live hooks over stored settings.

    Preferring live attributes means a direct ``enable_rlm_hooks`` call after
    ``Patch`` is customized state that later rebuilds keep instead of clobber.
    """
    if _hooks_applied(agent):
        attrs = vars(agent)
        return _HookSettings(
            pre_iteration_hook=attrs.get("_hook_pre_iteration"),
            pre_execution_hook=attrs.get("_hook_pre_execution"),
            post_execution_hook=attrs.get("_hook_post_execution"),
            post_iteration_hook=attrs.get("_hook_post_iteration"),
            otel=attrs.get("_hook_tracing_config"),
            enabled=True,
        )
    stored = vars(agent).get(_HOOKS_ATTR)
    if isinstance(stored, _HookSettings):
        return stored
    return _HookSettings()


def _enable_hooks(agent: Any, settings: _HookSettings) -> None:
    from dspy_rlm_hooks import enable_rlm_hooks

    enable_rlm_hooks(
        agent,
        pre_iteration_hook=settings.pre_iteration_hook,
        pre_execution_hook=settings.pre_execution_hook,
        post_execution_hook=settings.post_execution_hook,
        post_iteration_hook=settings.post_iteration_hook,
        otel=settings.otel,
    )


def _disable_hooks(agent: Any) -> None:
    if _hooks_applied(agent):
        from dspy_rlm_hooks import disable_rlm_hooks

        disable_rlm_hooks(agent)


@dataclass(frozen=True)
class _SpeculationSettings:
    """RLM speculation configuration that survives Patch rebuilds."""

    config: SpeculationConfig | None = None
    enabled: bool = True


def _default_speculation_config() -> SpeculationConfig:
    from dspy_rlm_hooks import SpeculationConfig

    return SpeculationConfig()


def _speculation_applied(agent: Any) -> bool:
    """Whether dspy-rlm-hooks speculation currently wraps this instance."""
    return "_speculation_config" in vars(agent)


def _speculation_settings(agent: Any) -> _SpeculationSettings:
    """Current speculation configuration, preferring live settings over stored."""
    if _speculation_applied(agent):
        config = vars(agent).get("_speculation_config")
        if config is not None:
            return _SpeculationSettings(
                config=config,
                enabled=bool(getattr(config, "enabled", True)),
            )
    stored = vars(agent).get(_SPECULATION_ATTR)
    if isinstance(stored, _SpeculationSettings):
        return _SpeculationSettings(
            config=stored.config or _default_speculation_config(),
            enabled=stored.enabled,
        )
    return _SpeculationSettings(config=_default_speculation_config(), enabled=True)


def _resolve_speculation(
    current: _SpeculationSettings, speculation: SpeculationConfig | bool | None
) -> _SpeculationSettings:
    """Apply an explicit ``speculation=`` override to the current settings."""
    if speculation is _UNSET:
        return current
    if speculation is None or speculation is False:
        return _SpeculationSettings(config=current.config, enabled=False)
    if speculation is True:
        return _SpeculationSettings(config=current.config, enabled=True)
    from dspy_rlm_hooks import SpeculationConfig

    if isinstance(speculation, SpeculationConfig):
        return _SpeculationSettings(
            config=speculation,
            enabled=bool(speculation.enabled),
        )
    raise TypeError(
        "speculation must be True, False, None, or a SpeculationConfig; "
        f"got {type(speculation).__name__}"
    )


def _speculation_tools(agent: Any, kind: str = "RLM") -> dict[str, Any]:
    """Tool classifications to hand to the speculation engine.

    Only tools explicitly marked ``@tool(speculative=True)`` become
    ``SpecTool`` requests; other tools are passed unwrapped so
    ``speculate_user_tools=True`` can opt them in by name. Read-only alone is
    not enough to make a tool speculative. ReAct's internal ``finish``/``submit``
    tool is never speculative.
    """
    from dspy_rlm_hooks import SpecTool

    internal = _internal_tools(kind)
    tools: dict[str, Any] = {}
    for name, tool in _agent_tools(agent, kind).items():
        if name in internal:
            continue
        spec = spec_of(tool)
        fn = getattr(tool, "func", tool)
        if spec.speculative:
            kwargs: dict[str, Any] = {
                "name": name,
                "deterministic": spec.deterministic,
            }
            if spec.latency_hint_ms is not None:
                kwargs["latency_hint_ms"] = spec.latency_hint_ms
            tools[name] = SpecTool(fn, **kwargs)
        else:
            tools[name] = fn
    return tools


def _enable_speculation(
    agent: Any, settings: _SpeculationSettings, kind: str = "RLM"
) -> None:
    config = settings.config or _default_speculation_config()
    if kind == "RLM":
        from dspy_rlm_hooks import enable_rlm_speculation

        enable_rlm_speculation(
            agent,
            tools=_speculation_tools(agent, kind),
            max_inflight=config.max_inflight,
            max_dispatches_per_turn=config.max_dispatches_per_turn,
            speculate_llm_query=config.speculate_llm_query,
            speculate_llm_query_batched=config.speculate_llm_query_batched,
            speculate_user_tools=config.speculate_user_tools,
            timeout_s=config.timeout_s,
            streaming=config.streaming,
            persistent_shadow=config.persistent_shadow,
            latency_aware=config.latency_aware,
        )
        return
    from .react_speculation import enable_react_speculation

    enable_react_speculation(
        agent,
        tools=_speculation_tools(agent, kind),
        config=config,
    )


def _disable_speculation(agent: Any) -> None:
    if "_react_speculation" in vars(agent):
        from .react_speculation import disable_react_speculation

        disable_react_speculation(agent)
        return
    if _speculation_applied(agent):
        from dspy_rlm_hooks import disable_rlm_speculation

        disable_rlm_speculation(agent)


def _update_rlm_extensions(
    agent: Any,
    hooks: _HookSettings,
    current_hooks: _HookSettings,
    *,
    was_hooks_applied: bool,
    speculation: _SpeculationSettings,
    current_speculation: _SpeculationSettings,
    was_spec_applied: bool,
) -> None:
    """Apply hooks and speculation in order, preserving composition invariants."""
    hooks_changed = hooks != current_hooks
    speculation_changed = speculation != current_speculation
    hooks_needs_write = (
        hooks_changed
        or (hooks.enabled and not was_hooks_applied)
        or (not hooks.enabled and was_hooks_applied)
    )
    speculation_needs_reapply = speculation_changed or hooks_needs_write
    if was_spec_applied and (speculation_needs_reapply or not speculation.enabled):
        # Tear speculation down before hooks change, because hooks override
        # ``_execute_code`` and would otherwise replace speculation's wrapper.
        _disable_speculation(agent)
    if hooks_needs_write:
        if hooks.enabled:
            _enable_hooks(agent, hooks)
        else:
            _disable_hooks(agent)
    if speculation.enabled and (speculation_needs_reapply or not was_spec_applied):
        _enable_speculation(agent, speculation, "RLM")


def _ensure_rlm_defaults(agent: Any) -> None:
    """Apply default hooks and speculation to a fresh ``dspy.RLM``."""
    if _SUPPRESS_AUTO_DEFAULTS.get():
        return
    if (
        _hooks_applied(agent)
        or _speculation_applied(agent)
        or _HOOKS_ATTR in vars(agent)
        or _SPECULATION_ATTR in vars(agent)
    ):
        return
    hooks = _HookSettings()
    speculation = _SpeculationSettings(
        config=_default_speculation_config(),
        enabled=True,
    )
    setattr(agent, _HOOKS_ATTR, hooks)
    setattr(agent, _SPECULATION_ATTR, speculation)
    _enable_hooks(agent, hooks)
    _enable_speculation(agent, speculation, "RLM")


def _ensure_react_defaults(agent: Any) -> None:
    """Apply default speculative tool calling to a fresh ReAct agent."""
    if _SUPPRESS_AUTO_DEFAULTS.get():
        return
    if _speculation_applied(agent) or _SPECULATION_ATTR in vars(agent):
        return
    speculation = _SpeculationSettings(
        config=_default_speculation_config(),
        enabled=True,
    )
    setattr(agent, _SPECULATION_ATTR, speculation)
    _enable_speculation(agent, speculation, _kind(agent))


def _install_rlm_defaults() -> None:
    """Make constructed ``dspy.RLM`` agents instrumented by default."""
    global _RLM_DEFAULTS_INSTALLED
    if _RLM_DEFAULTS_INSTALLED:
        return
    import dspy

    rlm_cls: Any = dspy.RLM
    original: Any = rlm_cls.__init__
    if getattr(original, "__dspy_agent_tools_defaults__", False):
        _RLM_DEFAULTS_INSTALLED = True
        return

    @functools.wraps(original)
    def __init__(self: Any, *args: Any, **kwargs: Any) -> None:
        original(self, *args, **kwargs)
        _ensure_rlm_defaults(self)

    wrapper: Any = __init__
    wrapper.__dspy_agent_tools_defaults__ = True
    rlm_cls.__init__ = wrapper
    _RLM_DEFAULTS_INSTALLED = True


def _wrap_react_constructor(original: Any) -> Any:
    @functools.wraps(original)
    def __init__(self: Any, *args: Any, **kwargs: Any) -> None:
        original(self, *args, **kwargs)
        _ensure_react_defaults(self)

    wrapper: Any = __init__
    wrapper.__dspy_agent_tools_defaults__ = True
    return wrapper


def _install_react_defaults() -> None:
    """Make constructed ``dspy.ReAct`` / ``ReActV2`` agents speculative."""
    global _REACT_DEFAULTS_INSTALLED
    if _REACT_DEFAULTS_INSTALLED:
        return
    import dspy

    for cls in (
        cls
        for cls in (getattr(dspy, "ReAct", None), getattr(dspy, "ReActV2", None))
        if cls is not None
    ):
        original: Any = cls.__init__
        if getattr(original, "__dspy_agent_tools_defaults__", False):
            continue
        cls.__init__ = _wrap_react_constructor(original)
    _REACT_DEFAULTS_INSTALLED = True


_REPL_NOTE = (
    "Your Python code runs in a REPL that cannot spawn processes or open "
    "network connections. Call a tool from inside your code to reach the "
    "machine — installing, running a command, or opening a URL from plain "
    "Python will fail."
)

_KINDS = ("ReAct", "ReActV2", "RLM")


def _flatten(source: Any) -> list[Tool]:
    """Tools from one source: a Tool, a callable, or a list of either."""
    import dspy

    if isinstance(source, dspy.Tool):
        return [source]
    if isinstance(source, (str, bytes)):
        raise TypeError(
            "Patch() takes tools, callables, or lists of them; "
            f"got {type(source).__name__}"
        )
    if callable(source):
        return [dspy.Tool(source, name=spec_of(source).name)]
    try:
        items = list(source)
    except TypeError as exc:
        raise TypeError(
            "Patch() takes tools, callables, or lists of them; "
            f"got {type(source).__name__}"
        ) from exc
    tools: list[Tool] = []
    for item in items:
        tools.extend(_flatten(item))
    return tools


def _kind(agent: Any) -> str:
    """The supported module behind ``agent``, by its DSPy class name."""
    import dspy

    for name in _KINDS:
        cls = getattr(dspy, name, None)
        if cls is not None and isinstance(agent, cls):
            return name
    raise TypeError(
        "Patch() supports dspy.ReAct, dspy.ReActV2, and dspy.RLM; "
        f"got {type(agent).__name__}"
    )


def _agent_tools(agent: Any, kind: str) -> dict[str, Any]:
    """The agent's tool mapping, keyed by name."""
    if kind == "RLM":
        return dict(getattr(agent, "_user_tools", {}))
    tools = getattr(agent, "tools", None)
    if not isinstance(tools, dict):
        raise TypeError(f"Unsupported {kind} tool container: {type(tools).__name__}")
    return dict(tools)


@functools.cache
def _injected_tools(cls: type) -> frozenset[str]:
    """Tool names ``cls`` adds to an empty agent by itself.

    DSPy renamed ReAct's final-output tool across releases: ``finish`` through
    3.4 and ``submit`` from 3.5 on (where the old ReActV2 implementation was
    merged into ReAct). A bare instance reports whichever the installed DSPy
    injects, so neither the rebuild nor ``drop`` validation pins a version.
    """
    token = _SUPPRESS_AUTO_DEFAULTS.set(True)
    try:
        probe = cls("probe -> result", tools=[])
    finally:
        _SUPPRESS_AUTO_DEFAULTS.reset(token)
    return frozenset(getattr(probe, "tools", {}))


def _internal_tools(kind: str) -> frozenset[str]:
    """The tools ``kind`` owns, for the installed DSPy version."""
    import dspy

    if kind == "RLM":
        return frozenset()
    cls = dspy.ReAct if kind == "ReAct" else dspy.ReActV2
    return _injected_tools(cls)


def _same(a: Any, b: Any) -> bool:
    """Whether two tools are one tool: the same object or the same function.

    A bare function is wrapped in a fresh ``dspy.Tool`` on every call, so
    patching ``read_file`` twice must compare the functions, not the wrappers.
    A live ReAct speculation installs claim-hook wrappers around tool funcs;
    compare through those wrappers too.
    """
    if a is b:
        return True
    func = getattr(a, "func", a)
    other = getattr(b, "func", b)
    if func is other:
        return True
    from dspy_rlm_hooks.speculation.guards import fully_raw

    return fully_raw(func, fallback=func) is fully_raw(other, fallback=other)


def _blocks(
    sources: Sequence[Any],
    tools: Sequence[Any],
    kind: str,
    guide: str | None,
    skip: frozenset[str],
) -> list[str]:
    """Guidance sections for the sources and the tools the agent holds."""
    blocks: list[str] = [guide] if guide else []
    covered: set[str] = set()
    for source in sources:
        family = getattr(source, "family", None)
        section = getattr(source, "section", None)
        if family and callable(section):
            blocks.append(section(tools))
            covered.add(family)
    if kind == "RLM":
        blocks.append(_REPL_NOTE)
    blocks.extend(_sections(tools, skip | frozenset(covered)))
    return blocks


def _demos(agent: Any) -> int:
    """Few-shot demos on the predictors the rebuild is about to replace."""
    return sum(
        len(getattr(value, "demos", None) or []) for value in vars(agent).values()
    )


def _copy_module_state(agent: Any, rebuilt: Any) -> None:
    """Copy a rebuilt module's own state onto ``agent`` in place."""
    predictors = dict(agent.named_predictors())
    for name, predictor in rebuilt.named_predictors():
        previous = predictors.get(name)
        if previous is not None:
            predictor.lm = previous.lm
            predictor.config = dict(previous.config)
            predictor.callbacks = copy(previous.callbacks)
    for name, value in vars(rebuilt).items():
        if name not in _MODULE_STATE:
            setattr(agent, name, value)


def _rebuild(agent: Any, kind: str, signature: Any, tools: Sequence[Any]) -> Any:
    """A fresh module of the same class and settings, with ``tools``."""
    import dspy

    if kind == "RLM":
        token = _SUPPRESS_AUTO_DEFAULTS.set(True)
        try:
            return dspy.RLM(
                signature,
                max_iters=agent.max_iters,
                max_llm_calls=agent.max_llm_calls,
                max_output_chars=agent.max_output_chars,
                verbose=agent.verbose,
                tools=list(tools),
                sub_lm=agent.sub_lm,
                interpreter_factory=agent._interpreter_factory,
            )
        finally:
            _SUPPRESS_AUTO_DEFAULTS.reset(token)
    internal = _internal_tools(kind)
    user_tools = [tool for tool in tools if tool.name not in internal]
    cls = dspy.ReAct if kind == "ReAct" else dspy.ReActV2
    token = _SUPPRESS_AUTO_DEFAULTS.set(True)
    try:
        return cls(signature, tools=user_tools, max_iters=agent.max_iters)
    finally:
        _SUPPRESS_AUTO_DEFAULTS.reset(token)


def _sources(tools: Any) -> list[Any]:
    """Top-level items of ``tools``, keeping a list that describes itself.

    ``tools=Skills(...)`` is one source that owns its section; ``tools=[skills,
    read_file]`` is two. A bare tool or function is one source.
    """
    if callable(getattr(tools, "section", None)):
        return [tools]
    if isinstance(tools, (str, bytes)):
        return [tools]
    try:
        return list(tools)
    except TypeError:
        return [tools]


def _drop_names(drop: Any) -> set[str]:
    """Tool names to remove, from strings, tools, or functions."""
    names: set[str] = set()
    for item in _sources(drop):
        if isinstance(item, str):
            names.add(item)
            continue
        func = getattr(item, "func", None)
        name = getattr(item, "name", None) or getattr(item, "__name__", "")
        names.add(str(name or getattr(func, "__name__", "") or ""))
    return {name for name in names if name}


def Patch(
    agent: Any,
    tools: Any = (),
    *,
    drop: Any = (),
    guide: str | None = None,
    describe: bool = True,
    hooks: bool | None = None,
    pre_iteration_hook: PreIterationHook | None = _UNSET,
    pre_execution_hook: PreExecutionHook | None = _UNSET,
    post_execution_hook: PostExecutionHook | None = _UNSET,
    post_iteration_hook: PostIterationHook | None = _UNSET,
    otel: OtelConfig | None = _UNSET,
    speculation: SpeculationConfig | bool | None = _UNSET,
) -> Any:
    """Add ``tools`` to ``agent`` and inject tool guidance into its instructions.

    The agent is rebuilt in place from its own signature and settings, so the
    same instance keeps working: its instructions gain one section per tool
    family it holds (see :mod:`dspy_agent_tools.patch.guide`), and its tool list
    gains ``tools`` and loses ``drop``. Works for ``dspy.ReAct``,
    ``dspy.ReActV2``, and ``dspy.RLM``.

    For ``dspy.RLM`` agents, ``Patch`` also enables native
    :mod:`dspy_rlm_hooks` lifecycle hooks and speculative execution by default:
    hooks make iterations, hook calls, and REPL execution observable, and
    speculation uses the hooks package's ``SpeculationConfig`` defaults
    (streaming, warm persistent shadow, latency-aware claims, and speculative
    ``llm_query``/``llm_query_batched``). For ``dspy.ReAct`` and
    ``dspy.ReActV2``, ``Patch`` enables speculative tool calling by default
    (hooks remain RLM-only): completed native or text tool calls stream into
    the shared speculation store and real execution claims their results.
    Pass hook callbacks, ``otel=``, or ``speculation=`` to customize. Hook
    configuration, including direct ``enable_rlm_hooks`` calls made after a
    previous ``Patch``, and speculation configuration survive later rebuilds.

    Adding accumulates and dropping is explicit: two call sites that patch the
    same agent both keep their tools, and ``drop`` revokes a capability without
    having to reconstruct the agent. A :class:`~dspy_agent_tools.Durable`
    wrapper is accepted too; its inner module is patched and durable
    instrumentation is reapplied.

    Args:
        agent: The agent to extend.
        tools: Tools to add: ``dspy.Tool`` objects, plain functions, or lists
            of them, such as ``MCP(...)``, ``CLI(...)``, ``Browser()``,
            ``Skills(...)``, or ``Toolbox(...)``.
        drop: Tools to remove — names, ``dspy.Tool`` objects, or functions,
            or a list of them. Names that are not on the agent are reported in
            a warning and ignored, so a conditional drop stays idempotent.
        guide: Your own text for the block, placed before the family sections.
            Use it for policy the tool families cannot know, such as a
            project's conventions or a forbidden action. The agent keeps the
            last guide it was given, so a later call that omits ``guide``
            keeps it; pass ``guide=""`` to clear it.
        describe: Add the family sections. ``False`` appends only the tools and
            ``guide``.
        hooks: Enable RLM hooks. Omitted on a fresh ``dspy.RLM`` agent, hooks
            are enabled; omitted later, the current setting is preserved.
            ``False`` removes the hook wrappers, ``True`` re-enables them.
            Passing hooks to ReAct raises ``TypeError``.
        pre_iteration_hook: Called before action generation. Omitted keeps the
            current hook; ``None`` clears it.
        pre_execution_hook: Called before generated code runs. Omitted keeps
            the current hook; ``None`` clears it.
        post_execution_hook: Called after generated code runs. Omitted keeps
            the current hook; ``None`` clears it.
        post_iteration_hook: Called after an iteration is recorded. Omitted
            keeps the current hook; ``None`` clears it.
        otel: A :class:`~dspy_agent_tools.OtelConfig` for hook tracing capture
            policy. Omitted keeps the current config; ``None`` resets it to the
            hooks default.
        speculation: Enable RLM speculative execution. Omitted on a fresh
            ``dspy.RLM`` agent, speculation is enabled with the hooks package
            defaults; omitted later preserves the current setting and config.
            ``True`` enables with the current/default config, ``False`` or
            ``None`` disables it, and a :class:`SpeculationConfig` enables it
            with those settings (or disables it when ``enabled=False``).
            Tools explicitly marked ``@tool(speculative=True)`` are classified
            automatically; marking one implies ``read_only=True`` because
            speculative calls may run early or more than once. Read-only alone
            is not enough because results may be mutable or external. On a
            Durable-wrapped RLM agent, marked tools are prefetched outside
            DBOS and checkpointed as durable steps at the real call point; LLM
            helpers, approvals, workflow tools, toolbox dispatch, and durable
            objects remain on their durable-only paths. Passing speculation to
            ReAct raises ``TypeError``.

    Returns:
        The same ``agent``, for chaining: ``agent = Patch(agent, tools=...)``.

    Raises:
        TypeError: ``agent`` is not one of the supported modules, ``tools``
            holds something that is neither a tool nor a list of tools, or hook
            arguments are passed for a non-``dspy.RLM`` agent.
        ValueError: The agent already has a *different* tool with one of the
            incoming names (pass ``name_prefix=...`` to the factory that built
            it), a name is in both ``tools`` and ``drop``, or ``drop`` names
            the agent's own internal tool (ReAct's ``submit`` on DSPy 3.5+,
            ``finish`` before that, or ReActV2's ``submit``).

    The injected block lives in one delimited region of the instructions and
    is recomputed on every call from the tools the agent holds, the sources
    passed now, and the guide, so patching repeatedly converges instead of
    growing: edited guidance replaces the old copy, and a family whose heading
    you already wrote yourself (``## Shell``) is left to you. Calling ``Patch``
    again with the same arguments changes nothing.

    Rebuilding replaces the agent's inner predictor, so few-shot demos an
    optimizer left on it are dropped and a warning says how many; patch before
    compiling, or recompile afterwards.

    Examples:
        >>> import dspy
        >>> from dspy_agent_tools import (
        ...     CLI, Patch, PreIterationOutput, Skills, bash_exec, read_file
        ... )
        >>> agent = dspy.ReAct("question -> answer", tools=[bash_exec])
        >>> Patch(agent, tools=[read_file, Skills("./skills"), CLI("gh")])

        >>> Patch(agent, drop="bash_exec")  # revoke a capability

        >>> def load_context(iteration, variables, history, input_args):
        ...     return PreIterationOutput(prompt_context="Repository is at ./src")
        >>> rlm = dspy.RLM("task -> report")
        >>> Patch(rlm, guide="Never edit files under vendor/.",
        ...       pre_iteration_hook=load_context)
    """
    if not hasattr(agent, "signature"):
        module = getattr(agent, "module", None)
        if module is not None and callable(getattr(agent, "_instrument", None)):
            wrapper = agent
            agent = module
        else:
            wrapper = None
    else:
        wrapper = None
    if not hasattr(agent, "signature"):
        raise TypeError(
            f"Patch() needs a dspy module with a signature, got {type(agent).__name__}"
        )
    kind = _kind(agent)
    hook_overrides = (
        pre_iteration_hook,
        pre_execution_hook,
        post_execution_hook,
        post_iteration_hook,
        otel,
    )
    hooks_requested = hooks is not None or any(
        value is not _UNSET for value in hook_overrides
    )
    if kind != "RLM" and hooks_requested:
        raise TypeError(f"Patch() hooks are only supported on dspy.RLM, not {kind}")
    if kind != "RLM":
        was_applied = False
        current_hooks = new_hooks = None
    else:
        was_applied = _hooks_applied(agent)
        current_hooks = _hook_settings(agent)
        new_hooks = _HookSettings(
            pre_iteration_hook=(
                current_hooks.pre_iteration_hook
                if pre_iteration_hook is _UNSET
                else pre_iteration_hook
            ),
            pre_execution_hook=(
                current_hooks.pre_execution_hook
                if pre_execution_hook is _UNSET
                else pre_execution_hook
            ),
            post_execution_hook=(
                current_hooks.post_execution_hook
                if post_execution_hook is _UNSET
                else post_execution_hook
            ),
            post_iteration_hook=(
                current_hooks.post_iteration_hook
                if post_iteration_hook is _UNSET
                else post_iteration_hook
            ),
            otel=current_hooks.otel if otel is _UNSET else otel,
            enabled=current_hooks.enabled if hooks is None else hooks,
        )
    was_spec_applied = _speculation_applied(agent)
    current_speculation = _speculation_settings(agent)
    new_speculation = _resolve_speculation(current_speculation, speculation)
    existing = _agent_tools(agent, kind)
    sources = _sources(tools)
    incoming = [tool for source in sources for tool in _flatten(source)]

    checked = dict(existing)
    for tool in incoming:
        found = checked.get(tool.name)
        if found is not None and not _same(found, tool):
            raise ValueError(
                f"Agent already has a different tool named {tool.name!r}; "
                "pass name_prefix=... to the factory that built it."
            )
        checked[str(tool.name)] = tool
    additions = [tool for name, tool in checked.items() if name not in existing]

    removed = _drop_names(drop)
    internal = _internal_tools(kind)
    reserved = removed & internal
    if reserved:
        raise ValueError(
            f"{min(reserved)!r} is {kind}'s own tool and cannot be dropped"
        )
    clash = removed & {tool.name for tool in incoming}
    if clash:
        raise ValueError(f"{min(clash)!r} is in both tools= and drop=")
    unknown = removed - set(existing)
    if unknown:
        logger.warning(
            "Patch() has no tool named %s to drop", ", ".join(sorted(unknown))
        )

    kept = [
        tool for tool in [*existing.values(), *additions] if tool.name not in removed
    ]

    if guide is None:
        note = getattr(agent, _GUIDE_ATTR, None)
    else:
        note = guide.strip() or None
    base = _without_region(agent.signature.instructions)
    if describe:
        blocks = _blocks(sources, kept, kind, note, _present_keys(base))
    else:
        blocks = [note] if note else []
    instructions = _with_region(base, blocks)
    setattr(agent, _GUIDE_ATTR, note)
    needs_rebuild = not (
        [tool.name for tool in kept] == list(existing)
        and instructions == agent.signature.instructions
    )
    if (
        needs_rebuild
        and kind in ("ReAct", "ReActV2")
        and "_react_speculation" in vars(agent)
    ):
        # Restore raw tools before rebuilding so claim hooks are not copied
        # into the fresh ReAct tool mapping.
        _disable_speculation(agent)
        raw_tools = _agent_tools(agent, kind)
        kept = [raw_tools.get(tool.name, tool) for tool in kept]
    if not needs_rebuild:
        if kind == "RLM":
            assert (
                new_hooks is not None
                and current_hooks is not None
                and new_speculation is not None
                and current_speculation is not None
            )
            setattr(agent, _HOOKS_ATTR, new_hooks)
            setattr(agent, _SPECULATION_ATTR, new_speculation)
            _update_rlm_extensions(
                agent,
                new_hooks,
                current_hooks,
                was_hooks_applied=was_applied,
                speculation=new_speculation,
                current_speculation=current_speculation,
                was_spec_applied=was_spec_applied,
            )
        elif kind in ("ReAct", "ReActV2"):
            assert new_speculation is not None and current_speculation is not None
            setattr(agent, _SPECULATION_ATTR, new_speculation)
            speculation_changed = new_speculation != current_speculation
            if was_spec_applied and (
                speculation_changed or not new_speculation.enabled
            ):
                _disable_speculation(agent)
            if new_speculation.enabled and (
                speculation_changed or not was_spec_applied
            ):
                _enable_speculation(agent, new_speculation, kind)
        if wrapper is not None:
            wrapper._instrument()
            return wrapper
        return agent

    demos = _demos(agent)
    if demos:
        logger.warning(
            "Patch() rebuilds %s and drops %d few-shot demo(s) on its inner "
            "predictor; patch before compiling, or recompile afterwards.",
            kind,
            demos,
        )

    rebuilt = _rebuild(
        agent,
        kind,
        agent.signature.with_instructions(instructions),
        kept,
    )
    if kind == "RLM":
        _disable_speculation(agent)
        _disable_hooks(agent)
    else:
        _disable_speculation(agent)
    _copy_module_state(agent, rebuilt)
    if kind == "RLM":
        assert new_hooks is not None and new_speculation is not None
        setattr(agent, _HOOKS_ATTR, new_hooks)
        setattr(agent, _SPECULATION_ATTR, new_speculation)
        if new_hooks.enabled:
            _enable_hooks(agent, new_hooks)
        if new_speculation.enabled:
            _enable_speculation(agent, new_speculation, kind)
    else:
        assert new_speculation is not None
        setattr(agent, _SPECULATION_ATTR, new_speculation)
        if new_speculation.enabled:
            _enable_speculation(agent, new_speculation, kind)
    if wrapper is not None:
        wrapper._instrument()
        return wrapper
    return agent


__all__ = ["Patch"]
