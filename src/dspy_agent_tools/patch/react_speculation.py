"""Speculative tool calling for DSPy ReAct agents.

ReAct decides concrete tool calls in its model output.  Two streaming shapes are
supported:

* :class:`dspy.ReActV2` / DSPy 3.5+ ``dspy.ReAct`` (``tool_calls`` output):
  native provider tool-call deltas and text/JSON ``tool_calls`` fields.
* legacy :class:`dspy.ReAct` (``next_tool_name`` + ``next_tool_args``).

A completed speculatable call is dispatched immediately through the hooks
:class:`~dspy_rlm_hooks.Speculator`, overlapping execution with the rest of
model generation.  Real execution uses the same claiming hooks as RLM, so a
claimed call returns the prefetched result and a miss runs the normal tool.
Unclaimed calls are evicted at turn end.
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import contextvars
import json
import threading
from contextlib import suppress
from dataclasses import dataclass
from typing import Any

from dspy.primitives.module import Module
from dspy.streaming import StreamListener
from dspy_rlm_hooks import SpeculationConfig, Speculator
from dspy_rlm_hooks.speculation import canonical_hash
from dspy_rlm_hooks.speculation.tool import SpeculativeToolRequest

_UNSET: Any = object()


def _get(obj: Any, key: str, default: Any = None) -> Any:
    """Read a field from either a dict or an SDK response object."""
    if isinstance(obj, dict):
        return obj.get(key, default)
    return getattr(obj, key, default)


def _bound(obj: Any, name: str) -> Any:
    """Fetch a bound method without triggering Module.forward warnings."""
    return object.__getattribute__(obj, name)


def _adapter_parse_failure(exc: BaseException) -> BaseException | None:
    """Unwrap the single parse failure emitted by DSPy streamify."""
    from dspy.utils.exceptions import AdapterParseError

    if isinstance(exc, AdapterParseError):
        return exc
    if isinstance(exc, BaseExceptionGroup) and len(exc.exceptions) == 1:
        return _adapter_parse_failure(exc.exceptions[0])
    return None


def _run_coroutine(coro: Any) -> Any:
    """Run a coroutine, using a private thread if the caller owns a loop."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)

    context = contextvars.copy_context()
    outcome: dict[str, Any] = {}

    def runner() -> None:
        try:
            outcome["value"] = asyncio.run(coro)
        except BaseException as exc:  # noqa: BLE001 - re-raised in the caller
            outcome["error"] = exc

    thread = threading.Thread(target=context.run, args=(runner,), daemon=True)
    thread.start()
    thread.join()
    if "error" in outcome:
        raise outcome["error"]
    return outcome["value"]


async def _consume_react_stream(astream: Any, kwargs: dict[str, Any]) -> Any:
    """Drain a streamify generator and return its final Prediction."""
    from dspy.primitives.prediction import Prediction

    prediction: Any = None
    stream = None
    try:
        stream = astream(**kwargs)
        async for item in stream:
            if prediction is not None:
                continue
            if isinstance(item, Prediction):
                prediction = item
    except concurrent.futures.CancelledError:
        raise
    except Exception:
        if prediction is not None:
            return prediction
        raise
    finally:
        close = getattr(stream, "aclose", None)
        if close is not None:
            with suppress(Exception):
                await close()
    return prediction


class _ReactProgram(Module):
    """Minimal program wrapper exposing the predictor to DSPy streamify."""

    def __init__(self, predictor: Any, call: Any) -> None:
        super().__init__()
        self._predictor = predictor
        self._call = call

    def named_predictors(self) -> list[tuple[str, Any]]:
        return [("react", self._predictor)]

    async def acall(self, **kwargs: Any) -> Any:
        return await self._call(kwargs)


def _async_runner(fn: Any) -> Any:
    async def call(kwargs: dict[str, Any]) -> Any:
        return await fn(**kwargs)

    return call


def _sync_runner(fn: Any) -> Any:
    async def call(kwargs: dict[str, Any]) -> Any:
        from anyio import to_thread
        from dspy.dsp.utils.settings import thread_local_overrides
        from dspy.dsp.utils.utils import dotdict

        parent_overrides = thread_local_overrides.get().copy()

        def run() -> Any:
            original = thread_local_overrides.get()
            token = thread_local_overrides.set(
                dotdict({**original, **parent_overrides})
            )
            try:
                return fn(**kwargs)
            finally:
                thread_local_overrides.reset(token)

        return await to_thread.run_sync(run, abandon_on_cancel=False)

    return call


class _TurnState:
    """Per-prediction dispatch bookkeeping and streaming parsers."""

    def __init__(self, controller: ReactSpeculation) -> None:
        self.controller = controller
        self._streamed: dict[tuple[str, str], int] = {}
        self.legacy_name = ""
        self.legacy_args = ""
        self.legacy_dispatched = False

    def _key(self, name: str, args: dict[str, Any]) -> tuple[str, str]:
        return (name, canonical_hash(name, (), dict(args)))

    def dispatch_call(self, name: str, args: dict[str, Any] | None) -> bool:
        call_args = dict(args or {})
        future = self.controller.spec.dispatch(name, (), call_args, source="react")
        return future is not None

    def dispatch_stream(self, name: str, args: dict[str, Any]) -> None:
        if self.dispatch_call(name, args):
            key = self._key(name, args)
            self._streamed[key] = self._streamed.get(key, 0) + 1

    def dispatch_final(self, calls: list[tuple[str, dict[str, Any]]]) -> None:
        for name, args in calls:
            key = self._key(name, args)
            available = self._streamed.get(key, 0)
            if available:
                self._streamed[key] = available - 1
                continue
            self.dispatch_call(name, args)

    def feed_legacy(self, field_name: str, chunk: str) -> None:
        if field_name == "next_tool_name":
            self.legacy_name += chunk
        elif field_name == "next_tool_args":
            self.legacy_args += chunk
        if self.legacy_dispatched:
            return
        name = self.legacy_name.strip().strip('"').strip("'")
        if not name:
            return
        try:
            args = json.loads(self.legacy_args) if self.legacy_args.strip() else None
        except (json.JSONDecodeError, TypeError):
            return
        if not isinstance(args, dict):
            return
        self.legacy_dispatched = True
        self.dispatch_stream(name, args)


class _ToolCallsTextParser:
    """Extract complete tool-call objects from a streaming ``tool_calls`` field."""

    def __init__(self, emit: Any) -> None:
        self._emit = emit
        self._buffer = ""
        self._index: int | None = None
        self._done = False
        self._decoder = json.JSONDecoder()

    def feed(self, chunk: str) -> None:
        if self._done or not chunk:
            return
        self._buffer += chunk
        if self._index is None:
            key = self._buffer.find('"tool_calls"')
            if key < 0:
                return
            bracket = self._buffer.find("[", key + len('"tool_calls"'))
            if bracket < 0:
                return
            self._index = bracket + 1

        while not self._done:
            while (
                self._index < len(self._buffer)
                and self._buffer[self._index] in " \t\r\n,"
            ):
                self._index += 1
            if self._index >= len(self._buffer):
                return
            if self._buffer[self._index] == "]":
                self._done = True
                return
            try:
                obj, end = self._decoder.raw_decode(self._buffer, self._index)
            except json.JSONDecodeError:
                return
            self._index = end
            if isinstance(obj, dict):
                name = obj.get("name")
                function = obj.get("function")
                if not name and isinstance(function, dict):
                    name = function.get("name")
                if "args" in obj:
                    args = obj["args"]
                elif "arguments" in obj:
                    args = obj["arguments"]
                elif isinstance(function, dict):
                    args = function.get("arguments", {})
                else:
                    args = {}
                if isinstance(args, str):
                    try:
                        args = json.loads(args)
                    except (json.JSONDecodeError, TypeError):
                        args = {}
                if name:
                    self._emit(str(name), args if isinstance(args, dict) else {})


@dataclass
class _NativeCallState:
    name: str = ""
    args_raw: str = ""
    args_obj: dict[str, Any] | None = None
    dispatched: bool = False


class _AdapterListenerMixin:
    """Register DSPy adapter subclass names with StreamListener."""

    adapter_identifiers: dict[str, Any]

    def _register_adapter_name(self) -> None:
        from dspy import settings

        adapter = settings.adapter
        if adapter is None:
            return
        name = type(adapter).__name__
        if name in self.adapter_identifiers:
            return
        for base in type(adapter).__mro__[1:]:
            if base.__name__ in self.adapter_identifiers:
                self.adapter_identifiers[name] = self.adapter_identifiers[base.__name__]
                return


class _ToolCallsListener(_AdapterListenerMixin, StreamListener):
    """StreamListener handling both native tool deltas and text tool_calls."""

    def __init__(
        self, controller: ReactSpeculation, state: _TurnState, predictor: Any
    ) -> None:
        super().__init__("tool_calls", predict=predictor, allow_reuse=False)
        self._controller = controller
        self._state = state
        self._native: dict[int, _NativeCallState] = {}
        self._parser = _ToolCallsTextParser(state.dispatch_stream)
        self._register_adapter_name()

    def receive(self, chunk: Any) -> Any:
        if self._handle_native(chunk):
            return None
        out = super().receive(chunk)
        if out is not None and getattr(out, "chunk", None):
            self._parser.feed(out.chunk)
        return None

    def _handle_native(self, chunk: Any) -> bool:
        choices = _get(chunk, "choices", None)
        if not choices:
            return False
        choice = choices[0]
        delta = _get(choice, "delta", None)
        calls = _get(delta, "tool_calls", None)
        if not calls:
            return False
        for raw in calls:
            index = _get(raw, "index", 0) or 0
            function = _get(raw, "function", None)
            name_part = (
                _get(function, "name", None)
                if function is not None
                else _get(raw, "name", None)
            )
            args_part = (
                _get(function, "arguments", None)
                if function is not None
                else _get(raw, "args", None)
            )
            state = self._native.setdefault(index, _NativeCallState())
            if name_part:
                existing = state.name
                if not existing:
                    state.name = str(name_part)
                elif not existing.endswith(str(name_part)):
                    state.name = existing + str(name_part)
            if isinstance(args_part, dict):
                state.args_obj = args_part
            elif isinstance(args_part, str):
                state.args_raw += args_part
            self._maybe_dispatch_native(state)
        if _get(choice, "finish_reason", None):
            for state in self._native.values():
                self._maybe_dispatch_native(state, final=True)
        return True

    def _maybe_dispatch_native(
        self, state: _NativeCallState, *, final: bool = False
    ) -> None:
        if not state.name or state.dispatched:
            return
        if state.args_obj is not None:
            args = state.args_obj
        elif state.args_raw.strip():
            try:
                args = json.loads(state.args_raw)
            except (json.JSONDecodeError, TypeError):
                return
            if not isinstance(args, dict):
                return
        elif final:
            args = {}
        else:
            return
        state.dispatched = True
        self._state.dispatch_stream(state.name, args)


class _LegacyListener(_AdapterListenerMixin, StreamListener):
    """StreamListener feeding one legacy ReAct field into the turn state."""

    def __init__(
        self,
        field_name: str,
        controller: ReactSpeculation,
        state: _TurnState,
        predictor: Any,
    ) -> None:
        super().__init__(field_name, predict=predictor, allow_reuse=False)
        self._field_name = field_name
        self._state = state
        self._register_adapter_name()

    def receive(self, chunk: Any) -> Any:
        out = super().receive(chunk)
        if out is not None and getattr(out, "chunk", None):
            self._state.feed_legacy(self._field_name, out.chunk)
        return None


class ReactSpeculation:
    """Installed speculation controller for one ReAct/ReActV2 agent."""

    def __init__(
        self,
        agent: Any,
        predictor: Any,
        *,
        mode: str,
        config: SpeculationConfig,
        tools: dict[str, Any] | None,
    ) -> None:
        self.agent = agent
        self.predictor = predictor
        self.mode = mode
        self.config = config
        self.spec = Speculator(
            max_inflight=config.max_inflight,
            max_dispatches_per_turn=config.max_dispatches_per_turn,
            persistent_shadow=config.persistent_shadow,
            latency_aware=config.latency_aware,
        )
        self._register(tools)
        self._claim_hooks = self.spec.hooks()
        self._original_tools: dict[str, Any] = {}
        self._wrapped = bool(self._claim_hooks)
        self._orig_agent_forward: Any = None
        self._orig_agent_aforward: Any = None
        self._orig_predictor_forward: Any = None
        self._orig_predictor_aforward: Any = None
        if self._wrapped:
            self._wrap_tools()
            self._orig_agent_forward = _bound(agent, "forward")
            self._orig_agent_aforward = _bound(agent, "aforward")
            self._orig_predictor_forward = _bound(predictor, "forward")
            self._orig_predictor_aforward = _bound(predictor, "aforward")
            vars(agent)["forward"] = self._agent_forward
            vars(agent)["aforward"] = self._agent_aforward
            vars(predictor)["forward"] = self._forward
            vars(predictor)["aforward"] = self._aforward

    def _register(self, tools: dict[str, Any] | None) -> None:
        for name, item in (tools or {}).items():
            if isinstance(item, SpeculativeToolRequest):
                self.spec.registry.register(
                    name,
                    item.fn,
                    speculatable=True,
                    pure=True,
                    deterministic=item.deterministic,
                    latency_hint_ms=item.latency_hint_ms,
                )
            elif self.config.speculate_user_tools:
                fn = getattr(item, "func", item)
                self.spec.registry.register(name, fn, speculatable=True, pure=True)

    def _wrap_tools(self) -> None:
        for name, hook in self._claim_hooks.items():
            tool = self.agent.tools.get(name)
            if tool is None:
                continue
            self._original_tools[name] = tool
            self.agent.tools[name] = tool.model_copy(update={"func": hook})

    def _agent_forward(self, *args: Any, **kwargs: Any) -> Any:
        try:
            return self._orig_agent_forward(*args, **kwargs)
        finally:
            self.spec.end_turn()

    async def _agent_aforward(self, *args: Any, **kwargs: Any) -> Any:
        try:
            return await self._orig_agent_aforward(*args, **kwargs)
        finally:
            self.spec.end_turn()

    def _begin_turn(self) -> _TurnState:
        self.spec.end_turn()
        return _TurnState(self)

    def _listeners(self, state: _TurnState) -> list[Any]:
        if self.mode == "tool_calls":
            return [_ToolCallsListener(self, state, self.predictor)]
        return [
            _LegacyListener("next_tool_name", self, state, self.predictor),
            _LegacyListener("next_tool_args", self, state, self.predictor),
        ]

    def _stream(self, state: _TurnState, fn: Any, *, is_async: bool) -> Any:
        from dspy.streaming import streamify

        runner = _async_runner(fn) if is_async else _sync_runner(fn)
        program = _ReactProgram(self.predictor, runner)
        return streamify(
            program,
            stream_listeners=self._listeners(state),
            is_async_program=True,
            async_streaming=True,
        )

    def _prediction_calls(self, pred: Any) -> list[tuple[str, dict[str, Any]]]:
        if self.mode == "legacy":
            name = getattr(pred, "next_tool_name", None)
            args = getattr(pred, "next_tool_args", None)
            if isinstance(name, str) and name and isinstance(args, dict):
                return [(name, args)]
            return []
        from dspy.adapters.types.tool import ToolCalls

        raw = getattr(pred, "tool_calls", None)
        if raw is None:
            return []
        try:
            calls = ToolCalls.model_validate(raw)
        except (ValueError, TypeError):
            return []
        return [(call.name, call.args or {}) for call in calls.tool_calls if call.name]

    def _forward(self, **kwargs: Any) -> Any:
        state = self._begin_turn()
        pred = None
        if self.config.streaming:
            try:
                astream = self._stream(
                    state, self._orig_predictor_forward, is_async=False
                )
                pred = _run_coroutine(_consume_react_stream(astream, kwargs))
            except Exception as exc:  # noqa: BLE001 - fallback to normal Predict
                failure = _adapter_parse_failure(exc)
                if failure is not None:
                    raise failure from None
                pred = None
        if pred is None:
            pred = self._orig_predictor_forward(**kwargs)
        state.dispatch_final(self._prediction_calls(pred))
        return pred

    async def _aforward(self, **kwargs: Any) -> Any:
        state = self._begin_turn()
        pred = None
        if self.config.streaming:
            try:
                astream = self._stream(
                    state, self._orig_predictor_aforward, is_async=True
                )
                pred = await _consume_react_stream(astream, kwargs)
            except Exception as exc:  # noqa: BLE001 - fallback to normal Predict
                failure = _adapter_parse_failure(exc)
                if failure is not None:
                    raise failure from None
                pred = None
        if pred is None:
            pred = await self._orig_predictor_aforward(**kwargs)
        state.dispatch_final(self._prediction_calls(pred))
        return pred

    def disable(self) -> None:
        for name, tool in self._original_tools.items():
            self.agent.tools[name] = tool
        if self._wrapped:
            vars(self.agent)["forward"] = self._orig_agent_forward
            vars(self.agent)["aforward"] = self._orig_agent_aforward
            vars(self.predictor)["forward"] = self._orig_predictor_forward
            vars(self.predictor)["aforward"] = self._orig_predictor_aforward
        self.spec.close()


def _react_mode(agent: Any) -> str:
    fields = getattr(getattr(agent, "react", None), "signature", None)
    if fields is not None and "tool_calls" in fields.output_fields:
        return "tool_calls"
    return "legacy"


def enable_react_speculation(
    agent: Any,
    *,
    tools: dict[str, Any] | None,
    config: SpeculationConfig,
) -> None:
    """Enable speculative tool calling for a ReAct/ReActV2 agent."""
    if "_react_speculation" in vars(agent):
        disable_react_speculation(agent)
    controller = ReactSpeculation(
        agent,
        agent.react,
        mode=_react_mode(agent),
        config=config,
        tools=tools,
    )
    vars(agent)["_react_speculation"] = controller
    vars(agent)["_speculator"] = controller.spec
    vars(agent)["_speculation_config"] = config


def disable_react_speculation(agent: Any) -> None:
    """Remove ReAct speculation and restore the agent's tools/predictors."""
    controller = vars(agent).pop("_react_speculation", None)
    if controller is not None:
        controller.disable()
    vars(agent).pop("_speculation_config", None)
    vars(agent).pop("_speculator", None)
