"""Tests for dspy_agent_tools.patch."""

from __future__ import annotations

from typing import Any, cast

import dspy
import pytest
from dspy.utils.dummies import DummyLM

from dspy_agent_tools import (
    OtelConfig,
    Patch,
    PreIterationOutput,
    Skills,
    SpeculationConfig,
    bash_exec,
    enable_rlm_hooks,
    read_file,
    tool,
    write_file,
)

from .helpers import QA, REACT_INTERNAL, SKILLS, react_instructions, rlm_instructions


class TestModules:
    def test_patches_react_in_place(self):
        agent = dspy.ReAct(QA, tools=[], max_iters=3)

        returned = Patch(agent, tools=read_file)

        assert returned is agent
        assert set(cast(Any, agent.tools)) == {"read_file"} | REACT_INTERNAL
        assert agent.max_iters == 3
        assert "read_file" in react_instructions(agent)

    def test_patches_react_v2(self):
        agent = dspy.ReActV2(QA, tools=[])

        Patch(agent, tools=read_file)

        assert "read_file" in cast(Any, agent.tools)
        assert "## Files" in react_instructions(agent)

    def test_patches_rlm(self):
        agent = dspy.RLM(QA, tools=[], max_iters=2)

        Patch(agent, tools=read_file)

        assert "read_file" in cast(Any, agent._user_tools)
        assert "## Files" in rlm_instructions(agent)

    def test_rlm_is_told_the_repl_cannot_spawn_processes(self):
        agent = dspy.RLM(QA, tools=[])

        Patch(agent, tools=read_file)

        assert "cannot spawn processes" in rlm_instructions(agent)

    def test_react_is_not_told_about_a_repl(self):
        agent = dspy.ReAct(QA, tools=[])

        Patch(agent, tools=read_file)

        assert "REPL" not in react_instructions(agent)

    def test_module_state_is_preserved(self):
        agent = dspy.ReAct(QA, tools=[], max_iters=4)
        agent.callbacks = ["marker"]

        Patch(agent, tools=read_file)

        assert agent.callbacks == ["marker"]
        assert agent.max_iters == 4

    def test_unsupported_modules_are_rejected(self):
        with pytest.raises(TypeError, match="supports dspy.ReAct"):
            Patch(dspy.Predict(QA), tools=read_file)

    def test_missing_signature_is_rejected(self):
        with pytest.raises(TypeError, match="signature"):
            Patch(object(), tools=read_file)

    def test_string_sources_are_rejected(self):
        agent = dspy.ReAct(QA, tools=[])

        with pytest.raises(TypeError, match="takes tools"):
            Patch(agent, tools="read_file")

    def test_non_iterable_sources_are_rejected(self):
        agent = dspy.ReAct(QA, tools=[])

        with pytest.raises(TypeError, match="takes tools"):
            Patch(agent, tools=object())

    def test_describe_false_still_keeps_the_guide(self):
        agent = dspy.ReAct(QA, tools=[])

        Patch(agent, tools=read_file, guide="Stay in the repo.", describe=False)

        text = react_instructions(agent)
        assert "Stay in the repo." in text
        assert "## Files" not in text


class TestComposition:
    def test_patching_twice_keeps_both_families(self):
        agent = dspy.ReAct(QA, tools=[])

        Patch(agent, tools=read_file)
        Patch(agent, tools=bash_exec)

        text = react_instructions(agent)
        assert "## Files" in text
        assert "## Shell" in text
        assert text.count("## Files") == 1

    def test_repeated_patch_is_a_no_op(self):
        agent = dspy.ReAct(QA, tools=[])
        Patch(agent, tools=[read_file, bash_exec], guide="Stay in the repo.")
        before = dict(cast(Any, agent.tools))
        text = react_instructions(agent)

        Patch(agent, tools=[read_file, bash_exec], guide="Stay in the repo.")

        assert dict(cast(Any, agent.tools)) == before
        assert react_instructions(agent) == text

    def test_patching_an_agent_that_already_has_the_tools_adds_guidance(self):
        agent = dspy.ReAct(QA, tools=[read_file])

        Patch(agent, tools=read_file)

        assert sum(name == "read_file" for name in cast(Any, agent.tools)) == 1
        assert "## Files" in react_instructions(agent)

    def test_foreign_tool_names_are_rejected(self):
        agent = dspy.ReAct(QA, tools=[dspy.Tool(lambda: "x", name="read_file")])

        with pytest.raises(ValueError, match="different tool named 'read_file'"):
            Patch(agent, tools=read_file)

    def test_conflicting_incoming_tool_names_rejected_before_mutation(self):
        agent = dspy.ReAct(QA, tools=[])
        first = dspy.Tool(lambda: "first", name="duplicate")
        second = dspy.Tool(lambda: "second", name="duplicate")
        before = dict(cast(Any, agent.tools))
        with pytest.raises(ValueError, match="different tool named 'duplicate'"):
            Patch(agent, tools=[first, second])
        assert agent.tools == before


class TestBehavior:
    @pytest.mark.parametrize("module", [dspy.ReAct, dspy.ReActV2, dspy.RLM])
    def test_patch_preserves_predictor_lms_and_configuration(self, module):
        agent = module(QA, tools=[])
        lm = DummyLM([])
        agent.set_lm(lm)
        for _, predictor in agent.named_predictors():
            predictor.config["temperature"] = 0.25
        Patch(agent, tools=read_file)
        assert agent.predictors()
        for predictor in agent.predictors():
            assert predictor.lm is lm
            assert predictor.config["temperature"] == 0.25

    def test_patched_loop_can_call_the_new_tool(self, tmp_path):
        target = tmp_path / "notes.txt"
        target.write_text("patched in")

        agent = dspy.ReAct(QA, tools=[], max_iters=3)
        Patch(agent, tools=read_file)
        # ReAct through 3.4 selects one tool per textual turn; 3.5 grants a
        # native `tool_calls` field and a `submit` call for the outputs.
        legacy = "next_tool_name" in cast(Any, agent.react.signature).output_fields
        if legacy:
            answers = [
                {
                    "next_thought": "read the file",
                    "next_tool_name": "read_file",
                    "next_tool_args": {"path": str(target)},
                },
                {
                    "next_thought": "done",
                    "next_tool_name": "finish",
                    "next_tool_args": {},
                },
                {"reasoning": "read it", "answer": "patched in"},
            ]
        else:
            answers = [
                {
                    "next_thought": "read the file",
                    "tool_calls": {
                        "tool_calls": [
                            {"name": "read_file", "args": {"path": str(target)}}
                        ]
                    },
                },
                {
                    "next_thought": "done",
                    "tool_calls": {
                        "tool_calls": [
                            {"name": "submit", "args": {"answer": "patched in"}}
                        ]
                    },
                },
            ]
        lm = DummyLM(answers)

        with dspy.context(lm=lm):
            prediction = agent(question="what is in notes.txt?")

        if legacy:
            content, _snapshot = prediction.trajectory["observation_0"]
        else:
            results = prediction.history.messages[0]["tool_calls"].tool_call_results
            value = results.tool_call_results[0].value
            content = value[0] if isinstance(value, tuple) else value
        assert "patched in" in content
        assert prediction.answer == "patched in"

    def test_skills_source_injects_the_catalog_once(self):
        agent = dspy.ReAct(QA, tools=[])
        skills = Skills(SKILLS)

        Patch(agent, tools=skills)
        Patch(agent, tools=skills)

        text = react_instructions(agent)
        assert text.count("<available_skills>") == 1
        assert text.count("<!-- dspy-agent-tools:begin -->") == 1


class TestDrop:
    def test_drop_revokes_a_tool_and_its_section(self):
        agent = dspy.ReAct(QA, tools=[bash_exec, read_file])

        Patch(agent, drop="bash_exec")

        assert set(cast(Any, agent.tools)) == {"read_file"} | REACT_INTERNAL
        text = react_instructions(agent)
        assert "## Shell" not in text
        assert "## Files" in text

    def test_drop_takes_a_tool_or_a_list(self):
        agent = dspy.ReAct(QA, tools=[bash_exec, read_file, write_file])

        Patch(agent, drop=[read_file, "write_file"])

        assert set(cast(Any, agent.tools)) == {"bash_exec"} | REACT_INTERNAL

    def test_unknown_drop_names_warn_and_change_nothing(self, caplog):
        agent = dspy.ReAct(QA, tools=[bash_exec])
        Patch(agent)
        before = react_instructions(agent)

        with caplog.at_level("WARNING", logger="dspy_agent_tools.patch"):
            Patch(agent, drop="bash_exce")

        assert "no tool named bash_exce" in caplog.text
        assert set(cast(Any, agent.tools)) == {"bash_exec"} | REACT_INTERNAL
        assert react_instructions(agent) == before

    def test_dropping_the_same_tool_twice_is_harmless(self, caplog):
        agent = dspy.ReAct(QA, tools=[bash_exec, read_file])

        Patch(agent, drop="bash_exec")
        after_first = react_instructions(agent)
        with caplog.at_level("WARNING", logger="dspy_agent_tools.patch"):
            Patch(agent, drop="bash_exec")

        assert react_instructions(agent) == after_first

    def test_add_and_drop_the_same_tool_is_rejected(self):
        agent = dspy.ReAct(QA, tools=[])

        with pytest.raises(ValueError, match="in both tools= and drop="):
            Patch(agent, tools=read_file, drop="read_file")

    def test_internal_tools_cannot_be_dropped(self):
        agent = dspy.ReAct(QA, tools=[read_file])

        with pytest.raises(ValueError, match="cannot be dropped"):
            Patch(agent, drop=next(iter(REACT_INTERNAL)))


class TestManagedRegion:
    def test_edited_guide_replaces_the_old_copy(self):
        agent = dspy.ReAct(QA, tools=[])

        Patch(agent, tools=read_file, guide="Never commit.")
        Patch(agent, tools=read_file, guide="Never push.")

        text = react_instructions(agent)
        assert "Never push." in text
        assert "Never commit." not in text
        assert text.count("<!-- dspy-agent-tools:begin -->") == 1

    def test_guide_is_kept_when_a_later_call_omits_it(self):
        agent = dspy.ReAct(QA, tools=[])

        Patch(agent, tools=read_file, guide="Never commit.")
        Patch(agent, tools=bash_exec)

        text = react_instructions(agent)
        assert "Never commit." in text
        assert "## Files" in text
        assert "## Shell" in text

    def test_empty_guide_clears_it(self):
        agent = dspy.ReAct(QA, tools=[])

        Patch(agent, tools=read_file, guide="Never commit.")
        Patch(agent, guide="")

        text = react_instructions(agent)
        assert "Never commit." not in text
        assert "## Files" in text

    def test_hand_written_section_is_left_alone(self):
        signature = QA.with_instructions("## Shell\n\nOnly run the shell for tests.")
        agent = dspy.ReAct(signature, tools=[])

        Patch(agent, tools=bash_exec)

        text = react_instructions(agent)
        assert text.count("## Shell") == 1
        assert "These run host commands" not in text

    def test_compiled_demos_are_reported_before_they_are_dropped(self, caplog):
        agent = dspy.ReAct(QA, tools=[])
        agent.react.demos = [
            dspy.Example(question="q", answer="a").with_inputs("question")
        ]

        with caplog.at_level("WARNING", logger="dspy_agent_tools.patch"):
            Patch(agent, tools=read_file)

        assert "drops 1 few-shot demo" in caplog.text
        assert agent.react.demos == []


def _pre_iteration(*args: Any, **kwargs: Any) -> PreIterationOutput:
    return PreIterationOutput()


class TestHooks:
    def test_rlm_hooks_are_enabled_by_default(self):
        agent = dspy.RLM(QA, tools=[])

        Patch(agent)

        attrs = vars(agent)
        assert "_hook_tracing_config" in attrs
        assert attrs["_hook_pre_iteration"] is None

    def test_hook_callbacks_are_applied_updated_and_cleared(self):
        agent = dspy.RLM(QA, tools=[])

        Patch(agent, pre_iteration_hook=_pre_iteration)
        assert vars(agent)["_hook_pre_iteration"] is _pre_iteration

        Patch(agent, pre_iteration_hook=None)
        assert vars(agent)["_hook_pre_iteration"] is None

    def test_hooks_survive_rebuilds_and_drops(self):
        agent = dspy.RLM(QA, tools=[])
        Patch(agent, pre_iteration_hook=_pre_iteration)

        Patch(agent, tools=read_file)
        assert vars(agent)["_hook_pre_iteration"] is _pre_iteration
        assert "read_file" in cast(Any, agent._user_tools)
        assert "_hook_tracing_config" in vars(agent)

        Patch(agent, drop="read_file")
        assert vars(agent)["_hook_pre_iteration"] is _pre_iteration
        assert "_hook_tracing_config" in vars(agent)

    def test_hooks_can_be_disabled_and_reenabled(self):
        agent = dspy.RLM(QA, tools=[])
        Patch(agent)

        Patch(agent, hooks=False)
        assert "_hook_tracing_config" not in vars(agent)
        assert "_hook_pre_iteration" not in vars(agent)

        Patch(agent, tools=read_file)
        assert "_hook_tracing_config" not in vars(agent)

        Patch(agent, hooks=True)
        assert "_hook_tracing_config" in vars(agent)

    def test_direct_enable_rlm_hooks_customization_survives_patch_rebuild(self):
        agent = dspy.RLM(QA, tools=[])
        Patch(agent)

        enable_rlm_hooks(agent, pre_iteration_hook=_pre_iteration)
        Patch(agent, tools=read_file)

        assert vars(agent)["_hook_pre_iteration"] is _pre_iteration
        assert "_hook_tracing_config" in vars(agent)

    def test_otel_config_is_applied_and_preserved(self):
        agent = dspy.RLM(QA, tools=[])
        config = OtelConfig(capture_code=False, interpreter_spans="external")

        Patch(agent, otel=config)
        assert vars(agent)["_hook_tracing_config"] is config

        Patch(agent, tools=read_file)
        assert vars(agent)["_hook_tracing_config"] is config

        Patch(agent, otel=None)
        assert vars(agent)["_hook_tracing_config"] == OtelConfig()

    def test_react_rejects_hook_arguments(self):
        agent = dspy.ReAct(QA, tools=[])

        with pytest.raises(TypeError, match="only supported on dspy.RLM"):
            Patch(agent, pre_iteration_hook=_pre_iteration)
        with pytest.raises(TypeError, match="only supported on dspy.RLM"):
            Patch(agent, hooks=True)


class TestSpeculation:
    def test_rlm_construction_applies_hooks_and_speculation_automatically(self):
        @tool(speculative=True)
        def lookup(query: str) -> str:
            return query

        agent = dspy.RLM(QA, tools=[lookup, read_file])

        assert "_hook_tracing_config" in vars(agent)
        assert vars(agent)["_speculation_config"] == SpeculationConfig()
        registry = cast(Any, agent._speculator).registry
        assert registry.get("lookup").speculatable is True
        assert registry.get("read_file").speculatable is True

    def test_rlm_speculation_is_enabled_by_default_with_hook_defaults(self):
        agent = dspy.RLM(QA, tools=[])

        Patch(agent)

        assert vars(agent)["_speculation_config"] == SpeculationConfig()

    def test_speculation_config_is_applied_preserved_and_disabled(self):
        config = SpeculationConfig(
            max_inflight=2,
            max_dispatches_per_turn=30,
            streaming=False,
            speculate_user_tools=True,
        )
        agent = dspy.RLM(QA, tools=[])

        Patch(agent, speculation=config)
        assert vars(agent)["_speculation_config"] == config

        Patch(agent, tools=read_file)
        assert vars(agent)["_speculation_config"] == config

        Patch(agent, speculation=False)
        assert "_speculation_config" not in vars(agent)
        assert "_speculator" not in vars(agent)

        Patch(agent, tools=bash_exec)
        assert "_speculation_config" not in vars(agent)

        Patch(agent, speculation=True)
        assert vars(agent)["_speculation_config"] == config

        Patch(agent, speculation=SpeculationConfig(enabled=False))
        assert "_speculation_config" not in vars(agent)

    def test_explicit_speculative_tools_are_classified_for_rlm(self):
        @tool(speculative=True, deterministic=True, latency_hint_ms=25)
        def lookup(query: str) -> str:
            return query

        @tool(read_only=True)
        def read_only_but_unmarked(query: str) -> str:
            return query

        agent = dspy.RLM(QA, tools=[])
        Patch(agent, tools=[lookup, read_only_but_unmarked, read_file, write_file])

        registry = cast(Any, agent._speculator).registry
        spec = registry.get("lookup")
        assert spec.speculatable is True
        assert spec.pure is True
        assert spec.deterministic is True
        assert spec.latency_hint_ms == 25
        assert registry.get("read_only_but_unmarked").speculatable is False
        assert registry.get("read_file").speculatable is True
        assert registry.get("write_file").speculatable is False

    def test_speculate_user_tools_override_enables_write_tools(self):
        agent = dspy.RLM(QA, tools=[])

        Patch(agent, tools=write_file)
        registry = cast(Any, agent._speculator).registry
        assert registry.get("write_file").speculatable is False

        Patch(
            agent,
            speculation=SpeculationConfig(speculate_user_tools=True),
        )
        registry = cast(Any, agent._speculator).registry
        assert registry.get("write_file").speculatable is True

    def test_react_accepts_speculation_arguments(self):
        agent = dspy.ReAct(QA, tools=[])

        Patch(agent, speculation=True)

        assert vars(agent)["_speculation_config"] == SpeculationConfig()

    def test_invalid_speculation_value_is_rejected(self):
        agent = dspy.RLM(QA, tools=[])

        with pytest.raises(TypeError, match="speculation must be"):
            Patch(agent, speculation=cast(Any, "invalid"))

    def test_patch_restores_default_hook_settings_when_state_is_missing(self):
        agent = dspy.RLM(QA, tools=[])
        for key in ("_dspy_agent_tools_hooks", "_hook_tracing_config"):
            vars(agent).pop(key, None)

        Patch(agent, tools=read_file)

        assert "_hook_tracing_config" in vars(agent)


def test_install_rlm_defaults_is_idempotent(monkeypatch):
    from dspy_agent_tools.patch import patch as patch_module

    patch_module._install_rlm_defaults()
    monkeypatch.setattr(patch_module, "_RLM_DEFAULTS_INSTALLED", False)
    patch_module._install_rlm_defaults()
    assert patch_module._RLM_DEFAULTS_INSTALLED is True
