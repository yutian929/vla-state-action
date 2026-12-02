"""Integrate representation settings at the LeRobot 0.7.0 processor factory."""

from __future__ import annotations

from pathlib import Path
import sys
from unittest.mock import patch


def run_pi05_cli(module, args: list[str], *, tokenizer: Path, state_free: bool | None = None) -> None:
    from lerobot.policies.pi05.modeling_pi05 import PI05Policy
    from lerobot.policies.pi05.processor_pi05 import Pi05PrepareStateTokenizerProcessorStep

    original = module.make_pre_post_processors
    base_load = PI05Policy.from_pretrained
    load_state_dict = PI05Policy.load_state_dict
    native_state_config = Pi05PrepareStateTokenizerProcessorStep.get_config

    def serialize_state_settings(step):
        return {
            **native_state_config(step),
            "include_state_in_prompt": step.include_state_in_prompt,
        }

    def load_required(cls, *args, **kwargs):
        loaded = False

        def observe_load(model, *load_args, **load_kwargs):
            nonlocal loaded
            result = load_state_dict(model, *load_args, **load_kwargs)
            loaded = not result.missing_keys and not result.unexpected_keys
            return result

        with patch.object(cls, "load_state_dict", observe_load):
            policy = base_load(*args, **kwargs)
        if not loaded:
            raise RuntimeError("π0.5 did not load all pretrained weights")
        return policy

    def build_processors(*, policy_cfg, pretrained_path=None, **kwargs):
        if policy_cfg.type != "pi05":
            return original(policy_cfg=policy_cfg, pretrained_path=pretrained_path, **kwargs)

        policy_cfg.text_tokenizer_name = str(tokenizer)
        if state_free and policy_cfg.use_proprioceptive_memory:
            raise ValueError("A state-free policy cannot enable proprioceptive memory")

        if pretrained_path is not None and Path(pretrained_path).is_dir():
            if not (Path(pretrained_path) / "policy_preprocessor.json").is_file():
                # A weights-only checkpoint initializes new processors using the training stats.
                pretrained_path = None
                kwargs.pop("preprocessor_overrides", None)
                kwargs.pop("postprocessor_overrides", None)

        if pretrained_path is not None:
            overrides = kwargs.setdefault("preprocessor_overrides", {})
            overrides.setdefault("tokenizer_processor", {})["tokenizer_name"] = str(tokenizer)
            if state_free is not None:
                overrides.setdefault("pi05_prepare_state_tokenizer_processor_step", {})[
                    "include_state_in_prompt"
                ] = not state_free and not policy_cfg.use_proprioceptive_memory

        preprocessor, postprocessor = original(
            policy_cfg=policy_cfg, pretrained_path=pretrained_path, **kwargs
        )
        if state_free is not None:
            state_steps = [
                step for step in preprocessor.steps
                if isinstance(step, Pi05PrepareStateTokenizerProcessorStep)
            ]
            if len(state_steps) != 1:
                raise RuntimeError("Expected one π0.5 state tokenizer processor")
            state_steps[0].include_state_in_prompt = not state_free and not policy_cfg.use_proprioceptive_memory
        return preprocessor, postprocessor

    with (
        patch.object(module, "make_pre_post_processors", build_processors),
        patch.object(PI05Policy, "from_pretrained", classmethod(load_required)),
        patch.object(Pi05PrepareStateTokenizerProcessorStep, "get_config", serialize_state_settings),
        patch.object(sys, "argv", [module.__name__, *args]),
    ):
        module.main()
