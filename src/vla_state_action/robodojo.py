"""Serve the RoboDojo Stack Bowls π0.5 pilot with XPolicyLab's WebSocket server."""

from __future__ import annotations

import asyncio
import json
import logging
import os
from pathlib import Path

import numpy as np

from .config import artifact_path

CAMERAS = {
    "cam_head": "observation.images.cam_high",
    "cam_left_wrist": "observation.images.cam_left_wrist",
    "cam_right_wrist": "observation.images.cam_right_wrist",
}
ARM_DIMS = {"arm_dim": [6, 6], "ee_dim": [1, 1]}
logger = logging.getLogger(__name__)


class RoboDojoPi05:
    def __init__(self, checkpoint: Path, device: str, execute_steps: int):
        import torch
        from lerobot.configs.policies import PreTrainedConfig
        from lerobot.policies.factory import make_pre_post_processors
        from lerobot.policies.pi05.modeling_pi05 import PI05Policy
        from safetensors.torch import load_file

        cfg = PreTrainedConfig.from_pretrained(checkpoint, local_files_only=True)
        if cfg.type != "pi05":
            raise ValueError("The RoboDojo pilot serves only a LeRobot π0.5 checkpoint")
        if cfg.use_relative_actions or cfg.use_visual_memory or cfg.use_proprioceptive_memory:
            raise ValueError("The RoboDojo pilot requires absolute actions and a stateless checkpoint")
        if not 1 <= execute_steps <= cfg.chunk_size:
            raise ValueError("RoboDojo execute_steps must be within the trained chunk")
        cfg.device = device
        self.policy = PI05Policy(cfg)
        self.policy.load_state_dict(load_file(checkpoint / "model.safetensors"), strict=True)
        self.policy.to(device).eval()

        tokenizer = artifact_path(os.environ.get("VLA_PI05_TOKENIZER", "env-setup/paligemma-tokenizer"))
        if not (tokenizer / "tokenizer_config.json").is_file():
            raise FileNotFoundError(tokenizer / "tokenizer_config.json")
        self.preprocess, self.postprocess = make_pre_post_processors(
            policy_cfg=cfg,
            pretrained_path=checkpoint,
            preprocessor_overrides={
                "device_processor": {"device": device},
                "tokenizer_processor": {"tokenizer_name": str(tokenizer)},
            },
        )
        self.device = device
        self.execute_steps = execute_steps
        self.reset()
        hardware = torch.cuda.get_device_name() if device.startswith("cuda") else device
        logger.info("Loaded checkpoint %s on %s", checkpoint, hardware)

    def reset(self):
        self.policy.reset()
        self.preprocess.reset()
        self.postprocess.reset()
        self.obs = None
        self.chunks = 0

    def update_obs(self, obs):
        self.obs = obs

    def get_action(self):
        import torch
        from XPolicyLab.utils.process_data import pack_robot_state, unpack_robot_state

        if self.obs is None:
            raise ValueError("Expected a RoboDojo observation before inference")
        obs = self.obs
        instruction = obs["instruction"]
        if not isinstance(instruction, str) or not instruction.strip():
            raise ValueError("Expected the current RoboDojo task instruction")
        state = pack_robot_state(obs, "joint", ARM_DIMS)
        if state.shape != (14,) or not np.isfinite(state).all():
            raise ValueError(f"Invalid RoboDojo state shape or values: {state.shape}")
        batch = {"observation.state": torch.tensor(state, dtype=torch.float32), "task": instruction}
        for camera, key in CAMERAS.items():
            rgb = obs["vision"][camera]["color"]
            if rgb.ndim != 3 or rgb.shape[-1] != 3 or rgb.dtype != np.uint8:
                raise ValueError(f"Expected unsigned RGB from {camera}, got {rgb.shape}, {rgb.dtype}")
            batch[key] = torch.tensor(rgb).permute(2, 0, 1).float().div_(255.0)
        with torch.inference_mode():
            actions = self.policy.predict_action_chunk(self.preprocess(batch))
            actions = self.postprocess(actions[:, : self.execute_steps])
        chunk = actions[0].float().cpu().numpy()
        if chunk.shape != (self.execute_steps, 14) or not np.isfinite(chunk).all():
            raise ValueError(f"Invalid RoboDojo action chunk shape or values: {chunk.shape}")
        self.chunks += 1
        logger.info("Action chunk %d: %s", self.chunks, chunk.shape)
        return unpack_robot_state(chunk, "joint", ARM_DIMS)


def serve(config: dict, checkpoint: Path, run_dir: Path) -> None:
    from client_server.ws.model_server import PolicyServer, PolicyServerConfig

    if (config["benchmark"], config["task"], config["state"], config["action"]) != (
        "robodojo", "stack_bowls", "q+g", "absolute_joint",
    ):
        raise ValueError("The RoboDojo pilot currently supports Stack Bowls with native joint state/action")
    evaluation = config["eval"]
    device = evaluation.get("device", "cuda")
    model = RoboDojoPi05(checkpoint, device, int(config["train"]["execute_steps"]))
    (run_dir / "served_checkpoint.json").write_text(json.dumps({
        "checkpoint": str(checkpoint.resolve()), "device": device,
        "execute_steps": model.execute_steps, "port": evaluation["port"],
        "max_steps": evaluation["max_steps"], "episodes": evaluation["episodes"],
    }, indent=2) + "\n")
    server = PolicyServer(model, PolicyServerConfig(host="127.0.0.1", port=int(evaluation["port"])))
    try:
        asyncio.run(server.serve_forever())
    except KeyboardInterrupt:
        pass
