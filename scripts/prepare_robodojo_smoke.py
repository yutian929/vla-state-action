#!/usr/bin/env python3
"""Convert one official Stack Bowls demonstration to a local LeRobot dataset."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from lerobot.datasets.lerobot_dataset import LeRobotDataset
from vla_state_action.config import artifact_path, load_config
from XPolicyLab.utils.load_file import load_hdf5
from XPolicyLab.utils.process_data import decode_image_bit, pack_robot_state

CAMERAS = {
    "cam_high": "cam_head",
    "cam_left_wrist": "cam_left_wrist",
    "cam_right_wrist": "cam_right_wrist",
}
ARM_DIMS = {"arm_dim": [6, 6], "ee_dim": [1, 1]}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--episode", type=Path, required=True)
    args = parser.parse_args()
    config = load_config(args.config)
    if (config["benchmark"], config["task"], config["action"]) != (
        "robodojo", "stack_bowls", "absolute_joint",
    ):
        raise ValueError("This converter is for the RoboDojo Stack Bowls joint-action pilot")

    dataset_config = config["dataset"]
    root = artifact_path(dataset_config["root"])
    if root.exists():
        raise FileExistsError(root)
    raw = load_hdf5(str(args.episode))
    state = pack_robot_state(raw, "joint", ARM_DIMS, "dataset").astype(np.float32)
    action = pack_robot_state(raw, "joint", ARM_DIMS, "dataset", state_type="action").astype(np.float32)
    if state.ndim != 2 or state.shape != action.shape or state.shape[1] != 14:
        raise ValueError(f"Expected matching 14D state/actions, got {state.shape} and {action.shape}")
    if not np.isfinite(state).all() or not np.isfinite(action).all():
        raise ValueError("The demonstration contains non-finite joint values")
    texts = np.atleast_1d(raw.get("instruction", raw.get("instructions", [])))
    if not len(texts):
        raise ValueError("The official episode has no task instruction")
    instruction = texts[0]
    if isinstance(instruction, bytes):
        instruction = instruction.decode("utf-8")
    if not isinstance(instruction, str) or not instruction.strip():
        raise ValueError("The official episode has an empty task instruction")

    fields = {
        "observation.state": {"dtype": "float32", "shape": (14,), "names": ["joint"]},
        "action": {"dtype": "float32", "shape": (14,), "names": ["joint"]},
    }
    sources = {}
    for name, camera in CAMERAS.items():
        key = f"observation.images.{name}"
        encoded = raw["vision"][camera]["colors"]
        if len(encoded) != len(state):
            raise ValueError(f"{camera} contains {len(encoded)} frames for {len(state)} actions")
        first = decode_image_bit(encoded[0])
        height, width, channels = first.shape
        if channels != 3:
            raise ValueError(f"Expected RGB from {camera}")
        sources[key] = encoded
        fields[key] = {
            "dtype": "image",
            "shape": (3, height, width),
            "names": ["channels", "height", "width"],
        }

    dataset = LeRobotDataset.create(
        repo_id=dataset_config["repo_id"], root=root, fps=25, robot_type="arx_x5",
        features=fields, use_videos=False, image_writer_threads=3,
    )
    try:
        for index, (qpos, target) in enumerate(zip(state, action, strict=True)):
            frame = {"observation.state": qpos, "action": target, "task": instruction}
            frame.update({key: decode_image_bit(sequence[index]) for key, sequence in sources.items()})
            dataset.add_frame(frame)
        dataset.save_episode()
    finally:
        dataset.finalize()
    with args.episode.open("rb") as source:
        digest = hashlib.file_digest(source, "sha256").hexdigest()
    provenance = {
        "source": str(args.episode.resolve()), "sha256": digest,
        "dataset_revision": dataset_config["revision"], "frames": len(state),
        "fps": 25, "instruction": instruction,
    }
    (root / "source_episode.json").write_text(json.dumps(provenance, indent=2) + "\n")
    print(json.dumps(provenance, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
