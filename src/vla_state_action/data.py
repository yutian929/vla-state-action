"""Validate LeRobot training data and keep control anchors out of policy inputs."""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import numpy as np

from .action import ACTION_DIMENSIONS, ActionMode, encode_actions
from .state import StateMode, select_state, validate_floating_array

if TYPE_CHECKING:
    from torch import Tensor

Benchmark = Literal["libero", "robotwin", "robodojo"]
StateEncoding = Literal["native", "table"]

_STATE_KEY = "observation.state"
# Native formats keep the platform's proprioception channels intact.
# Table formats use one physical gripper opening per arm and rotation vectors.
_STATE_WIDTHS = {
    "native": {
        "libero": {"joint_state": 9, "eef_state": 8},
        "robotwin": {"joint_state": 14, "eef_state": 16},
        "robodojo": {"joint_state": 14, "eef_state": 16},
    },
    "table": {
        "libero": {"joint_state": 8, "eef_state": 7},
        "robotwin": {"joint_state": 14, "eef_state": 14},
        "robodojo": {"joint_state": 14, "eef_state": 14},
    },
}
_JOINT_ANCHOR_WIDTH = 14
_ACTION_MODES = {
    "libero": ("native_eef",),
    "robotwin": ("absolute_joint", "relative_joint"),
    "robodojo": ("absolute_joint",),
}


@dataclass(frozen=True)
class PreparedWindow:
    policy_input: dict[str, Any]
    action: np.ndarray | Tensor
    anchor: np.ndarray | Tensor | None
    action_is_pad: Any = None


def resolve_data_fields(
    benchmark: Benchmark,
    state_mode: StateMode,
    action_mode: ActionMode,
    *,
    joint_state_key: str | None = None,
    eef_state_key: str | None = None,
    joint_anchor_key: str | None = None,
    state_encoding: StateEncoding = "native",
) -> dict[str, str]:
    """Resolve experiment inputs without treating source state as a measured anchor.

    `joint_anchor_key` is an independently recorded, query-time articulation
    measurement in RoboTwin's interleaved 14-channel order. Its gripper channels
    are unused. The simulator's stock `observation.state` can contain drive
    targets, so the stock key is reserved for native conditioning.
    """
    if benchmark not in _ACTION_MODES:
        raise ValueError(f"Unknown benchmark: {benchmark!r}")
    if action_mode not in _ACTION_MODES[benchmark]:
        raise ValueError(f"{benchmark} does not support action representation {action_mode!r}")
    if state_mode not in ("none", "q+g", "eef+g"):
        raise ValueError(f"Unknown state representation: {state_mode!r}")
    if state_encoding not in _STATE_WIDTHS:
        raise ValueError(f"Unknown state encoding: {state_encoding!r}")
    if "action" in (joint_state_key, eef_state_key, joint_anchor_key):
        raise ValueError("An action label cannot be used as observation state or a measured anchor")

    joint_key, eef_key = joint_state_key, eef_state_key
    if state_encoding == "native":
        if benchmark in ("robotwin", "robodojo"):
            joint_key = joint_key or _STATE_KEY
        else:
            eef_key = eef_key or _STATE_KEY
    if joint_key is not None and joint_key == eef_key:
        raise ValueError("Joint and EEF state must be distinct dataset features")

    fields = {}
    if state_mode == "q+g":
        if joint_key is None or (state_encoding == "table" and joint_key == _STATE_KEY):
            raise ValueError(
                f"{benchmark} requires an explicit measured joint_state_key for this state encoding"
            )
        fields["joint_state"] = joint_key
    if state_mode == "eef+g":
        if eef_key is None or (state_encoding == "table" and eef_key == _STATE_KEY):
            raise ValueError(
                f"{benchmark} requires an explicit measured eef_state_key for this state encoding"
            )
        fields["eef_state"] = eef_key
    if action_mode == "relative_joint":
        if not joint_anchor_key or joint_anchor_key == _STATE_KEY:
            raise ValueError("relative_joint requires a separate measured joint_anchor_key")
        if joint_anchor_key == fields.get("eef_state"):
            raise ValueError("An end-effector state cannot be used as the joint anchor")
        fields["joint_anchor"] = joint_anchor_key
    return fields


def inspect_dataset(
    root: str | Path,
    benchmark: Benchmark,
    state_mode: StateMode,
    action_mode: ActionMode,
    *,
    joint_state_key: str | None = None,
    eef_state_key: str | None = None,
    joint_anchor_key: str | None = None,
    state_encoding: StateEncoding = "native",
) -> dict[str, Any]:
    """Inspect local LeRobot metadata without loading data shards or a model."""
    fields = resolve_data_fields(
        benchmark,
        state_mode,
        action_mode,
        joint_state_key=joint_state_key,
        eef_state_key=eef_state_key,
        joint_anchor_key=joint_anchor_key,
        state_encoding=state_encoding,
    )
    meta_path = Path(root) / "meta" / "info.json"
    with meta_path.open(encoding="utf-8") as stream:
        metadata = json.load(stream)
    features = metadata["features"]
    widths = {**_STATE_WIDTHS[state_encoding][benchmark], "joint_anchor": _JOINT_ANCHOR_WIDTH}
    expected = {"action": ACTION_DIMENSIONS[action_mode]}
    expected.update({key: widths[role] for role, key in fields.items()})
    for name, width in expected.items():
        feature = features.get(name)
        if feature is None:
            raise ValueError(f"Dataset feature {name!r} is missing in {meta_path}")
        shape = feature.get("shape")
        if shape != [width]:
            raise ValueError(f"Dataset feature {name!r} has shape {shape}, expected {[width]}")
        if feature.get("dtype") not in ("float16", "float32", "float64"):
            raise ValueError(f"Dataset feature {name!r} must have a floating point dtype")

    return {
        "dataset_root": str(Path(root).resolve()),
        "codebase_version": metadata.get("codebase_version"),
        "fps": metadata["fps"],
        "episodes": metadata.get("total_episodes"),
        "benchmark": benchmark,
        "state_mode": state_mode,
        "action_mode": action_mode,
        "state_encoding": state_encoding,
        "data_fields": fields,
        "action_dim": expected["action"],
        "cameras": sorted(k for k in features if k.startswith("observation.images.")),
    }


def prepare_window(
    batch: Mapping[str, Any],
    benchmark: Benchmark,
    state_mode: StateMode,
    action_mode: ActionMode,
    *,
    joint_state_key: str | None = None,
    eef_state_key: str | None = None,
    joint_anchor_key: str | None = None,
    state_encoding: StateEncoding = "native",
) -> PreparedWindow:
    """Prepare an H-step LeRobot batch using state synchronized to its query frame.

    The caller supplies one measured observation at the query time and native
    training labels with time order already defined by the source dataset.
    """
    fields = resolve_data_fields(
        benchmark,
        state_mode,
        action_mode,
        joint_state_key=joint_state_key,
        eef_state_key=eef_state_key,
        joint_anchor_key=joint_anchor_key,
        state_encoding=state_encoding,
    )
    widths = {**_STATE_WIDTHS[state_encoding][benchmark], "joint_anchor": _JOINT_ANCHOR_WIDTH}
    by_role = {}
    for role, key in fields.items():
        if key not in batch:
            raise ValueError(f"Batch is missing feature {key!r} for {role}")
        value = validate_floating_array(batch[key], key)
        width = widths[role]
        if value.ndim == 0 or value.shape[-1] != width:
            raise ValueError(f"Feature {key!r} requires {width} channels, got {tuple(value.shape)}")
        by_role[role] = value

    state = select_state(by_role, state_mode)
    anchor = by_role.get("joint_anchor")
    if anchor is not None:
        # The anchor is a snapshot. Model preprocessing or a later observation
        # must not change the controller reference for this chunk.
        anchor = anchor.copy() if isinstance(anchor, np.ndarray) else anchor.clone()
    if "action" not in batch:
        raise ValueError("Batch is missing native action labels")
    action = encode_actions(batch["action"], action_mode, anchor)
    if state is not None and tuple(state.shape[:-1]) != tuple(action.shape[:-2]):
        raise ValueError(
            f"Policy state prefix {tuple(state.shape[:-1])} does not match action batch "
            f"{tuple(action.shape[:-2])}"
        )

    # A whitelist prevents raw or auxiliary proprioception from reaching the model.
    policy_input = {
        key: value for key, value in batch.items() if key == "task" or key.startswith("observation.images.")
    }
    if state is not None:
        policy_input[_STATE_KEY] = state.copy() if isinstance(state, np.ndarray) else state.clone()
    action_is_pad = batch.get("action_is_pad")
    if action_is_pad is not None and getattr(action_is_pad, "shape", None) != action.shape[:-1]:
        raise ValueError(f"Action padding mask must have shape {tuple(action.shape[:-1])}")
    return PreparedWindow(policy_input, action, anchor, action_is_pad)
