"""Encode training targets and decode policy action chunks."""

from __future__ import annotations

from typing import TYPE_CHECKING, Literal

import numpy as np

from .state import validate_floating_array

if TYPE_CHECKING:
    from torch import Tensor

ActionMode = Literal["native_eef", "absolute_joint", "relative_joint"]

ACTION_DIMENSIONS: dict[ActionMode, int] = {
    "native_eef": 7,
    "absolute_joint": 14,
    "relative_joint": 14,
}

# RoboTwin ALOHA AgileX order: left six joints, left grip, right six joints,
# right grip. Gripper commands retain their dataset values in all encodings.
_ARM_SLICES = (slice(0, 6), slice(7, 13))


def _transform(
    chunk: np.ndarray | Tensor,
    mode: ActionMode,
    anchor: np.ndarray | Tensor | None,
    direction: Literal[-1, 1],
) -> np.ndarray | Tensor:
    if mode not in ACTION_DIMENSIONS:
        raise ValueError(f"Unknown action representation: {mode!r}")
    chunk = validate_floating_array(chunk, "Action chunk")
    width = ACTION_DIMENSIONS[mode]
    if chunk.ndim < 2 or chunk.shape[-2] == 0 or chunk.shape[-1] != width:
        raise ValueError(
            f"{mode} requires shape (..., H, {width}) with H >= 1, got {tuple(chunk.shape)}"
        )
    numpy = isinstance(chunk, np.ndarray)
    result = chunk.copy() if numpy else chunk.clone()
    if mode != "relative_joint":
        return result

    if anchor is None:
        raise ValueError("relative_joint requires a measured joint-state anchor")
    anchor = validate_floating_array(anchor, "Joint-state anchor")
    if isinstance(anchor, np.ndarray) != numpy:
        raise TypeError("Action chunk and anchor must use the same array backend")
    if not numpy and chunk.device != anchor.device:
        raise ValueError("Action chunk and anchor must be on the same device")
    expected = (*chunk.shape[:-2], width)
    if tuple(anchor.shape) != expected:
        raise ValueError(f"Anchor must have shape {expected}, got {tuple(anchor.shape)}")

    for arm in _ARM_SLICES:
        # The same measured pose is used for every command in this chunk.
        result[..., arm] = chunk[..., arm] + direction * anchor[..., None, arm]
    return result


def encode_actions(
    action_chunk: np.ndarray | Tensor,
    mode: ActionMode,
    anchor: np.ndarray | Tensor | None = None,
) -> np.ndarray | Tensor:
    """Encode native targets (..., H, D) using the query-time pose for `relative_joint`."""
    return _transform(action_chunk, mode, anchor, -1)


def decode_actions(
    action_chunk: np.ndarray | Tensor,
    mode: ActionMode,
    anchor: np.ndarray | Tensor | None = None,
) -> np.ndarray | Tensor:
    """Recover native commands for the benchmark controller from a policy chunk."""
    return _transform(action_chunk, mode, anchor, 1)
