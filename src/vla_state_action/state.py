"""Select the proprioceptive fields visible to the policy."""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, Literal

import numpy as np

if TYPE_CHECKING:
    from torch import Tensor

StateMode = Literal["none", "q+g", "eef+g"]

_MEASURED_FIELDS = {"q+g": "joint_state", "eef+g": "eef_state"}


def validate_floating_array(value: object, label: str) -> np.ndarray | Tensor:
    """Check numerical inputs without moving tensors off their device."""
    if isinstance(value, np.ndarray):
        floating = np.issubdtype(value.dtype, np.floating)
        finite = floating and bool(np.isfinite(value).all())
    else:
        try:
            import torch
        except ImportError:
            raise TypeError(f"{label} must be a NumPy array or a Torch tensor") from None
        if not isinstance(value, torch.Tensor):
            raise TypeError(f"{label} must be a NumPy array or a Torch tensor")
        floating = value.is_floating_point()
        finite = floating and bool(torch.isfinite(value).all().item())
    if not floating:
        raise TypeError(f"{label} must have floating point dtype")
    if not finite:
        raise ValueError(f"{label} contains non-finite values")
    return value


def select_state(
    observation: Mapping[str, object], mode: StateMode
) -> np.ndarray | Tensor | None:
    """Return state from a canonical observation, without modifying it.

    `joint_state` and `eef_state` are distinct inputs. Their channel layout is
    validated by the benchmark data adapter before this selector is used.
    """
    if mode == "none":
        return None
    if mode not in _MEASURED_FIELDS:
        raise ValueError(f"Unknown state representation: {mode!r}")
    key = _MEASURED_FIELDS[mode]
    if key not in observation:
        raise ValueError(f"State representation {mode!r} requires field {key!r}")
    state = validate_floating_array(observation[key], key)
    if state.ndim == 0 or state.shape[-1] == 0:
        raise ValueError(f"{key} must have at least one channel")
    return state
