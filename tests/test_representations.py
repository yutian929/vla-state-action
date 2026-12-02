import json

import numpy as np
import pytest

from vla_state_action.action import decode_actions, encode_actions
from vla_state_action.data import inspect_dataset, prepare_window
from vla_state_action.state import select_state


def test_query_relative_chunk_keeps_gripper_commands_and_round_trips():
    anchor = np.arange(14, dtype=np.float32) / 10
    targets = np.stack((anchor + 0.2, anchor - 0.5, anchor + 0.9))

    labels = encode_actions(targets, "relative_joint", anchor)
    assert labels.shape == targets.shape
    np.testing.assert_array_equal(labels[:, [6, 13]], targets[:, [6, 13]])
    np.testing.assert_allclose(labels[:, 0], [0.2, -0.5, 0.9], atol=1e-7)
    np.testing.assert_allclose(decode_actions(labels, "relative_joint", anchor), targets, atol=1e-7)


def test_batched_torch_action_round_trip():
    torch = pytest.importorskip("torch")
    anchors = torch.linspace(-0.5, 0.5, 28).reshape(2, 14)
    targets = anchors[:, None, :] + torch.tensor([0.05, 0.10, -0.15]).reshape(1, 3, 1)
    result = encode_actions(targets, "relative_joint", anchors)
    assert result.dtype == targets.dtype
    assert result.device == targets.device
    torch.testing.assert_close(result[..., [6, 13]], targets[..., [6, 13]], rtol=0, atol=0)
    torch.testing.assert_close(decode_actions(result, "relative_joint", anchors), targets)


@pytest.mark.parametrize("mode,width", [("absolute_joint", 14), ("native_eef", 7)])
def test_native_copies_preserve_benchmark_commands(mode, width):
    raw = np.arange(2 * width, dtype=np.float32).reshape(2, width)
    encoded = encode_actions(raw, mode)
    assert encoded is not raw
    np.testing.assert_array_equal(encoded, raw)
    np.testing.assert_array_equal(decode_actions(encoded, mode), raw)


def test_relative_requires_one_correctly_batched_raw_measured_anchor():
    raw = np.zeros((2, 3, 14), dtype=np.float32)
    with pytest.raises(ValueError, match="requires a measured joint-state anchor"):
        encode_actions(raw, "relative_joint")
    with pytest.raises(ValueError, match=r"Anchor must have shape \(2, 14\)"):
        encode_actions(raw, "relative_joint", np.zeros((2, 3, 14), dtype=np.float32))


def test_no_model_state_for_relative_joint_keeps_raw_anchor_separate():
    measured_q = np.linspace(-0.5, 0.5, 14, dtype=np.float32)
    raw = {
        "observation.state": measured_q,
        "observation.measured_joint": measured_q,
        "observation.images.cam_high": np.zeros((3, 4, 4), dtype=np.uint8),
        "task": "Arrange the blocks",
        "action": np.stack((measured_q + 0.1, measured_q + 0.2)),
        "action_is_pad": np.array([False, True]),
    }
    prepared = prepare_window(
        raw, "robotwin", "none", "relative_joint", joint_anchor_key="observation.measured_joint"
    )
    assert set(prepared.policy_input) == {"observation.images.cam_high", "task"}
    np.testing.assert_array_equal(prepared.anchor, measured_q)
    assert prepared.anchor is not measured_q
    np.testing.assert_array_equal(prepared.action_is_pad, [False, True])
    np.testing.assert_allclose(
        decode_actions(prepared.action, "relative_joint", prepared.anchor), raw["action"], atol=1e-7
    )


def test_augmenting_state_does_not_change_the_anchors():
    measured_q = np.ones((2, 14), dtype=np.float32)
    measured_eef = np.full((2, 16), 3, dtype=np.float32)
    raw = {
        "observation.state": measured_q,
        "observation.eef": measured_eef,
        "observation.measured_joint": measured_q,
        "action": np.zeros((2, 3, 14), dtype=np.float32),
    }
    q_state = prepare_window(
        raw, "robotwin", "q+g", "relative_joint", joint_anchor_key="observation.measured_joint"
    )
    eef_state = prepare_window(
        raw,
        "robotwin",
        "eef+g",
        "relative_joint",
        eef_state_key="observation.eef",
        joint_anchor_key="observation.measured_joint",
    )
    q_state.policy_input["observation.state"][0, 0] = 123.0
    assert q_state.anchor[0, 0] == measured_q[0, 0] == 1.0
    np.testing.assert_array_equal(eef_state.policy_input["observation.state"], measured_eef)
    np.testing.assert_array_equal(q_state.action, eef_state.action)
    np.testing.assert_array_equal(q_state.anchor, eef_state.anchor)


def test_state_none_does_not_read_observation():
    class UnreadableDict(dict):
        def __getitem__(self, key):
            raise AssertionError(f"Read hidden field {key!r}")

    assert select_state(UnreadableDict(joint_state=None), "none") is None


def test_public_layouts_reject_missing_or_mislabelled_physical_state(tmp_path):
    meta = tmp_path / "meta"
    meta.mkdir()
    metadata = {
        "fps": 10.0,
        "codebase_version": "v3.0",
        "features": {
            "observation.state": {"shape": [8], "dtype": "float32"},
            "action": {"shape": [7], "dtype": "float32"},
            "observation.images.image": {"shape": [256, 256, 3], "dtype": "video"},
        },
    }
    (meta / "info.json").write_text(json.dumps(metadata))
    info = inspect_dataset(tmp_path, "libero", "eef+g", "native_eef")
    assert info["data_fields"] == {"eef_state": "observation.state"}
    with pytest.raises(ValueError, match="explicit measured joint_state_key"):
        inspect_dataset(tmp_path, "libero", "q+g", "native_eef")
    with pytest.raises(ValueError, match="distinct dataset features"):
        inspect_dataset(tmp_path, "libero", "q+g", "native_eef", joint_state_key="observation.state")
    with pytest.raises(ValueError, match="explicit measured eef_state_key"):
        inspect_dataset(tmp_path, "robotwin", "eef+g", "absolute_joint")
    with pytest.raises(ValueError, match="action label cannot be used"):
        inspect_dataset(tmp_path, "libero", "q+g", "native_eef", joint_state_key="action")


def test_native_robotwin_state_cannot_be_an_offline_measured_anchor():
    batch = {
        "observation.state": np.ones((14,), dtype=np.float32),
        "action": np.zeros((3, 14), dtype=np.float32),
    }
    with pytest.raises(ValueError, match="separate measured joint_anchor_key"):
        prepare_window(batch, "robotwin", "none", "relative_joint")
    with pytest.raises(ValueError, match="separate measured joint_anchor_key"):
        prepare_window(
            batch, "robotwin", "none", "relative_joint", joint_anchor_key="observation.state"
        )
    with pytest.raises(ValueError, match="explicit measured joint_state_key"):
        prepare_window(batch, "robotwin", "q+g", "absolute_joint", state_encoding="table")


def test_table_eef_channels_are_explicit_and_validated():
    batch = {
        "observation.measured_eef": np.ones((7,), dtype=np.float32),
        "action": np.zeros((3, 7), dtype=np.float32),
    }
    window = prepare_window(
        batch, "libero", "eef+g", "native_eef", state_encoding="table",
        eef_state_key="observation.measured_eef",
    )
    np.testing.assert_array_equal(window.policy_input["observation.state"], np.ones(7))
    with pytest.raises(ValueError, match="requires 8 channels"):
        prepare_window(
            batch, "libero", "eef+g", "native_eef",
            eef_state_key="observation.measured_eef",
        )
