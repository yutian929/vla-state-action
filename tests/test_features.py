from vla_state_action.features import canonical_camera_axes


def test_robotwin_video_axis_alias_is_fixed_without_editing_source_metadata():
    original = {
        "observation.images.cam_high": {
            "dtype": "video", "shape": [480, 640, 3], "names": ["height", "width", "rgb"],
        },
        "action": {"dtype": "float32", "shape": [14], "names": ["motors"]},
    }
    result = canonical_camera_axes(original)
    assert result["observation.images.cam_high"]["names"][-1] == "channels"
    assert result["observation.images.cam_high"]["shape"] == [480, 640, 3]
    assert original["observation.images.cam_high"]["names"][-1] == "rgb"
    assert result["action"] == original["action"]
