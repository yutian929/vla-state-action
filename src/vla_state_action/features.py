"""Preserve the channel-first policy contract for native dataset cameras."""


def canonical_camera_axes(features: dict) -> dict:
    return {
        name: {**feature, "names": ["height", "width", "channels"]}
        if feature.get("dtype") in ("image", "video")
        and tuple(feature.get("names") or ()) == ("height", "width", "rgb")
        else feature
        for name, feature in features.items()
    }
