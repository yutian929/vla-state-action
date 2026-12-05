"""Project configuration and directories shared by the pipeline entry points."""

from __future__ import annotations

import os
from pathlib import Path
import tomllib

PROJECT_ROOT = Path(__file__).resolve().parents[2]
ARTIFACT_ROOT = Path(
    os.environ.get("VLA_ARTIFACT_ROOT", PROJECT_ROOT.parent / "vla-state-action-artifacts")
).resolve()


def load_config(path: Path) -> dict:
    with path.open("rb") as stream:
        config = tomllib.load(stream)
    if config.get("benchmark") not in ("libero", "robotwin", "robodojo"):
        raise ValueError(f"Unsupported benchmark in {path}")
    if not config.get("task") or not isinstance(config.get("seed"), int):
        raise ValueError("task and an integer seed are required")
    return config


def artifact_path(value: str) -> Path:
    path = Path(value).expanduser()
    if path.is_absolute():
        return path
    if ".." in path.parts:
        raise ValueError("Artifact paths cannot escape the artifact root")
    return ARTIFACT_ROOT / path
