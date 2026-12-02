"""Run preparation, a bounded training job, or a simulator evaluation from TOML."""

from __future__ import annotations

import argparse
from contextlib import contextmanager, nullcontext
from datetime import datetime
from fractions import Fraction
from importlib import import_module
import json
import os
from pathlib import Path
import shlex
import shutil
import socket
import subprocess
import sys
import time
from unittest.mock import patch

from .config import ARTIFACT_ROOT, PROJECT_ROOT, artifact_path, load_config
from .data import inspect_dataset
from .features import canonical_camera_axes


def _arg(name: str, value) -> str:
    return f"--{name}={value if isinstance(value, str) else json.dumps(value, separators=(',', ':'))}"


def _need(path: Path, file: str) -> Path:
    if not (path / file).is_file():
        raise FileNotFoundError(f"Required artifact missing: {path / file}")
    return path


def _offline_environment() -> None:
    cache = ARTIFACT_ROOT / "cache"
    os.environ.setdefault("HF_HOME", str(cache / "hf"))
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("HF_DATASETS_OFFLINE", "1")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")


def _prepare(config: dict) -> dict:
    dataset = config["dataset"]
    root = _need(artifact_path(dataset["root"]), "meta/info.json")
    if not any((root / "data").glob("**/*.parquet")):
        raise ValueError(f"Dataset has metadata but no local data shards: {root}")
    overrides = {
        name: dataset[name]
        for name in ("joint_state_key", "eef_state_key", "joint_anchor_key", "state_encoding")
        if name in dataset
    }
    manifest = inspect_dataset(root, config["benchmark"], config["state"], config["action"], **overrides)
    if "episodes" in dataset:
        manifest["selected_episodes"] = dataset["episodes"]
    return manifest


def _new_run(config_file: Path, override: str | None, suffix: str) -> Path:
    name = f"{config_file.parent.name}-{config_file.stem}-{suffix}-{datetime.now():%Y%m%d-%H%M%S-%f}"
    directory = artifact_path(override or f"runs/{name}")
    directory.mkdir(parents=True, exist_ok=False)
    shutil.copy2(config_file, directory / "experiment.toml")
    return directory


def _save_args(directory: Path, entry: str, args: list[str]) -> None:
    command = shlex.join([entry, *args])
    (directory / f"{entry}.args.txt").write_text(command + "\n", encoding="utf-8")


def _run_policy_module(entry: str, args: list[str], *, state_free: bool | None = None, pi05: bool = False) -> None:
    module = import_module(f"lerobot.scripts.{entry.replace('-', '_')}")
    integration_patch = nullcontext()
    if entry == "lerobot-train":
        factory = import_module("lerobot.policies.factory")
        dataset_to_policy_features = factory.dataset_to_policy_features

        def make_features(features):
            return dataset_to_policy_features(canonical_camera_axes(features))

        integration_patch = patch.object(factory, "dataset_to_policy_features", make_features)
    elif entry == "lerobot-eval":
        write_video = module.write_video

        def write_video_with_rational_fps(video_path, frames, fps):
            # The served environment returns a float FPS. PyAV requires a rational.
            return write_video(video_path, frames, Fraction(str(fps)))

        integration_patch = patch.object(module, "write_video", write_video_with_rational_fps)

    with integration_patch:
        if pi05:
            from .pi05 import run_pi05_cli

            tokenizer = artifact_path(
                os.environ.get("VLA_PI05_TOKENIZER", "env-setup/paligemma-tokenizer")
            )
            _need(tokenizer, "tokenizer_config.json")
            run_pi05_cli(module, args, tokenizer=tokenizer, state_free=state_free)
        else:
            with patch.object(sys, "argv", [entry, *args]):
                module.main()


def _train(config: dict, config_file: Path, run_dir: str | None) -> None:
    manifest = _prepare(config)
    dataset, train = config["dataset"], config["train"]
    natural_state = "eef+g" if config["benchmark"] == "libero" else "q+g"
    if (
        manifest["state_encoding"] != "native"
        or config["state"] not in ("none", natural_state)
        or any(key != "observation.state" for key in manifest["data_fields"].values())
    ):
        raise ValueError("This state encoding needs a matched training and evaluation adapter")
    relative = config["action"] == "relative_joint"
    if relative:
        raise ValueError("Joint-relative encoding is available in preparation; training requires the measured-anchor simulator adapter")
    steps = int(train["steps"])
    horizon, execute = int(train["chunk_size"]), int(train["execute_steps"])
    if steps < 1 or not 1 <= execute <= horizon:
        raise ValueError("Require positive steps and 1 <= execute_steps <= chunk_size")
    normalization = train.get("normalization", "QUANTILES").upper()
    stats_keys = {"QUANTILES": {"q01", "q99"}, "MEAN_STD": {"mean", "std"}}
    if normalization not in stats_keys:
        raise ValueError(f"Unknown train.normalization: {normalization}")
    stats_file = artifact_path(dataset["root"]) / "meta/stats.json"
    stats = json.loads(stats_file.read_text(encoding="utf-8"))
    for feature in ("observation.state", "action"):
        missing = stats_keys[normalization] - stats.get(feature, {}).keys()
        if missing:
            raise ValueError(f"{stats_file} lacks {sorted(missing)} for {feature}; choose matching train.normalization")
    checkpoint = _need(artifact_path(train["checkpoint"]), "model.safetensors")
    output = _new_run(config_file, run_dir, "train")
    options = {
        "dataset.repo_id": dataset["repo_id"],
        "dataset.root": str(artifact_path(dataset["root"])),
        "dataset.revision": dataset["revision"],
        "dataset.video_backend": dataset.get("video_backend", "pyav"),
        "policy.type": "pi05",
        "policy.pretrained_path": str(checkpoint),
        "policy.device": train.get("device", "cuda"),
        "policy.dtype": train.get("dtype", "bfloat16"),
        "policy.use_relative_actions": relative,
        "policy.use_proprioceptive_memory": False,
        "policy.normalization_mapping": {"VISUAL": "IDENTITY", "STATE": normalization, "ACTION": normalization},
        "policy.chunk_size": horizon,
        "policy.n_action_steps": execute,
        "policy.empty_cameras": train.get("empty_cameras", 1 if config["benchmark"] == "libero" else 0),
        "policy.train_expert_only": train.get("train_expert_only", True),
        "policy.gradient_checkpointing": train.get("gradient_checkpointing", True),
        "policy.push_to_hub": False,
        "seed": config["seed"],
        "output_dir": str(output / "train"),
        "steps": steps,
        "batch_size": train["batch_size"],
        "num_workers": train.get("workers", 0),
        "save_freq": steps,
        "log_freq": 1,
        "trackio.enable": False,
    }
    if "episodes" in dataset:
        options["dataset.episodes"] = dataset["episodes"]
    args = [_arg(key, value) for key, value in options.items()]
    _save_args(output, "lerobot-train", args)
    print(f"Training outputs: {output}", flush=True)
    _run_policy_module("lerobot-train", args, pi05=True, state_free=config["state"] == "none")


def _environment_options(config: dict) -> dict:
    options = dict(config["eval"].get("environment", {}))
    options["task"] = config["task"]
    if "task_ids" in config:
        options["task_ids"] = config["task_ids"]
    return options


@contextmanager
def _simulator(config: dict, output: Path):
    from lerobot.envs.factory import make_env_config

    benchmark, evaluation = config["benchmark"], config["eval"]
    settings = make_env_config(benchmark, **_environment_options(config)).sim_settings()
    port = int(evaluation["port"])
    if not 1024 <= port <= 65535:
        raise ValueError("eval.port must be between 1024 and 65535")
    host = "127.0.0.1"
    endpoint = f"tcp/{host}:{port}"
    with socket.socket() as available:
        available.bind((host, port))
    args = [
        str(PROJECT_ROOT / "scripts/sim_server.sh"),
        benchmark,
        _arg("deployment", benchmark),
        *[_arg(f"sim.{key}", value) for key, value in settings.items() if value is not None],
        _arg("zenoh.listen_endpoints", [endpoint]),
    ]
    with (output / "simulator.log").open("w", encoding="utf-8") as stream:
        server = subprocess.Popen(args, stdout=stream, stderr=subprocess.STDOUT)
        try:
            deadline = time.monotonic() + 60
            while time.monotonic() < deadline and server.poll() is None:
                try:
                    with socket.create_connection((host, port), timeout=1):
                        break
                except OSError:
                    time.sleep(1)
            else:
                raise RuntimeError(f"Simulator did not start; inspect {output / 'simulator.log'}")
            yield endpoint
        finally:
            if server.poll() is None:
                server.terminate()
                try:
                    server.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    server.kill()
                    server.wait()


def _evaluate(config: dict, config_file: Path, run_dir: str | None, checkpoint_arg: str | None) -> None:
    evaluation = config["eval"]
    checkpoint_value = checkpoint_arg or evaluation.get("checkpoint")
    if not checkpoint_value:
        raise ValueError("Pass --checkpoint or set eval.checkpoint")
    checkpoint = _need(artifact_path(checkpoint_value), "model.safetensors")
    policy = json.loads((checkpoint / "config.json").read_text())
    if config.get("action") == "relative_joint" or policy.get("use_relative_actions"):
        raise ValueError("Relative Joint rollout requires the measured-anchor simulator adapter")
    output = _new_run(config_file, run_dir, "eval")
    options = {
        "policy.path": str(checkpoint),
        "policy.device": evaluation.get("device", "cuda"),
        "env.type": config["benchmark"],
        **{f"env.{key}": value for key, value in _environment_options(config).items()},
        "eval.n_episodes": evaluation["episodes"],
        "eval.batch_size": 1,
        "eval.use_async_envs": False,
        "eval.max_episode_steps": evaluation["max_steps"],
        "output_dir": str(output / "eval"),
        "seed": config["seed"],
    }
    if "rename_map" in evaluation:
        options["rename_map"] = evaluation["rename_map"]

    print(f"Evaluation outputs: {output}", flush=True)
    with _simulator(config, output) as endpoint:
        options["env.server.endpoint"] = endpoint
        args = [_arg(key, value) for key, value in options.items()]
        _save_args(output, "lerobot-eval", args)
        _run_policy_module("lerobot-eval", args, pi05=policy["type"] == "pi05",
                           state_free=None if "state" not in config else config["state"] == "none")
    result_file = output / "eval/eval_info.json"
    summary = json.loads(result_file.read_text(encoding="utf-8"))
    for video in summary["overall"].get("video_paths", []):
        path = Path(video)
        if not path.is_file() or path.stat().st_size == 0:
            raise RuntimeError(f"Evaluation reported a video that was not saved: {path}")



def _check(config: dict, config_file: Path, run_dir: str | None) -> None:
    import numpy as np
    from lerobot.envs.configs import EnvClientConfig
    from lerobot.envs.factory import make_env, make_env_config

    output = _new_run(config_file, run_dir, "check")
    with _simulator(config, output) as endpoint:
        options = {**_environment_options(config), "server": EnvClientConfig(endpoint)}
        envs = make_env(make_env_config(config["benchmark"], **options), n_envs=1)
        try:
            env = next(iter(next(iter(envs.values())).values()))
            obs, _ = env.reset(seed=config["seed"])
            cameras = {
                name: list(image.shape)
                for name, image in obs.items()
                if name.startswith("observation.images.") and np.asarray(image).std() > 1
            }
            if len(cameras) < (2 if config["benchmark"] == "libero" else 3):
                raise RuntimeError(f"Missing RGB frames: {sorted(obs)}")
            state = np.asarray(obs["observation.state"])
            expected_width = 8 if config["benchmark"] == "libero" else 14
            if state.shape != (1, expected_width):
                raise RuntimeError(f"Unexpected state shape: {state.shape}")
            if config["benchmark"] == "libero":
                action = np.array([[0.1, 0, 0, 0, 0, 0, -1]], dtype=np.float32)
            else:
                action = np.array(obs["observation.state"], dtype=np.float32, copy=True)
                action[:, 0] += 0.04
            env.step(action)
            result = {"task": config["task"], "seed": config["seed"], "cameras": cameras,
                      "state_shape": list(state.shape), "action_shape": list(action.shape), "steps": 1}
            (output / "transport-check.json").write_text(json.dumps(result, indent=2) + "\n")
            print(json.dumps(result, indent=2), flush=True)
        finally:
            for tasks in envs.values():
                for instance in tasks.values():
                    instance.close()

def _run_pipeline(config_file: Path, run_dir: str | None) -> None:
    output = _new_run(config_file, run_dir, "pipeline")
    print(f"Pipeline outputs: {output}", flush=True)
    entry = [sys.executable, "-u", "-m", "vla_state_action.cli"]
    train_folder = output / "training"
    common = ["--config", str(config_file.resolve())]
    subprocess.run([*entry, "train", *common, "--run-dir", str(train_folder)], check=True)
    checkpoint = train_folder / "train/checkpoints/last/pretrained_model"
    _need(checkpoint, "model.safetensors")
    subprocess.run([
        *entry, "eval", *common,
        "--checkpoint", str(checkpoint),
        "--run-dir", str(output / "evaluation"),
    ], check=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("prepare", "check", "train", "eval", "run"):
        command = commands.add_parser(name)
        command.add_argument("--config", type=Path, required=True)
        if name != "prepare":
            command.add_argument("--run-dir")
        if name == "eval":
            command.add_argument("--checkpoint")
    options = parser.parse_args()
    _offline_environment()
    config = load_config(options.config)
    if options.command == "prepare":
        print(json.dumps(_prepare(config), indent=2))
    elif options.command == "check":
        _check(config, options.config, options.run_dir)
    elif options.command == "train":
        _train(config, options.config, options.run_dir)
    elif options.command == "run":
        _run_pipeline(options.config, options.run_dir)
    else:
        _evaluate(config, options.config, options.run_dir, options.checkpoint)


if __name__ == "__main__":
    main()
