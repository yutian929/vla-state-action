import subprocess

import pytest

from vla_state_action import cli


@pytest.mark.parametrize(
    "weight_files", [("model.safetensors",), ("adapter_config.json", "adapter_model.safetensors")]
)
def test_config_run_uses_checkpoint_from_its_training_job(monkeypatch, tmp_path, weight_files):
    config = tmp_path / "pilot.toml"
    config.write_text('benchmark = "libero"\ntask = "libero_spatial"\nseed = 0\n')
    output = tmp_path / "result"
    jobs = []

    def run(argv, *, check):
        assert check
        jobs.append(argv)
        if argv[4] == "train":
            checkpoint = output / "training/train/checkpoints/last/pretrained_model"
            checkpoint.mkdir(parents=True)
            for filename in weight_files:
                (checkpoint / filename).touch()

    monkeypatch.setattr(cli.subprocess, "run", run)
    cli._run_pipeline(config, str(output))
    assert [job[4] for job in jobs] == ["train", "eval"]
    assert str(output / "training/train/checkpoints/last/pretrained_model") in jobs[1]
    assert str(config) in jobs[0] and str(config) in jobs[1]


def test_config_run_does_not_evaluate_after_training_failure(monkeypatch, tmp_path):
    config = tmp_path / "pilot.toml"
    config.touch()
    jobs = []

    def run(argv, *, check):
        jobs.append(argv)
        raise subprocess.CalledProcessError(1, argv)

    monkeypatch.setattr(cli.subprocess, "run", run)
    with pytest.raises(subprocess.CalledProcessError):
        cli._run_pipeline(config, str(tmp_path / "result"))
    assert [job[4] for job in jobs] == ["train"]
