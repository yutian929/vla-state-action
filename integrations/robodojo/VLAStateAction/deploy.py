"""Run the official RoboDojo action loop with an optional smoke-test step cap."""

import os
from XPolicyLab.policy.demo_policy.deploy import (
    eval_one_episode as _run_episode,
    eval_one_episode_batch as _run_episode_batch,
)


def eval_one_episode(task_env, model_client):
    max_steps = os.environ.get("VLA_ROBODOJO_MAX_STEPS")
    if max_steps is None:
        return _run_episode(task_env, model_client)
    count = int(max_steps)
    if count <= 0:
        raise ValueError("VLA_ROBODOJO_MAX_STEPS must be positive")
    original = task_env.step_lim
    task_env.step_lim = min(original, count)
    try:
        return _run_episode(task_env, model_client)
    finally:
        task_env.step_lim = original


def eval_one_episode_batch(task_env, model_client):
    if os.environ.get("VLA_ROBODOJO_MAX_STEPS"):
        raise ValueError("The bounded RoboDojo pilot expects one unbatched environment")
    return _run_episode_batch(task_env, model_client)
