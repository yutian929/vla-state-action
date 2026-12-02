# Which State for Which Action?

Config-driven VLA manipulation experiments with LeRobot 0.7.0. The policies,
dataset reader, training loop, checkpoints and evaluation are provided by
LeRobot. Project code owns experiment settings and representation semantics.

## DSW workspace

- Checkout: `/mnt/cpfs/zbl-cpfs-new/USERS/thunderzhang/vla-state-action`
- Policy environment: `miniforge3/envs/vla-state-action`, relative to the DSW user directory.
- Local assets and outputs: `vla-state-action-artifacts/` beside this checkout.
- Simulator runtimes: `vla-state-action-validation/libero` and
  `vla-state-action-validation/robotwin` beside this checkout. The launcher
  reuses the verified EGL / Vulkan manifests and the private RoboTwin CUDA
  12.8 toolkit. Set `VLA_VALIDATION_ROOT` to relocate both runtimes.

Use an idle GPU. Choose the policy GPU with `CUDA_VISIBLE_DEVICES` and the
simulator's physical GPU with `VLA_SIM_GPU`. The defaults are GPU 0 for LIBERO
EGL and GPU 1 for RoboTwin. RoboTwin uses the official language generator with
a limit of 100 descriptions. The project serves simulators on localhost.

## Development run

Activate the project environment, then install this checkout with
`python -m pip install --no-deps --no-build-isolation -e .`. The Python entry
point also works with `PYTHONPATH=src python -m vla_state_action.cli`.

```bash
vla-state-action check --config configs/libero/baseline.toml
vla-state-action check --config configs/robotwin/baseline.toml

vla-state-action prepare --config configs/libero/pilot.toml

# Run both stages from one config (two updates in the checked-in development profiles).
CUDA_VISIBLE_DEVICES=0 vla-state-action run --config configs/libero/pilot.toml

# Or run the stages separately.
CUDA_VISIBLE_DEVICES=0 vla-state-action train --config configs/libero/pilot.toml

vla-state-action eval --config configs/libero/pilot.toml \
  --checkpoint /path/to/train/checkpoints/last/pretrained_model
```

The pilot configs select verified local slices (214 LIBERO frames and 478
RoboTwin frames, one demonstration each) and deliberately run two optimizer
updates. LIBERO uses quantile statistics and RoboTwin uses the mean/std
statistics supplied by its native dataset. Set `train.normalization` to switch
when the selected dataset supplies the matching statistics. The capped evaluation is a pipeline check. The baseline
TOMLs select the longer public-checkpoint evaluations. Each invocation that
produces outputs saves its resolved command, original config and output under
`vla-state-action-artifacts/runs`. Use `--run-dir` to name a new run.

## Data and control contract

Public LeRobot datasets provide native representations. LIBERO contains two
camera views, an 8-channel EEF/finger observation and 7-channel native EEF action.
Its public schema lacks measured joint positions. RoboTwin provides three
cameras and 14-channel native state/action with grippers at channels 6 and 13.
Upstream RoboTwin `joint_action.vector` uses drive targets. In the first
pinned public data shard, each action matches the following stored state
within the same episode. The public fields establish a native sequence of
joint targets; they do not establish measured articulation. Physical joint
readings must come from the articulation or a verified equivalent.

`state.py` selects what the policy sees. `action.py` encodes and decodes
chunks. Relative Joint uses one measured anchor for every step in a predicted
chunk. `data.py` validates fields and explicit encoding provenance, and keeps
the decoder anchor separate from the model input. For state-free π0.5 training,
the stock processor retains a state field for its interface and withholds it
from both prompt tokens and proprioceptive memory.

The initial training entry supports the stock native fields with absolute Joint
or native EEF actions. Table-format state swaps and relative Joint rollouts
require synchronized measured state in both the selected dataset and the
simulator adapter. The preparation codec and tests establish their contracts.
