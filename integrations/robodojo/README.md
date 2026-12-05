# RoboDojo Stack Bowls pilot

Run the official RoboDojo evaluator on the RTX simulator machine. Keep the demonstration,
LeRobot environment, and all policy checkpoints on the A800/CPFS side. The two hosts connect
with the official XPolicyLab WebSocket protocol. Pin XPolicyLab to the commit used by the
RoboDojo simulator checkout.

## A800

Put the XPolicyLab checkout's parent, the checkout itself, and the project `src` on
`PYTHONPATH`. The converter uses `h5py` and XPolicyLab's robot-state packer and RGB decoder.
Convert one official `stack_bowls/arx_x5` joint demonstration and train it with LeRobot:

```bash
python scripts/prepare_robodojo_smoke.py --config configs/robodojo/pilot.toml \
  --episode /path/on/cpfs/episode_0000000.hdf5
vla-state-action prepare --config configs/robodojo/pilot.toml
vla-state-action train --config configs/robodojo/pilot.toml --run-dir runs/robodojo/pilot-train
vla-state-action serve-robodojo --config configs/robodojo/pilot.toml \
  --checkpoint runs/robodojo/pilot-train/train/checkpoints/last/pretrained_model \
  --run-dir runs/robodojo/pilot-serve
```

The policy server listens on loopback. Forward the OEM-side local port to the policy server
port on A800 using the available SSH route. Keep the loaded checkpoint on CPFS.

## RTX simulator host

Copy only `integrations/robodojo/VLAStateAction/` to the simulator checkout's
`XPolicyLab/policy/VLAStateAction/` and use the official RoboDojo simulator environment
and Stack Bowls assets. Set `VLA_ROBODOJO_MAX_STEPS=24` for a bounded pipeline check.

```bash
VLA_ROBODOJO_MAX_STEPS=24 bash scripts/robodojo.sh client \
  --task stack_bowls --env-cfg arx_x5 --action-type joint \
  --policy-name VLAStateAction --policy-host 127.0.0.1 --policy-port 24795 \
  --ckpt stack-bowls-pi05-pilot --eval-num 1
```

The client-side checkpoint name is an output label. The server's `served_checkpoint.json`
records the exact loaded checkpoint. A bounded rollout checks policy loading, transport,
control execution, and result recording. Full-task success is measured in uncapped runs.
