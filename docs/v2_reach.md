# V2 Reach

`Isaac-Reach-OpenArm-V2-Bi-v0` controls the 14 arm joints. Its Play variant is `Isaac-Reach-OpenArm-V2-Bi-Play-v0`. The grippers stay closed.

Targets are expressed in `arm_origin`, the midpoint of the two base origins. For the standard pedestal this is 697 mm above the pedestal origin. The initial workspace is X = 0.25–0.45 m, Y = ±0.08–0.25 m, Z = −0.27 to −0.15 m relative to this frame. Target orientations are within ±0.2 rad of the Home TCP orientation.

FrameTransformer reads each TCP through `ee_base_link` with the source grasp-frame transform. Commands, position/orientation rewards, error metrics and current-frame markers all use this TCP. The two grasp-frame Xforms remain discoverable in the USD without adding rigid bodies.

The V2 task retains the existing bimanual observation/action structure and reward weights. Physics runs at 5 ms with four substeps per policy step. PPO configuration retains the existing network and hyperparameters, with a separate V2 experiment name.

## Run

Install OpenArm in the Isaac Lab 3.0 / Isaac Sim 6.2 environment. Select a backend with `physics=isaacsim_physx` or `physics=newton_mjwarp`:

```bash
uv pip install -e source/openarm
isaaclab train --rl_library rsl_rl physics=isaacsim_physx \
  --task Isaac-Reach-OpenArm-V2-Bi-v0 --num_envs 64
python scripts/tools/smoke_tasks.py --task Isaac-Reach-OpenArm-V2-Bi-v0 \
  --num-envs 4 --steps 240 --vary-actions \
  --report .asset_build/v2/reach_bi.json
```

## Cell Reach

`Isaac-Reach-OpenArm-V2-Cell-v0` and `Isaac-Reach-OpenArm-V2-Cell-Play-v0` reuse the TCP commands and 14 arm actions. The lifter remains a movable joint held at its configured height. Reset restores the position target and zero velocity. Lifter gravity compensation is disabled; the ordinary position PD retains its load-dependent steady-state error. Targets follow `arm_origin` on the carriage.

Cell Reach enables the static workstation colliders on both simulation backends. For a comparison without workstation contacts, pass `env.scene.robot.spawn.workstation_collisions=false`. Self-collision follows the selected asset variant. Carriage-to-guide filter relationships are local to each cloned environment. Initial arm poses stay close to Home to avoid starting inside the tabletop.

```bash
python scripts/tools/smoke_tasks.py --task Isaac-Reach-OpenArm-V2-Cell-v0 \
  --num-envs 2 --steps 240 --lifter-height 0.15 --vary-actions \
  --report .asset_build/v2/reach_cell.json
isaaclab train --rl_library rsl_rl physics=isaacsim_physx \
  --task Isaac-Reach-OpenArm-V2-Cell-v0 --num_envs 64
```

## Optional arm gravity compensation

V2 Bimanual and Cell Reach support per-arm `gravity_compensation` switches, disabled by default. The backend computes `g(q)` from the current articulation pose and mass properties at each physics step. Joint position targets go to the implicit PD drive, and the actuator effort target supplies `g(q)` as torque feedforward. PhysX limits the PD drive force separately from this additional effort. Lifter compensation is disabled independently of these arm switches.

Enable both arms when training or playing a compensated policy:

```bash
PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}" isaaclab train --rl_library rsl_rl physics=isaacsim_physx \
  --task Isaac-Reach-OpenArm-V2-Cell-v0 --num_envs 256 \
  --run_name gravity_compensation \
  env.actions.left_arm_action.gravity_compensation=true \
  env.actions.right_arm_action.gravity_compensation=true
```

Use the same two overrides with `play.py`. Existing checkpoints were trained with these switches off; use a separate run when evaluating or fine-tuning with compensation enabled.
