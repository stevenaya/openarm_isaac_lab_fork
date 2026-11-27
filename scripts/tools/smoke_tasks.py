"""Load an OpenArm task and check finite observations, rewards, and joint state."""

import argparse
import json
from contextlib import ExitStack
from pathlib import Path
import sys
import traceback

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--task", required=True)
parser.add_argument("--physics", choices=("isaacsim_physx", "newton_mjwarp"), default="isaacsim_physx")
parser.add_argument("--device", default="cuda:0")
parser.add_argument("--steps", type=int, default=120)
parser.add_argument("--num-envs", type=int, default=2)
parser.add_argument("--report", type=Path, required=True)
parser.add_argument("--check-frames", action="store_true")
parser.add_argument("--vary-actions", action="store_true")
parser.add_argument("--workstation-collisions", action=argparse.BooleanOptionalAction, default=None)
parser.add_argument("--lifter-height", type=float, default=0.0)
args = parser.parse_args()
repo = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(repo), str(repo / "source/openarm")]
from isaaclab.app import launch_simulation

runtime = ExitStack()
result = {
    "task": args.task,
    "state": "starting",
    "device": args.device,
    "physics": args.physics,
    "num_envs": args.num_envs,
}
env = None
try:
    import torch
    import gymnasium as gym
    from isaaclab_tasks.utils import parse_env_cfg

    import openarm.tasks as task_package

    result["task_package"] = task_package.__file__
    cfg = parse_env_cfg(args.task, device=args.device, num_envs=args.num_envs, overrides=[f"physics={args.physics}"])
    cfg.seed = 42
    if "openarm_cell_lifter_joint" in cfg.scene.robot.init_state.joint_pos:
        if args.workstation_collisions is not None:
            cfg.scene.robot.spawn.workstation_collisions = args.workstation_collisions
        if not 0 <= args.lifter_height <= 0.3:
            raise ValueError("Lifter height must be in [0, .3] m")
        cfg.scene.robot.init_state.joint_pos["openarm_cell_lifter_joint"] = (
            args.lifter_height
        )
    runtime.enter_context(launch_simulation(cfg, {"device": args.device, "require_kit": True}))
    # Markers are visual only; skip their remote assets during a headless check.
    for group in [cfg.commands, cfg.scene]:
        if group is None:
            continue
        for value in vars(group).values():
            if hasattr(value, "debug_vis"):
                value.debug_vis = False
    env = gym.make(args.task, cfg=cfg)
    obs, _ = env.reset()

    def finite(value):
        if isinstance(value, dict):
            for child in value.values():
                finite(child)
        elif torch.is_tensor(value):
            assert torch.isfinite(value).all()

    finite(obs)
    robot = env.unwrapped.scene["robot"]
    from pxr import Usd, UsdPhysics

    root = env.unwrapped.sim.stage.GetPrimAtPath("/World/envs/env_0/Robot")
    variants = root.GetVariantSets()
    selected = {name: variants.GetVariantSelection(name) for name in ("PhysX", "Newton", "MuJoCo")}
    assert [key for key, value in selected.items() if value == "Enabled"] == [
        "PhysX" if args.physics == "isaacsim_physx" else "Newton"
    ], selected
    result["physics_variants"] = selected
    if args.physics == "newton_mjwarp":
        prims = list(Usd.PrimRange(root, Usd.TraverseInstanceProxies()))
        roots = [p for p in prims if p.HasAPI(UsdPhysics.ArticulationRootAPI)]
        assert len(roots) == 1 and roots[0].GetAttribute("newton:selfCollisionEnabled").Get() is False
        colliders = [p for p in prims if p.HasAPI(UsdPhysics.CollisionAPI)]
        finger_shapes = [p for p in colliders if "finger" in str(p.GetPath())]
        assert finger_shapes and all(UsdPhysics.CollisionAPI(p).GetCollisionEnabledAttr().Get() for p in finger_shapes)
        result["newton_self_collision"] = False
        result["finger_colliders_enabled"] = len(finger_shapes)
    if "openarm_cell_lifter_joint" in robot.joint_names:
        expected = cfg.scene.robot.spawn.workstation_collisions
        if expected is None:
            expected = args.physics == "isaacsim_physx"
        # Replicated environments can exist only in the solver; env_0 is the USD prototype.
        assert robot.num_instances == args.num_envs
        usd_env_ids = [i for i in range(args.num_envs) if env.unwrapped.sim.stage.GetPrimAtPath(
            f"/World/envs/env_{i}/Robot"
        )]
        assert 0 in usd_env_ids
        for i in usd_env_ids:
            path = f"/World/envs/env_{i}/Robot/Environment"
            world = env.unwrapped.sim.stage.GetPrimAtPath(path)
            shapes = [p for p in Usd.PrimRange(world, Usd.TraverseInstanceProxies()) if p.HasAPI(UsdPhysics.CollisionAPI)]
            assert shapes and all(UsdPhysics.CollisionAPI(p).GetCollisionEnabledAttr().Get() == expected for p in shapes)
        result["workstation_collisions"] = expected
        result["workstation_shape_count"] = len(shapes)
    result["joint_names"] = robot.joint_names
    result["body_names"] = robot.body_names
    result["mass_kg"] = robot.data.body_mass.torch[0].sum().item()
    result["gripper_limits"] = {
        name: {
            "effort": robot.data.joint_effort_limits.torch[0, i].item(),
            "velocity": robot.data.joint_vel_limits.torch[0, i].item(),
        }
        for i, name in enumerate(robot.joint_names)
        if "finger" in name
    }
    result["action_shape"] = list(env.action_space.shape)
    if "openarm_cell_lifter_joint" in robot.joint_names:
        from openarm.tasks.manager_based.openarm_manipulation.asset_paths import cell_structure
        cell = cell_structure(cfg.scene.robot.spawn.usd_path, "Newton" if args.physics == "newton_mjwarp" else "PhysX")
        stage = env.unwrapped.scene.stage
        result["fixed_base"] = robot.is_fixed_base
        assert robot.is_fixed_base
        fixed_index = robot.body_names.index(cell["base_name"])
        result["fixed_base_placeholder_mass_kg"] = robot.data.body_mass.torch[0, fixed_index].item()
        moving_indices = [i for i in range(len(robot.body_names)) if i != fixed_index]
        result["moving_mass_kg"] = robot.data.body_mass.torch[0, moving_indices].double().sum().item()
        assert abs(result["moving_mass_kg"] - cell["moving_mass_kg"]) < 5e-5
        assert abs(result["fixed_base_placeholder_mass_kg"] - cell["base_mass_kg"]) < 1e-9
        from pxr import Usd, UsdGeom, UsdPhysics
        environment_relative = cell["environment_relative"]
        result["static_environment_positions"] = []
        result["guide_filters"] = []
        for i in usd_env_ids:
            path = f"/World/envs/env_{i}"
            targets = (
                stage.GetPrimAtPath(path + "/Robot/openarm_cell_lifter_link")
                .GetRelationship("physics:filteredPairs")
                .GetTargets()
            )
            environment = stage.GetPrimAtPath(path + "/Robot/" + environment_relative)
            assert environment
            assert all(not p.HasAPI(UsdPhysics.RigidBodyAPI) for p in Usd.PrimRange(environment))
            world_pose = UsdGeom.XformCache().GetLocalToWorldTransform(environment)
            position = list(world_pose.ExtractTranslation())
            result["static_environment_positions"].append(position)
            expected_position = env.unwrapped.scene.env_origins[i].cpu() + torch.tensor(cell["environment_position"])
            torch.testing.assert_close(torch.tensor(position), expected_position, atol=2e-6, rtol=0)
            expected = {path + "/Robot/" + relative for relative in cell["guide_colliders"]}
            assert expected.issubset({str(t) for t in targets}), targets
            result["guide_filters"].append([str(t) for t in targets])
    for step in range(args.steps):
        actions = torch.zeros(env.action_space.shape, device=args.device)
        if args.vary_actions:
            actions[:] = 0.1 * torch.sin(torch.arange(actions.shape[-1], device=args.device) + step * 0.03)
        obs, reward, _, _, _ = env.step(actions)
        finite(obs)
        finite(reward)
        finite(robot.data.joint_pos.torch)
        finite(robot.data.joint_vel.torch)
    if robot.is_fixed_base:
        # The simulated base must stay at its configured place inside each environment.
        base = robot.data.body_pos_w.torch[:, 0] - env.unwrapped.scene.env_origins
        expected = torch.tensor(cfg.scene.robot.init_state.pos, device=base.device).expand_as(base)
        result["base_position_error_m"] = (base - expected).abs().max().item()
        assert result["base_position_error_m"] < 1e-4, (robot.body_names[0], base.tolist())
    if "openarm_cell_lifter_joint" in robot.joint_names:
        lift = robot.joint_names.index("openarm_cell_lifter_joint")
        result["lifter_positions_m"] = robot.data.joint_pos.torch[:, lift].tolist()
        # A pure position PD must support the moving weight through position error.
        # At the lower stop the joint limit supplies the missing support force.
        lift_cfg = cfg.scene.robot.actuators["lifter"]
        assert not hasattr(lift_cfg, "gravity_force")
        target = robot.data.joint_pos_target.torch[:, lift].to(robot.device)
        torch.testing.assert_close(target, torch.full_like(target, args.lifter_height), atol=1e-6, rtol=0)
        weight = cell["gravity_force_N"]  # weight metadata, not a control input
        expected = (target - weight / robot.data.joint_stiffness.torch[:, lift]).clamp(
            min=robot.data.joint_pos_limits.torch[:, lift, 0], max=robot.data.joint_pos_limits.torch[:, lift, 1])
        result["lifter_gravity_compensation"] = False
        result["lifter_targets_m"] = target.tolist()
        result["lifter_expected_equilibrium_m"] = expected.tolist()
        result["lifter_target_error_m"] = (robot.data.joint_pos.torch[:, lift] - target).abs().tolist()
        result["lifter_equilibrium_error_m"] = (robot.data.joint_pos.torch[:, lift] - expected).abs().tolist()
        assert max(result["lifter_equilibrium_error_m"]) < 0.003
    if args.check_frames:
        from check_v2_frames import check_frames

        result["tcp_fk"] = check_frames(env.unwrapped)
    env.reset()
    env.step(torch.zeros(env.action_space.shape, device=args.device))
    if args.check_frames:
        result["tcp_fk_after_reset"] = check_frames(env.unwrapped)
    result.update(state="passed", steps=args.steps, final_reward=reward.tolist())
except BaseException as exc:
    result.update(state="failed", error=repr(exc), traceback=traceback.format_exc())
    traceback.print_exc()
finally:
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result), flush=True)
    if env is not None:
        env.close()
    runtime.close()

if result["state"] != "passed":
    raise SystemExit(1)
