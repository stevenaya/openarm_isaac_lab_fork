"""Preview the V2 articulation using its Isaac Lab configuration."""

import argparse
import json
from pathlib import Path
import sys
import traceback

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--headless", action="store_true")
parser.add_argument("--variant", choices=["bimanual", "cell"], default="bimanual")
parser.add_argument("--height", type=float, default=0.0)
parser.add_argument(
    "--cell-panels", choices=["solid", "transparent", "hidden"], default="solid"
)
parser.add_argument("--sweep", action="store_true")
parser.add_argument("--steps", type=int, default=0)
parser.add_argument("--check-motion", action="store_true")
parser.add_argument("--report", type=Path)
args = parser.parse_args()
repo = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(repo), str(repo / "source/openarm")]
from contextlib import ExitStack
from isaaclab.app import launch_simulation
from isaaclab.sim import SimulationCfg
from isaaclab_physx.physics import PhysxCfg

runtime = ExitStack()
sim_cfg = SimulationCfg(dt=0.001, device="cpu", use_fabric=False, physics=PhysxCfg())
runtime.enter_context(launch_simulation(sim_cfg, {"require_kit": True, "visualizer": [] if args.headless else ["kit"]}))
report = {"state": "starting", "device": "cpu", "phases": []}
try:
    import torch
    import numpy as np
    import isaaclab.sim as sim_utils
    from isaaclab.assets import Articulation
    from openarm.tasks.manager_based.openarm_manipulation.assets.openarm_v2_bimanual import (
        OPEN_ARM_V2_BIMANUAL_CFG,
    )

    sim = sim_utils.SimulationContext(sim_cfg)
    sim.set_camera_view((1.6, -1.6, 1.4), (0.0, 0.0, 0.7))
    sim_utils.DomeLightCfg(intensity=2000.0).func(
        "/World/Light", sim_utils.DomeLightCfg(intensity=2000.0)
    )
    cfg = OPEN_ARM_V2_BIMANUAL_CFG
    if args.variant == "cell":
        from openarm.tasks.manager_based.openarm_manipulation.assets.openarm_v2_cell import (
            OPEN_ARM_V2_CELL_CFG,
        )

        from openarm.tasks.manager_based.openarm_manipulation.assets.cell_appearance import (
            set_cell_panel_mode,
        )
        import omni.usd
        import carb

        settings = carb.settings.get_settings()
        settings.set_bool("/rtx/translucency/enabled", True)
        settings.set_bool("/rtx/raytracing/fractionalCutoutOpacity", True)
        settings.set_bool("/rtx/pathtracing/fractionalCutoutOpacity", True)

        cell_stage = omni.usd.get_context().get_stage()
        from openarm.tasks.manager_based.openarm_manipulation.asset_paths import cell_structure
        cfg = OPEN_ARM_V2_CELL_CFG.copy()
        cell = cell_structure(cfg.spawn.usd_path)
        if not 0 <= args.height <= 0.3:
            raise ValueError("Height must be in [0, 0.3] m")
        cfg.init_state.joint_pos["openarm_cell_lifter_joint"] = args.height
        sim.set_camera_view((2.3, -2.3, 2.0), (0.45, 0.0, 1.3))
    robot = Articulation(cfg.replace(prim_path="/World/Robot"))
    if args.variant == "cell":
        set_cell_panel_mode(cell_stage, "/World/Robot", args.cell_panels)
    sim.reset()
    home = robot.data.default_joint_pos.torch.clone()
    robot.write_joint_state_to_sim(home, torch.zeros_like(home))
    robot.reset()
    models = {}
    if not args.headless:
        import omni.ui as ui

        window = ui.Window("OpenArm V2", width=650, height=420)
        with window.frame:
            with ui.VStack():
                with ui.HStack():
                    for side in ["left", "right"]:
                        with ui.VStack():
                            ui.Label(side.title())
                            for suffix in [
                                *[f"joint{i}" for i in range(1, 8)],
                                "finger_joint1",
                            ]:
                                name = f"openarm_{side}_{suffix}"
                                index = robot.joint_names.index(name)
                                limits = (
                                    robot.data.soft_joint_pos_limits[0, index]
                                    .cpu()
                                    .numpy()
                                )
                                model = ui.SimpleFloatModel(
                                    float(np.rad2deg(home[0, index].item()))
                                )
                                models[index] = model
                                with ui.HStack():
                                    ui.Label(suffix, width=95)
                                    ui.FloatSlider(
                                        model,
                                        min=float(np.rad2deg(limits[0])),
                                        max=float(np.rad2deg(limits[1])),
                                    )

                def set_pose(pose):
                    for index, model in models.items():
                        model.set_value(
                            float(pose[0, index].item())
                            if robot.joint_names[index] == "openarm_cell_lifter_joint"
                            else float(np.rad2deg(pose[0, index].item()))
                        )

                with ui.HStack():
                    ui.Button("Home", clicked_fn=lambda: set_pose(home))
                    ui.Button(
                        "Zero", clicked_fn=lambda: set_pose(torch.zeros_like(home))
                    )
    if args.variant == "cell" and not args.headless:
        lift_window = ui.Window("Cell", width=450, height=150)
        lift_index = robot.joint_names.index("openarm_cell_lifter_joint")
        with lift_window.frame:
            with ui.VStack(spacing=8):
                ui.Label("Lifter height (m)")
                lift_model = ui.SimpleFloatModel(args.height)
                models[lift_index] = lift_model
                ui.FloatSlider(model=lift_model, min=0.0, max=0.3)
                with ui.HStack(spacing=6):
                    for mode in ["solid", "transparent", "hidden"]:
                        ui.Button(
                            mode.title(),
                            clicked_fn=lambda mode=mode: set_cell_panel_mode(
                                cell_stage, "/World/Robot", mode
                            ),
                        )
    phases = [("home", home.clone())]
    if args.sweep:
        assert args.variant == "cell"
        for height in [0.15, 0.30, 0.0]:
            target = home.clone()
            target[0, robot.joint_names.index("openarm_cell_lifter_joint")] = height
            phases.append((f"lifter_{height}", target))
    if args.check_motion:
        for label in ["open", "close", "shoulders", "home"]:
            target = home.clone()
            for i, name in enumerate(robot.joint_names):
                if "finger_joint" in name:
                    target[0, i] = (
                        (0.785398 if "left" in name else -0.785398)
                        if label == "open"
                        else 0.0
                    )
                if (
                    label == "shoulders"
                    and name.endswith("joint2")
                    and "finger" not in name
                ):
                    target[0, i] = -0.25 if "left" in name else 0.25
            phases.append((label, target))
    report["stiffness"] = robot.data.joint_stiffness.torch.tolist()
    report["damping"] = robot.data.joint_damping.torch.tolist()
    report["max_velocity"] = robot.data.joint_vel_limits.torch.tolist()
    report["max_force"] = robot.data.joint_effort_limits.torch.tolist()
    report.update(
        body_names=robot.body_names,
        joint_names=robot.joint_names,
        mass_kg=robot.data.body_mass.torch[0].sum().item(),
    )
    for label, target in phases:
        count = (
            4000
            if args.sweep
            else 1000
            if args.check_motion
            else args.steps or (1000 if args.headless else 0)
        )
        step = 0
        max_mimic = 0.0
        while sim.is_running() and (not count or step < count):
            for index, model in models.items():
                target[0, index] = (
                    model.get_value_as_float()
                    if robot.joint_names[index] == "openarm_cell_lifter_joint"
                    else np.deg2rad(model.get_value_as_float())
                )
            robot.set_joint_position_target(target)
            robot.write_data_to_sim()
            sim.step(render=not args.headless)
            robot.update(sim.get_physics_dt())
            assert (
                torch.isfinite(robot.data.joint_pos.torch).all()
                and torch.isfinite(robot.data.joint_vel.torch).all()
            )
            for side in ["left", "right"]:
                i = robot.joint_names.index(f"openarm_{side}_finger_joint1")
                j = robot.joint_names.index(f"openarm_{side}_finger_joint2")
                max_mimic = max(
                    max_mimic,
                    abs(
                        (robot.data.joint_pos.torch[0, i] - robot.data.joint_pos.torch[0, j]).item()
                    ),
                )
            step += 1
        error = (robot.data.joint_pos.torch - target).abs().max().item()
        report["phases"].append(
            {
                "phase": label,
                "steps": step,
                "max_mimic_error_rad": max_mimic,
                "target_error_rad": error,
                "positions": dict(
                    zip(robot.joint_names, robot.data.joint_pos.torch[0].tolist())
                ),
            }
        )
        assert max_mimic < 0.005, report["phases"][-1]
        if args.check_motion:
            assert error < 0.1, report["phases"][-1]
        if args.variant == "cell":
            index = robot.joint_names.index("openarm_cell_lifter_joint")
            error_lift = abs((robot.data.joint_pos.torch[0, index] - target[0, index]).item())
            report["phases"][-1]["lifter_error_m"] = error_lift
            report["phases"][-1]["lifter_gravity_compensation"] = False
            if args.sweep:
                weight = cell["gravity_force_N"]
                kp = robot.data.joint_stiffness.torch[0, index].item()
                lo, hi = robot.data.joint_pos_limits.torch[0, index].tolist()
                expected = min(hi, max(lo, target[0, index].item() - weight / kp))
                equilibrium_error = abs(robot.data.joint_pos.torch[0, index].item() - expected)
                report["phases"][-1]["lifter_expected_equilibrium_m"] = expected
                report["phases"][-1]["lifter_equilibrium_error_m"] = equilibrium_error
                assert equilibrium_error < 0.003, report["phases"][-1]
            poses = {
                name: robot.data.body_pos_w.torch[0, robot.body_names.index(name)].tolist()
                for name in [
                    "openarm_cell_lifter_link",
                    "openarm_left_base_link",
                    "openarm_right_base_link",
                ]
            }
            report["phases"][-1]["mounts_m"] = poses
            np.testing.assert_allclose(
                (
                    np.array(poses["openarm_left_base_link"])
                    + np.array(poses["openarm_right_base_link"])
                )
                / 2,
                poses["openarm_cell_lifter_link"],
                atol=1e-5,
            )
    report["state"] = "passed"
except BaseException as exc:
    report.update(state="failed", error=repr(exc), traceback=traceback.format_exc())
    traceback.print_exc()
finally:
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report), flush=True)
    runtime.close()
