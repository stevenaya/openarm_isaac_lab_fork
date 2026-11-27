"""V2 Reach on the Cell carriage, with a held but movable lifter."""

import torch
from isaaclab.managers import EventTermCfg, SceneEntityCfg
from isaaclab.utils import configclass
from isaaclab.visualizers import VisualizerCfg
from .v2_joint_pos_env_cfg import OpenArmV2ReachEnvCfg, tcp_sensor_cfg
from openarm.tasks.manager_based.openarm_manipulation.assets.openarm_v2_cell import (
    OPEN_ARM_V2_CELL_CFG,
    LIFTER_BODY_NAME,
    LIFTER_JOINT_NAME,
)


def reset_held_joints(env, env_ids, asset_cfg):
    robot = env.scene[asset_cfg.name]
    if env_ids is None:
        env_ids = slice(None)
    positions = robot.data.default_joint_pos.torch[env_ids][:, asset_cfg.joint_ids]
    robot.write_joint_state_to_sim(
        positions,
        torch.zeros_like(positions),
        joint_ids=asset_cfg.joint_ids,
        env_ids=env_ids,
    )
    robot.set_joint_position_target(
        positions, joint_ids=asset_cfg.joint_ids, env_ids=env_ids
    )


@configclass
class OpenArmV2CellReachEnvCfg(OpenArmV2ReachEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene.robot = OPEN_ARM_V2_CELL_CFG.replace(
            prim_path="{ENV_REGEX_NS}/Robot"
        )
        self.scene.robot.spawn.workstation_collisions = True
        self.scene.env_spacing = 3.0
        self.scene.ee_frame = tcp_sensor_cfg("openarm_cell_base_link")
        self.sim.default_visualizer_cfg = VisualizerCfg(eye=(2.3, -2.3, 2.0), lookat=(0.45, 0.0, 1.3))
        for side in ["left", "right"]:
            command = getattr(self.commands, side + "_ee_pose")
            command.origin_body_name = LIFTER_BODY_NAME
            command.origin_offset = (0.0, 0.0, 0.0)
        self.events.reset_robot_joints.params["asset_cfg"] = SceneEntityCfg(
            "robot", joint_names=["openarm_.*_joint[1-7]"]
        )
        self.events.reset_robot_joints.params["position_range"] = (0.95, 1.05)
        self.events.reset_held_joints = EventTermCfg(
            func=reset_held_joints,
            mode="reset",
            params={
                "asset_cfg": SceneEntityCfg(
                    "robot",
                    joint_names=["openarm_.*_finger_joint[12]", LIFTER_JOINT_NAME],
                )
            },
        )


@configclass
class OpenArmV2CellReachEnvCfg_PLAY(OpenArmV2CellReachEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 4
        self.observations.policy.enable_corruption = False
