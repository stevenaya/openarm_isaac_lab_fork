"""Bimanual V2 Reach with targets expressed in the arm mounting frame."""

import math
from isaaclab.sensors import FrameTransformerCfg, OffsetCfg
from isaaclab.utils import configclass
from .joint_pos_env_cfg import OpenArmReachEnvCfg
from ..mdp.joint_actions import GravityCompensatedJointPositionActionCfg
from ..mdp.tcp_commands import (
    TcpPoseCommandCfg,
    tcp_position_error,
    tcp_position_error_tanh,
    tcp_orientation_error,
)
from openarm.tasks.manager_based.openarm_manipulation.assets.openarm_v2_bimanual import (
    OPEN_ARM_V2_BIMANUAL_CFG,
)


def tcp_sensor_cfg(root_body="openarm_body_link0"):
    return FrameTransformerCfg(
        prim_path="{ENV_REGEX_NS}/Robot/" + root_body,
        target_frames=[
            FrameTransformerCfg.FrameCfg(
                prim_path=f"{{ENV_REGEX_NS}}/Robot/openarm_{side}_ee_base_link",
                name=side + "_ee_tcp",
                offset=OffsetCfg(
                    pos=(-0.00143, 0.0, -0.138),
                    rot=(0.0, math.sqrt(0.5), 0.0, math.sqrt(0.5)),
                ),
            )
            for side in ["left", "right"]
        ],
    )


@configclass
class OpenArmV2ReachEnvCfg(OpenArmReachEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene.robot = OPEN_ARM_V2_BIMANUAL_CFG.replace(
            prim_path="{ENV_REGEX_NS}/Robot"
        )
        self.scene.ee_frame = tcp_sensor_cfg()
        self.sim.dt = 0.005
        self.decimation = 4
        self.sim.render_interval = self.decimation
        for index, side in enumerate(["left", "right"]):
            action_params = getattr(self.actions, side + "_arm_action").to_dict()
            action_params.pop("class_type")
            setattr(
                self.actions,
                side + "_arm_action",
                GravityCompensatedJointPositionActionCfg(**action_params),
            )
            cfg = TcpPoseCommandCfg(
                asset_name="robot",
                body_name=f"openarm_{side}_ee_base_link",
                tcp_index=index,
                resampling_time_range=(4.0, 4.0),
                debug_vis=True,
                ranges=TcpPoseCommandCfg.Ranges(
                    pos_x=(0.25, 0.45),
                    pos_y=(0.08, 0.25) if side == "left" else (-0.25, -0.08),
                    pos_z=(-0.27, -0.15),
                    roll=(-0.2, 0.2),
                    pitch=(-0.2, 0.2),
                    yaw=(-0.2, 0.2),
                ),
            )
            cfg.goal_pose_visualizer_cfg.prim_path = f"/Visuals/{side}/goal"
            cfg.current_pose_visualizer_cfg.prim_path = f"/Visuals/{side}/tcp"
            setattr(self.commands, side + "_ee_pose", cfg)
            for suffix, func, extra in [
                ("position_tracking", tcp_position_error, {}),
                (
                    "position_tracking_fine_grained",
                    tcp_position_error_tanh,
                    {"std": 0.1},
                ),
                ("orientation_tracking", tcp_orientation_error, {}),
            ]:
                reward = getattr(self.rewards, side + "_end_effector_" + suffix)
                reward.func = func
                reward.params = {"command_name": side + "_ee_pose", **extra}


@configclass
class OpenArmV2ReachEnvCfg_PLAY(OpenArmV2ReachEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 16
        self.observations.policy.enable_corruption = False
