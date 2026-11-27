"""V2 drawer opening with the left arm of the pedestal robot."""

import math

from isaaclab.managers import SceneEntityCfg
from isaaclab.sensors import FrameTransformerCfg, OffsetCfg
from isaaclab.utils import configclass

from .. import mdp
from ..cabinet_env_cfg import FRAME_MARKER_SMALL_CFG
from .joint_pos_env_cfg import OpenArmCabinetEnvCfg
from openarm.tasks.manager_based.openarm_manipulation.assets.openarm_v2_bimanual import (
    FINGER_OPEN,
    OPEN_ARM_V2_BIMANUAL_CFG,
    TCP_OFFSET,
    TCP_ROT,
)
from openarm.tasks.manager_based.openarm_manipulation.bimanual.reach.mdp.joint_actions import (
    GravityCompensatedJointPositionActionCfg,
)

# The left arm works; the right arm hangs beside the pedestal.
ARM_JOINTS = "openarm_left_joint[1-7]"
FINGER_JOINTS = "openarm_left_finger_joint.*"
FINGER_DRIVE_JOINT = "openarm_left_finger_joint1"
EE_BODY = "openarm_left_ee_base_link"
# Distance from the gripper centerline to an open fingertip.
OPEN_FINGERTIP_OFFSET = 0.08


@configclass
class OpenArmV2CabinetEnvCfg(OpenArmCabinetEnvCfg):
    def __post_init__(self):
        super().__post_init__()

        self.scene.robot = OPEN_ARM_V2_BIMANUAL_CFG.copy()
        self.scene.robot.prim_path = "{ENV_REGEX_NS}/Robot"
        # Face the drawer with the fingers above and below the handle.
        self.scene.robot.init_state.joint_pos.update(
            {
                "openarm_left_joint5": -math.pi / 2,
                FINGER_JOINTS: FINGER_OPEN["left"],
                "openarm_right_joint4": 0.0,
            }
        )
        # Put the handle in front of the left shoulder.
        self.scene.cabinet.init_state.pos = (0.7, 0.15, 0.3)

        # Keep the 60 Hz policy rate of the V1 task; Newton needs the smaller physics step for the V2 wrist drives.
        self.sim.dt = 1 / 240
        self.decimation = 4
        self.sim.render_interval = self.decimation

        self.actions.arm_action = GravityCompensatedJointPositionActionCfg(
            asset_name="robot",
            joint_names=[ARM_JOINTS],
            scale=1.0,
            use_default_offset=True,
        )
        self.actions.gripper_action = mdp.BinaryJointPositionActionCfg(
            asset_name="robot",
            joint_names=[FINGER_DRIVE_JOINT],
            open_command_expr={FINGER_DRIVE_JOINT: FINGER_OPEN["left"]},
            close_command_expr={FINGER_DRIVE_JOINT: 0.0},
        )

        for term in [self.observations.policy.joint_pos, self.observations.policy.joint_vel]:
            term.params["asset_cfg"] = SceneEntityCfg("robot", joint_names=[ARM_JOINTS, FINGER_JOINTS])
        self.events.reset_robot_joints.params["asset_cfg"] = SceneEntityCfg("robot", joint_names=[ARM_JOINTS])
        # No action drives the right arm, so reset also restores its position targets.
        self.events.reset_all.params = {"reset_joint_targets": True}

        # FrameTransformer lists targets in body order, so the upper finger of the start pose has
        # to be ee_link1 for the rewards that read it as the first fingertip.
        self.scene.ee_frame = FrameTransformerCfg(
            prim_path="{ENV_REGEX_NS}/Robot/openarm_body_link0",
            visualizer_cfg=FRAME_MARKER_SMALL_CFG.replace(prim_path="/Visuals/EndEffectorFrameTransformer"),
            debug_vis=False,
            target_frames=[
                FrameTransformerCfg.FrameCfg(
                    prim_path="{ENV_REGEX_NS}/Robot/" + EE_BODY,
                    name="ee_tcp",
                    offset=OffsetCfg(pos=TCP_OFFSET, rot=TCP_ROT),
                ),
                FrameTransformerCfg.FrameCfg(
                    prim_path="{ENV_REGEX_NS}/Robot/openarm_left_ee_link1",
                    name="tool_leftfinger",
                    offset=OffsetCfg(pos=(0.0, 0.018, -0.085)),
                ),
                FrameTransformerCfg.FrameCfg(
                    prim_path="{ENV_REGEX_NS}/Robot/openarm_left_ee_link2",
                    name="tool_rightfinger",
                    offset=OffsetCfg(pos=(0.0, -0.018, -0.085)),
                ),
            ],
        )

        # The V1 alignment term expects the axes of the V1 hand frame.
        self.rewards.align_ee_handle.func = mdp.align_grasp_frame_handle
        self.rewards.approach_gripper_handle.params["offset"] = OPEN_FINGERTIP_OFFSET
        self.rewards.grasp_handle.params["open_joint_pos"] = FINGER_OPEN["left"]
        self.rewards.grasp_handle.params["asset_cfg"].joint_names = [FINGER_JOINTS]
        # The finger joints are angles here, so scale the term back to the range it has with the V1 gripper.
        self.rewards.grasp_handle.weight *= 0.044 / FINGER_OPEN["left"]


@configclass
class OpenArmV2CabinetEnvCfg_PLAY(OpenArmV2CabinetEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 50
        self.scene.env_spacing = 2.5
        self.observations.policy.enable_corruption = False
