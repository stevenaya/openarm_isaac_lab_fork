"""V2 cube lifting with the left arm, on the pedestal robot and in the Cell."""

import isaaclab.sim as sim_utils
from isaaclab.assets import AssetBaseCfg
from isaaclab.managers import SceneEntityCfg
from isaaclab.sensors import FrameTransformerCfg, OffsetCfg
from isaaclab.utils import configclass
from isaaclab.visualizers import VisualizerCfg

from .. import mdp
from .joint_pos_env_cfg import OpenArmCubeLiftEnvCfg
from openarm.tasks.manager_based.openarm_manipulation.assets.openarm_v2_bimanual import (
    FINGER_OPEN,
    OPEN_ARM_V2_BIMANUAL_CFG,
    TCP_OFFSET,
    TCP_ROT,
)
from openarm.tasks.manager_based.openarm_manipulation.assets.openarm_v2_cell import (
    OPEN_ARM_V2_CELL_CFG,
    cell_view_cfg,
)
from openarm.tasks.manager_based.openarm_manipulation.bimanual.reach.mdp.joint_actions import (
    GravityCompensatedJointPositionActionCfg,
)

# The left arm works; the right arm holds its initial pose.
ARM_JOINTS = "openarm_left_joint[1-7]"
FINGER_JOINTS = "openarm_left_finger_joint.*"
FINGER_DRIVE_JOINT = "openarm_left_finger_joint1"
EE_BODY = "openarm_left_ee_base_link"
# Hover above the cube with the gripper pointing forward and about 20 degrees down, clear of the wrist limit.
READY_POSE = {"openarm_left_joint1": -0.26, "openarm_left_joint6": -0.6}
CUBE_HALF_SIZE = 0.024


def use_v2_left_arm(cfg, robot_cfg, root_body, arm_x, table_top):
    """Replace the V1 arm of a lift configuration with the left arm of a V2 robot.

    ``arm_x`` is the X position of the arm bases and ``table_top`` the tabletop height,
    both in the robot root frame.
    """
    table_top_w = robot_cfg.init_state.pos[2] + table_top

    cfg.scene.robot = robot_cfg.copy()
    cfg.scene.robot.prim_path = "{ENV_REGEX_NS}/Robot"
    cfg.scene.robot.init_state.joint_pos.update(READY_POSE)
    cfg.scene.robot.init_state.joint_pos[FINGER_JOINTS] = FINGER_OPEN["left"]
    cfg.scene.ee_frame = FrameTransformerCfg(
        prim_path="{ENV_REGEX_NS}/Robot/" + root_body,
        debug_vis=False,
        target_frames=[
            FrameTransformerCfg.FrameCfg(
                prim_path="{ENV_REGEX_NS}/Robot/" + EE_BODY,
                name="end_effector",
                offset=OffsetCfg(pos=TCP_OFFSET, rot=TCP_ROT),
            ),
        ],
    )

    # No action drives the right arm or the lifter, so reset also restores their position targets.
    cfg.events.reset_all.params = {"reset_joint_targets": True}

    cfg.scene.object.init_state.pos = (arm_x + 0.36, 0.15, table_top_w + CUBE_HALF_SIZE + 0.006)
    cfg.events.reset_object_position.params["pose_range"] = {
        "x": (-0.06, 0.06),
        "y": (-0.10, 0.10),
        "z": (0.0, 0.0),
    }

    # Keep the 50 Hz policy rate of the V1 task with a physics step that is steady on both backends.
    cfg.sim.dt = 0.004
    cfg.decimation = 5
    cfg.sim.render_interval = cfg.decimation

    cfg.actions.arm_action = GravityCompensatedJointPositionActionCfg(
        asset_name="robot",
        joint_names=[ARM_JOINTS],
        scale=0.5,
        use_default_offset=True,
    )
    cfg.actions.gripper_action = mdp.BinaryJointPositionActionCfg(
        asset_name="robot",
        joint_names=[FINGER_DRIVE_JOINT],
        open_command_expr={FINGER_DRIVE_JOINT: FINGER_OPEN["left"]},
        close_command_expr={FINGER_DRIVE_JOINT: 0.0},
    )

    for term in [cfg.observations.policy.joint_pos, cfg.observations.policy.joint_vel, cfg.rewards.joint_vel]:
        term.params["asset_cfg"] = SceneEntityCfg("robot", joint_names=[ARM_JOINTS, FINGER_JOINTS])

    # Goals are sampled in the robot root frame, 0.12 m to 0.30 m above the table.
    cfg.commands.object_pose.body_name = EE_BODY
    cfg.commands.object_pose.ranges.pos_x = (arm_x + 0.28, arm_x + 0.42)
    cfg.commands.object_pose.ranges.pos_y = (0.0, 0.3)
    cfg.commands.object_pose.ranges.pos_z = (table_top + 0.12, table_top + 0.30)
    cfg.commands.object_pose.ranges.pitch = (0.0, 0.0)

    # The open V2 gripper can toss the cube, so the cube only counts as lifted while it is between the fingers.
    lifted = {"minimal_height": table_top_w + CUBE_HALF_SIZE + 0.016, "max_ee_distance": 0.06}
    for term in [cfg.rewards.lifting_object, cfg.rewards.object_goal_tracking, cfg.rewards.object_goal_tracking_fine_grained]:
        term.params.update(lifted)
    cfg.terminations.object_dropping.params["minimum_height"] = table_top_w - 0.05


@configclass
class OpenArmV2CubeLiftEnvCfg(OpenArmCubeLiftEnvCfg):
    """The pedestal robot in front of a table at the height of the Cell tabletop."""

    def __post_init__(self):
        super().__post_init__()
        table_top = 0.36
        use_v2_left_arm(self, OPEN_ARM_V2_BIMANUAL_CFG, "openarm_body_link0", arm_x=0.0, table_top=table_top)
        # Park the right arm beside the pedestal, clear of the table.
        self.scene.robot.init_state.joint_pos["openarm_right_joint4"] = 0.0
        self.scene.plane.init_state.pos = (0.0, 0.0, 0.0)
        self.scene.table = AssetBaseCfg(
            prim_path="{ENV_REGEX_NS}/Table",
            # Start close to the pedestal so that a pushed cube stays on the table.
            init_state=AssetBaseCfg.InitialStateCfg(pos=(0.55, 0.0, table_top / 2)),
            spawn=sim_utils.CuboidCfg(
                size=(0.9, 1.2, table_top),
                collision_props=sim_utils.CollisionPropertiesCfg(),
                visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.55, 0.5, 0.45)),
            ),
        )
        self.sim.default_visualizer_cfg = VisualizerCfg(eye=(1.6, 1.4, 1.3), lookat=(0.3, 0.1, 0.45))


@configclass
class OpenArmV2CubeLiftEnvCfg_PLAY(OpenArmV2CubeLiftEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 50
        self.observations.policy.enable_corruption = False


@configclass
class OpenArmV2CellCubeLiftEnvCfg(OpenArmCubeLiftEnvCfg):
    """The Cell with the cube on its own tabletop and the lifter held at its initial height."""

    def __post_init__(self):
        super().__post_init__()
        # The Cell root is at tabletop level; the arm bases are 0.185 m in front of it.
        use_v2_left_arm(self, OPEN_ARM_V2_CELL_CFG, "openarm_cell_base_link", arm_x=0.185, table_top=0.0025)
        self.scene.robot.spawn.workstation_collisions = True
        self.scene.table = None
        self.scene.plane.init_state.pos = (0.0, 0.0, 0.0)
        self.scene.env_spacing = 3.0
        self.sim.default_visualizer_cfg = cell_view_cfg()


@configclass
class OpenArmV2CellCubeLiftEnvCfg_PLAY(OpenArmV2CellCubeLiftEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 16
        self.observations.policy.enable_corruption = False
