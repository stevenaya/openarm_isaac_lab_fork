"""Scene, actions and events shared by the V2 two-arm tabletop tasks."""

import isaaclab.sim as sim_utils
from isaaclab.assets import ArticulationCfg, AssetBaseCfg, RigidObjectCfg
from isaaclab.envs import mdp
from isaaclab.managers import CurriculumTermCfg as CurrTerm
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import FrameTransformerCfg, OffsetCfg
from isaaclab.utils import configclass
from isaaclab_physx.physics import PhysxCfg

from ..assets.openarm_v2_bimanual import FINGER_OPEN, OPEN_ARM_V2_BIMANUAL_CFG, TCP_OFFSET, TCP_ROT
from ..assets.openarm_v2_cell import OPEN_ARM_V2_CELL_CFG, cell_view_cfg
from ..physics import OpenArmPhysicsCfg
from .reach.mdp.joint_actions import GravityCompensatedJointPositionActionCfg

# Tabletop height above the pedestal origin, the same as in the Cell.
TABLE_TOP = 0.36
SIDES = ("left", "right")

# Both hands are held close to the chest and well above the table, with open grippers pointing
# forward and nearly level. The elbows are fully bent, which leaves the space above the table free.
# The right arm mirrors the left one, so joints 1 and 6 change sign.
CHEST_POSE = {
    "openarm_left_joint1": 0.15,
    "openarm_right_joint1": -0.15,
    "openarm_left_joint4": 2.30,
    "openarm_right_joint4": 2.30,
    "openarm_left_joint6": -0.65,
    "openarm_right_joint6": 0.65,
    "openarm_left_finger_joint.*": FINGER_OPEN["left"],
    "openarm_right_finger_joint.*": FINGER_OPEN["right"],
}
ROBOT_CFG = OPEN_ARM_V2_BIMANUAL_CFG.copy()
ROBOT_CFG.prim_path = "{ENV_REGEX_NS}/Robot"
ROBOT_CFG.init_state.joint_pos.update(CHEST_POSE)

# In the Cell the arm bases are 0.185 m in front of the root and the tabletop is 0.0025 m above it.
CELL_ARM_X = 0.185
CELL_TABLE_TOP = 0.0025


@configclass
class TabletopSceneCfg(InteractiveSceneCfg):
    """The pedestal robot in front of a table. Tasks add the object."""

    robot: ArticulationCfg = ROBOT_CFG
    ee_frame = FrameTransformerCfg(
        prim_path="{ENV_REGEX_NS}/Robot/openarm_body_link0",
        debug_vis=False,
        target_frames=[
            FrameTransformerCfg.FrameCfg(
                prim_path=f"{{ENV_REGEX_NS}}/Robot/openarm_{side}_ee_base_link",
                name=f"{side}_tcp",
                offset=OffsetCfg(pos=TCP_OFFSET, rot=TCP_ROT),
            )
            for side in SIDES
        ],
    )
    object: RigidObjectCfg = None
    table = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/Table",
        # Starts close to the pedestal so that a pushed object stays on the table.
        init_state=AssetBaseCfg.InitialStateCfg(pos=(0.55, 0.0, TABLE_TOP / 2)),
        spawn=sim_utils.CuboidCfg(
            size=(0.9, 1.2, TABLE_TOP),
            collision_props=sim_utils.CollisionPropertiesCfg(),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.55, 0.5, 0.45)),
        ),
    )
    plane = AssetBaseCfg(prim_path="/World/GroundPlane", spawn=sim_utils.GroundPlaneCfg())
    light = AssetBaseCfg(
        prim_path="/World/light",
        spawn=sim_utils.DomeLightCfg(color=(0.75, 0.75, 0.75), intensity=1000.0),
    )


def _arm_action(side):
    return GravityCompensatedJointPositionActionCfg(
        asset_name="robot",
        joint_names=[f"openarm_{side}_joint[1-7]"],
        scale=0.5,
        use_default_offset=True,
    )


def _gripper_action(side):
    joint = f"openarm_{side}_finger_joint1"
    return mdp.BinaryJointPositionActionCfg(
        asset_name="robot",
        joint_names=[joint],
        open_command_expr={joint: FINGER_OPEN[side]},
        close_command_expr={joint: 0.0},
    )


@configclass
class ActionsCfg:
    """Seven joint targets per arm, then one open/close command per gripper."""

    left_arm_action = _arm_action("left")
    right_arm_action = _arm_action("right")
    left_gripper_action = _gripper_action("left")
    right_gripper_action = _gripper_action("right")


@configclass
class EventCfg:
    reset_all = EventTerm(func=mdp.reset_scene_to_default, mode="reset")
    reset_object_position = EventTerm(
        func=mdp.reset_root_state_uniform,
        mode="reset",
        params={"pose_range": {}, "velocity_range": {}, "asset_cfg": SceneEntityCfg("object")},
    )


@configclass
class CurriculumCfg:
    action_rate = CurrTerm(
        func=mdp.modify_reward_weight,
        params={"term_name": "action_rate", "weight": -1e-1, "num_steps": 10000},
    )
    joint_vel = CurrTerm(
        func=mdp.modify_reward_weight,
        params={"term_name": "joint_vel", "weight": -1e-1, "num_steps": 10000},
    )


def configure_simulation(cfg):
    """A 50 Hz policy on a physics step that is steady on both backends."""
    cfg.sim.dt = 0.004
    cfg.decimation = 5
    cfg.sim.render_interval = cfg.decimation
    physx = PhysxCfg(
        bounce_threshold_velocity=0.01,
        gpu_found_lost_aggregate_pairs_capacity=1024 * 1024 * 4,
        gpu_total_aggregate_pairs_capacity=16 * 1024,
        friction_correlation_distance=0.00625,
    )
    cfg.sim.physics = OpenArmPhysicsCfg(isaacsim_physx=physx, default=physx)



def use_cell(cfg):
    """Move a tabletop task into the Cell.

    The Cell tabletop replaces the table and the lifter stays at its initial height. The arms
    sit at the same height above the tabletop as on the pedestal, so positions only shift.
    """
    robot = OPEN_ARM_V2_CELL_CFG.copy()
    robot.prim_path = "{ENV_REGEX_NS}/Robot"
    robot.init_state.joint_pos.update(CHEST_POSE)
    robot.spawn.workstation_collisions = True
    # Shift of the tabletop in the robot root frame and in the world.
    root_z = CELL_TABLE_TOP - TABLE_TOP
    world_z = robot.init_state.pos[2] + root_z

    cfg.scene.robot = robot
    cfg.scene.ee_frame.prim_path = "{ENV_REGEX_NS}/Robot/openarm_cell_base_link"
    cfg.scene.table = None
    cfg.scene.env_spacing = 3.0
    x, y, z = cfg.scene.object.init_state.pos
    cfg.scene.object.init_state.pos = (x + CELL_ARM_X, y, z + world_z)

    ranges = cfg.commands.object_pose.ranges
    ranges.pos_x = tuple(value + CELL_ARM_X for value in ranges.pos_x)
    ranges.pos_z = tuple(value + root_z for value in ranges.pos_z)
    for term in vars(cfg.rewards).values():
        if "minimal_height" in term.params:
            term.params = {**term.params, "minimal_height": term.params["minimal_height"] + world_z}
    dropping = cfg.terminations.object_dropping
    dropping.params = {**dropping.params, "minimum_height": dropping.params["minimum_height"] + world_z}

    # No action drives the lifter, so reset also restores its position target.
    cfg.events.reset_all.params = {"reset_joint_targets": True}
    cfg.sim.default_visualizer_cfg = cell_view_cfg()
