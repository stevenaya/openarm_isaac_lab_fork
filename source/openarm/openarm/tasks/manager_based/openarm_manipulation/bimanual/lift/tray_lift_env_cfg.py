"""Lift a tray by its two handles with both V2 arms and keep it level, on the pedestal robot and in the Cell."""

import isaaclab.sim as sim_utils
from isaaclab.assets import RigidObjectCfg
from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.utils import configclass
from isaaclab.visualizers import VisualizerCfg

from ..v2_tabletop import (
    TABLE_TOP,
    ActionsCfg,
    CurriculumCfg,
    EventCfg,
    TabletopSceneCfg,
    configure_simulation,
    use_cell,
)
from . import mdp
from .mdp.tray import TrayCfg

TRAY = TrayCfg(
    rigid_props=sim_utils.RigidBodyPropertiesCfg(),
    mass_props=sim_utils.MassPropertiesCfg(mass=0.4),
    collision_props=sim_utils.CollisionPropertiesCfg(),
    visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.2, 0.45, 0.7)),
)
# Height of the tray origin when it rests on the table.
TRAY_REST = TABLE_TOP + TRAY.size[2] / 2
# Grasp point of each handle in the tray frame, a little below the top edge of the wall.
HANDLE_OFFSET = (0.0, TRAY.handle_y, TRAY.size[2] / 2 + TRAY.handle_size[2] - 0.02)
# The tray counts as lifted only while it is level and both grippers are at their handles.
LIFTED = dict(minimal_height=TRAY_REST + 0.04, max_tilt=0.35, handle_offset=HANDLE_OFFSET, max_handle_distance=0.06)


@configclass
class TrayLiftSceneCfg(TabletopSceneCfg):
    object = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/Object",
        init_state=RigidObjectCfg.InitialStateCfg(pos=(0.38, 0.0, TRAY_REST + 0.005)),
        spawn=TRAY,
    )


@configclass
class CommandsCfg:
    """Goal position of the tray in the robot root frame."""

    object_pose = mdp.UniformPoseCommandCfg(
        asset_name="robot",
        body_name="openarm_left_ee_base_link",
        resampling_time_range=(5.0, 5.0),
        debug_vis=True,
        ranges=mdp.UniformPoseCommandCfg.Ranges(
            pos_x=(0.32, 0.42),
            pos_y=(-0.08, 0.08),
            pos_z=(TABLE_TOP + 0.15, TABLE_TOP + 0.30),
            roll=(0.0, 0.0),
            pitch=(0.0, 0.0),
            yaw=(0.0, 0.0),
        ),
    )


@configclass
class ObservationsCfg:
    @configclass
    class PolicyCfg(ObsGroup):
        joint_pos = ObsTerm(func=mdp.joint_pos_rel)
        joint_vel = ObsTerm(func=mdp.joint_vel_rel)
        tcp_positions = ObsTerm(func=mdp.tcp_positions_in_robot_root_frame)
        object_position = ObsTerm(func=mdp.object_position_in_robot_root_frame)
        object_orientation = ObsTerm(
            func=mdp.root_quat_w, params={"make_quat_unique": True, "asset_cfg": SceneEntityCfg("object")}
        )
        target_object_position = ObsTerm(func=mdp.generated_commands, params={"command_name": "object_pose"})
        actions = ObsTerm(func=mdp.last_action)

        def __post_init__(self):
            self.enable_corruption = True
            self.concatenate_terms = True

    policy: PolicyCfg = PolicyCfg()


@configclass
class RewardsCfg:
    reaching_handles = RewTerm(
        func=mdp.handle_tcp_distance, params={"std": 0.1, "handle_offset": HANDLE_OFFSET}, weight=2.0
    )
    lifting_object = RewTerm(func=mdp.tray_is_lifted, params=LIFTED, weight=15.0)
    object_goal_tracking = RewTerm(
        func=mdp.tray_goal_distance, params={"std": 0.3, "command_name": "object_pose", **LIFTED}, weight=16.0
    )
    object_goal_tracking_fine_grained = RewTerm(
        func=mdp.tray_goal_distance, params={"std": 0.05, "command_name": "object_pose", **LIFTED}, weight=5.0
    )
    tray_tilt = RewTerm(func=mdp.tray_tilt, weight=-2.0)
    action_rate = RewTerm(func=mdp.action_rate_l2, weight=-1e-4)
    joint_vel = RewTerm(func=mdp.joint_vel_l2, weight=-1e-4)


@configclass
class TerminationsCfg:
    time_out = DoneTerm(func=mdp.time_out, time_out=True)
    object_dropping = DoneTerm(
        func=mdp.root_height_below_minimum,
        params={"minimum_height": TABLE_TOP - 0.05, "asset_cfg": SceneEntityCfg("object")},
    )


@configclass
class TrayLiftEventCfg(EventCfg):
    def __post_init__(self):
        self.reset_object_position.params["pose_range"] = {
            "x": (-0.04, 0.04),
            "y": (-0.04, 0.04),
            "yaw": (-0.2, 0.2),
        }


@configclass
class OpenArmV2TrayLiftEnvCfg(ManagerBasedRLEnvCfg):
    scene: TrayLiftSceneCfg = TrayLiftSceneCfg(num_envs=4096, env_spacing=2.5)
    observations: ObservationsCfg = ObservationsCfg()
    actions: ActionsCfg = ActionsCfg()
    commands: CommandsCfg = CommandsCfg()
    rewards: RewardsCfg = RewardsCfg()
    terminations: TerminationsCfg = TerminationsCfg()
    events: TrayLiftEventCfg = TrayLiftEventCfg()
    curriculum: CurriculumCfg = CurriculumCfg()

    def __post_init__(self):
        self.episode_length_s = 5.0
        configure_simulation(self)
        self.sim.default_visualizer_cfg = VisualizerCfg(eye=(1.6, 1.4, 1.3), lookat=(0.3, 0.0, 0.5))


@configclass
class OpenArmV2TrayLiftEnvCfg_PLAY(OpenArmV2TrayLiftEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 50
        self.observations.policy.enable_corruption = False


@configclass
class OpenArmV2CellTrayLiftEnvCfg(OpenArmV2TrayLiftEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        use_cell(self)


@configclass
class OpenArmV2CellTrayLiftEnvCfg_PLAY(OpenArmV2CellTrayLiftEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 16
        self.observations.policy.enable_corruption = False
