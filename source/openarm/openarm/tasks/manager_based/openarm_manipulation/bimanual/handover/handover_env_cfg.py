"""Hand a cube from the left V2 arm to the right one and lift it to a goal on the right.

The cube starts out of reach of the right arm and the goal is out of reach of the left arm.
The task runs on the pedestal robot and in the Cell.
"""

from isaaclab.assets import RigidObjectCfg
from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.sim.spawners.from_files.from_files_cfg import UsdFileCfg
from isaaclab.utils import configclass
from isaaclab.utils.assets import ISAAC_NUCLEUS_DIR
from isaaclab.visualizers import VisualizerCfg
from isaaclab_physx.sim.schemas import PhysxRigidBodyCfg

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

CUBE_HALF_SIZE = 0.024
# Y coordinate in the robot root frame that the cube has to cross on its way to the right arm.
HANDOVER_Y = 0.0
RECEIVED = dict(minimal_height=TABLE_TOP + CUBE_HALF_SIZE + 0.016, handover_y=HANDOVER_Y, grasp_distance=0.08)


@configclass
class HandoverSceneCfg(TabletopSceneCfg):
    object = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/Object",
        init_state=RigidObjectCfg.InitialStateCfg(pos=(0.34, 0.30, TABLE_TOP + CUBE_HALF_SIZE + 0.006)),
        spawn=UsdFileCfg(
            usd_path=f"{ISAAC_NUCLEUS_DIR}/Props/Blocks/DexCube/dex_cube_instanceable.usd",
            scale=(0.8, 0.8, 0.8),
            rigid_props=PhysxRigidBodyCfg(
                solver_position_iteration_count=16,
                solver_velocity_iteration_count=1,
                max_angular_velocity=1000.0,
                max_linear_velocity=1000.0,
                max_depenetration_velocity=5.0,
                disable_gravity=False,
            ),
        ),
    )


@configclass
class CommandsCfg:
    """Goal position of the cube in the robot root frame, on the right-hand side."""

    object_pose = mdp.UniformPoseCommandCfg(
        asset_name="robot",
        body_name="openarm_right_ee_base_link",
        resampling_time_range=(8.0, 8.0),
        debug_vis=True,
        ranges=mdp.UniformPoseCommandCfg.Ranges(
            pos_x=(0.28, 0.40),
            pos_y=(-0.40, -0.26),
            pos_z=(TABLE_TOP + 0.12, TABLE_TOP + 0.28),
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
        target_object_position = ObsTerm(func=mdp.generated_commands, params={"command_name": "object_pose"})
        actions = ObsTerm(func=mdp.last_action)

        def __post_init__(self):
            self.enable_corruption = True
            self.concatenate_terms = True

    policy: PolicyCfg = PolicyCfg()


@configclass
class RewardsCfg:
    giver_reaching = RewTerm(func=mdp.giver_reaching, params={"std": 0.1, "handover_y": HANDOVER_Y}, weight=1.0)
    object_across_handover_line = RewTerm(
        func=mdp.object_across_handover_line, params={"std": 0.15, "handover_y": HANDOVER_Y}, weight=3.0
    )
    receiver_reaching = RewTerm(func=mdp.receiver_reaching, params={"std": 0.1, "handover_y": HANDOVER_Y}, weight=2.0)
    lifting_object = RewTerm(func=mdp.object_is_received, params=RECEIVED, weight=15.0)
    object_goal_tracking = RewTerm(
        func=mdp.received_object_goal_distance,
        params={"std": 0.3, "command_name": "object_pose", **RECEIVED},
        weight=16.0,
    )
    object_goal_tracking_fine_grained = RewTerm(
        func=mdp.received_object_goal_distance,
        params={"std": 0.05, "command_name": "object_pose", **RECEIVED},
        weight=5.0,
    )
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
class HandoverEventCfg(EventCfg):
    def __post_init__(self):
        self.reset_object_position.params["pose_range"] = {"x": (-0.05, 0.05), "y": (-0.06, 0.06)}


@configclass
class OpenArmV2HandoverEnvCfg(ManagerBasedRLEnvCfg):
    scene: HandoverSceneCfg = HandoverSceneCfg(num_envs=4096, env_spacing=2.5)
    observations: ObservationsCfg = ObservationsCfg()
    actions: ActionsCfg = ActionsCfg()
    commands: CommandsCfg = CommandsCfg()
    rewards: RewardsCfg = RewardsCfg()
    terminations: TerminationsCfg = TerminationsCfg()
    events: HandoverEventCfg = HandoverEventCfg()
    curriculum: CurriculumCfg = CurriculumCfg()

    def __post_init__(self):
        self.episode_length_s = 8.0
        configure_simulation(self)
        self.sim.default_visualizer_cfg = VisualizerCfg(eye=(1.7, 0.0, 1.4), lookat=(0.3, 0.0, 0.5))


@configclass
class OpenArmV2HandoverEnvCfg_PLAY(OpenArmV2HandoverEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 50
        self.observations.policy.enable_corruption = False


@configclass
class OpenArmV2CellHandoverEnvCfg(OpenArmV2HandoverEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        use_cell(self)


@configclass
class OpenArmV2CellHandoverEnvCfg_PLAY(OpenArmV2CellHandoverEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 16
        self.observations.policy.enable_corruption = False
