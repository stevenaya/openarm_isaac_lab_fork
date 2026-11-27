from isaaclab.utils import configclass
from .v2_rsl_rl_ppo_cfg import OpenArmV2ReachPPORunnerCfg


@configclass
class OpenArmV2CellReachPPORunnerCfg(OpenArmV2ReachPPORunnerCfg):
    experiment_name = "openarm_v2_cell_reach"
