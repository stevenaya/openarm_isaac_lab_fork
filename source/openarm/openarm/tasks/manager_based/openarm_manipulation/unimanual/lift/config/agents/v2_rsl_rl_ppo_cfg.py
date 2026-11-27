from isaaclab.utils import configclass
from .rsl_rl_ppo_cfg import OpenArmLiftCubePPORunnerCfg


@configclass
class OpenArmV2LiftCubePPORunnerCfg(OpenArmLiftCubePPORunnerCfg):
    experiment_name = "openarm_v2_bi_lift"


@configclass
class OpenArmV2CellLiftCubePPORunnerCfg(OpenArmLiftCubePPORunnerCfg):
    experiment_name = "openarm_v2_cell_lift"
