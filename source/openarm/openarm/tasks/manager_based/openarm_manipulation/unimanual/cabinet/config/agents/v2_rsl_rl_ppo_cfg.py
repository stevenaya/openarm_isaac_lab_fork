from isaaclab.utils import configclass
from .rsl_rl_ppo_cfg import OpenArmCabinetPPORunnerCfg


@configclass
class OpenArmV2CabinetPPORunnerCfg(OpenArmCabinetPPORunnerCfg):
    experiment_name = "openarm_v2_bi_open_drawer"
