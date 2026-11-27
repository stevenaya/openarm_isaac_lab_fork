from isaaclab.utils import configclass
from .rsl_rl_ppo_cfg import OpenArmReachPPORunnerCfg


@configclass
class OpenArmV2ReachPPORunnerCfg(OpenArmReachPPORunnerCfg):
    experiment_name = "openarm_v2_bi_reach"
    obs_groups = {"actor": ["policy"], "critic": ["policy"]}
