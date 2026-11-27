from isaaclab.utils import configclass

from openarm.tasks.manager_based.openarm_manipulation.unimanual.lift.config.agents.rsl_rl_ppo_cfg import (
    OpenArmLiftCubePPORunnerCfg,
)


@configclass
class OpenArmV2HandoverPPORunnerCfg(OpenArmLiftCubePPORunnerCfg):
    experiment_name = "openarm_v2_bi_handover"
    num_steps_per_env = 48


@configclass
class OpenArmV2CellHandoverPPORunnerCfg(OpenArmV2HandoverPPORunnerCfg):
    experiment_name = "openarm_v2_cell_handover"
