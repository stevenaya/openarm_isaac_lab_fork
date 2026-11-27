from isaaclab.utils import configclass

from openarm.tasks.manager_based.openarm_manipulation.unimanual.lift.config.agents.rsl_rl_ppo_cfg import (
    OpenArmLiftCubePPORunnerCfg,
)


@configclass
class OpenArmV2TrayLiftPPORunnerCfg(OpenArmLiftCubePPORunnerCfg):
    experiment_name = "openarm_v2_bi_tray_lift"


@configclass
class OpenArmV2CellTrayLiftPPORunnerCfg(OpenArmV2TrayLiftPPORunnerCfg):
    experiment_name = "openarm_v2_cell_tray_lift"
