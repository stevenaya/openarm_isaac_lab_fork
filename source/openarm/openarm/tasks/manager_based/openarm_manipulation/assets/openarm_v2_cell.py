"""Cell static enclosure and a fixed-root lifter with shared V2 arms."""

from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.sim import UsdFileCfg
from isaaclab.sim.utils import clone
from isaaclab.utils import configclass

from .openarm_v2_bimanual import OPEN_ARM_V2_BIMANUAL_CFG
from ..asset_paths import asset_usd_path, spawn_usd_at_articulation_root


LIFTER_JOINT_NAME = "openarm_cell_lifter_joint"
LIFTER_BODY_NAME = "openarm_cell_lifter_link"


@configclass
class CellUsdCfg(UsdFileCfg):
    """Collision override for static Cell shapes. None inherits the USD variant."""
    func = clone(spawn_usd_at_articulation_root)
    workstation_collisions: bool | None = None


OPEN_ARM_V2_CELL_CFG = OPEN_ARM_V2_BIMANUAL_CFG.copy()
OPEN_ARM_V2_CELL_CFG.spawn = CellUsdCfg(usd_path=asset_usd_path("v2_cell"))
OPEN_ARM_V2_CELL_CFG.init_state.pos = (0.0, 0.0, 1.0075)
OPEN_ARM_V2_CELL_CFG.init_state.joint_pos[LIFTER_JOINT_NAME] = 0.0
OPEN_ARM_V2_CELL_CFG.actuators["lifter"] = ImplicitActuatorCfg(
    joint_names_expr=[LIFTER_JOINT_NAME],
    stiffness=None,
    damping=None,
)
