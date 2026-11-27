"""Cell static enclosure and a fixed-root lifter with shared V2 arms."""

from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.sim import UsdFileCfg
from isaaclab.sim.utils import clone
from isaaclab.utils import configclass
from isaaclab.visualizers import VisualizerCfg

from .openarm_v2_bimanual import OPEN_ARM_V2_BIMANUAL_CFG
from ..asset_paths import asset_usd_path, spawn_usd_at_articulation_root


LIFTER_JOINT_NAME = "openarm_cell_lifter_joint"
LIFTER_BODY_NAME = "openarm_cell_lifter_link"


@configclass
class CellUsdCfg(UsdFileCfg):
    """Collision override for static Cell shapes. None inherits the USD variant."""
    func = clone(spawn_usd_at_articulation_root)
    workstation_collisions: bool | None = None
    hide_walls_from_camera: bool = False
    """Hide the front and side walls from cameras. They still block light, so the lighting inside is unchanged."""


OPEN_ARM_V2_CELL_CFG = OPEN_ARM_V2_BIMANUAL_CFG.copy()
OPEN_ARM_V2_CELL_CFG.spawn = CellUsdCfg(usd_path=asset_usd_path("v2_cell"))
OPEN_ARM_V2_CELL_CFG.init_state.pos = (0.0, 0.0, 1.0075)
OPEN_ARM_V2_CELL_CFG.init_state.joint_pos[LIFTER_JOINT_NAME] = 0.0
OPEN_ARM_V2_CELL_CFG.actuators["lifter"] = ImplicitActuatorCfg(
    joint_names_expr=[LIFTER_JOINT_NAME],
    stiffness=None,
    damping=None,
)


def cell_view_cfg(front=False):
    """Viewer camera looking into the Cell.

    The default looks in through the open rear side, over the left shoulder. The front view
    needs ``hide_walls_from_camera`` and looks between the two front posts, from the right-arm side.
    """
    eye, lookat = ((2.1, -0.5, 1.75), (0.35, 0.0, 1.2)) if front else ((-1.1, 0.7, 1.9), (0.4, 0.0, 1.2))
    try:
        from isaaclab_visualizers.kit import KitVisualizerCfg
    except ImportError:
        return VisualizerCfg(eye=eye, lookat=lookat)
    # The camera has to stay with one Cell: with several environments, none of them is at the world origin.
    return KitVisualizerCfg(eye=eye, lookat=lookat, origin_type="env")
