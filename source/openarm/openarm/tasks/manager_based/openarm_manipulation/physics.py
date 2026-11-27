"""Physics choices shared by the OpenArm manager-based tasks."""
from isaaclab.utils import configclass
from isaaclab_newton.physics import MJWarpSolverCfg, NewtonCfg
from isaaclab_physx.physics import PhysxCfg
from isaaclab_tasks.utils import PresetCfg


@configclass
class OpenArmPhysicsCfg(PresetCfg):
    isaacsim_physx: PhysxCfg = PhysxCfg()
    # Integrator, friction cone and impratio of the asset's MuJoCo configuration. The default explicit
    # integrator lets the lightly loaded V2 wrist drives oscillate at steps above about 4 ms.
    newton_mjwarp: NewtonCfg = NewtonCfg(
        solver_cfg=MJWarpSolverCfg(integrator="implicitfast", cone="elliptic", impratio=10.0)
    )
    default: PhysxCfg = isaacsim_physx
