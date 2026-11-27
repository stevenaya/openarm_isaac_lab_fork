"""Optional gravity feedforward for joint position drives."""

import torch
from isaaclab.envs.mdp.actions import JointPositionAction, JointPositionActionCfg
from isaaclab.utils import configclass


class GravityCompensatedJointPositionAction(JointPositionAction):
    cfg: "GravityCompensatedJointPositionActionCfg"

    def apply_actions(self):
        super().apply_actions()
        if self.cfg.gravity_compensation:
            gravity = self._asset.data.gravity_compensation_forces.torch
            if not self._asset.is_fixed_base:
                gravity = gravity[:, 6:]
            effort = gravity[:, self._joint_ids]
        else:
            effort = torch.zeros_like(self.processed_actions)
        self._asset.actuators.target_command.set_effort_index(value=effort, joint_ids=self._joint_ids)


@configclass
class GravityCompensatedJointPositionActionCfg(JointPositionActionCfg):
    class_type: type = GravityCompensatedJointPositionAction
    gravity_compensation: bool = False
