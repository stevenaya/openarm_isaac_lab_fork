# Copyright 2025 Enactic, Inc.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import math

from isaaclab_physx.sim.schemas import PhysxRigidBodyCfg

import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets.articulation import ArticulationCfg

from ..asset_paths import asset_usd_path, spawn_openarm

# finger_joint1 is driven and finger_joint2 follows it. Zero is closed; the left
# fingers open towards +45 degrees and the right fingers towards -45 degrees.
FINGER_OPEN = {"left": math.pi / 4, "right": -math.pi / 4}
# Grasp frame of the gripper in ee_base_link, as defined in the assets. Its x axis points out of
# the gripper, its y axis from the first fingertip to the second, and z is normal to the finger plane.
TCP_OFFSET = (-0.00143, 0.0, -0.138)
TCP_ROT = (0.0, math.sqrt(0.5), 0.0, math.sqrt(0.5))

OPEN_ARM_V2_BIMANUAL_CFG = ArticulationCfg(
    spawn=sim_utils.UsdFileCfg(
        usd_path=asset_usd_path("v2_bimanual"),
        func=spawn_openarm,
        rigid_props=PhysxRigidBodyCfg(),
    ),
    init_state=ArticulationCfg.InitialStateCfg(
        joint_pos={
            "openarm_left_joint1": 0.0,
            "openarm_left_joint2": 0.0,
            "openarm_left_joint3": 0.0,
            "openarm_left_joint4": 1.5707963267948966,
            "openarm_left_joint5": 0.0,
            "openarm_left_joint6": 0.0,
            "openarm_left_joint7": 0.0,
            "openarm_right_joint1": 0.0,
            "openarm_right_joint2": 0.0,
            "openarm_right_joint3": 0.0,
            "openarm_right_joint4": 1.5707963267948966,
            "openarm_right_joint5": 0.0,
            "openarm_right_joint6": 0.0,
            "openarm_right_joint7": 0.0,
            "openarm_left_finger_joint.*": 0.0,
            "openarm_right_finger_joint.*": 0.0,
        },
    ),
    actuators={
        "openarm_arm": ImplicitActuatorCfg(
            joint_names_expr=["openarm_(left|right)_joint[1-7]"], stiffness=None, damping=None,
        ),
        "openarm_gripper": ImplicitActuatorCfg(
            joint_names_expr=["openarm_.*_finger_joint1"], stiffness=None, damping=None,
        ),
    },
    soft_joint_pos_limit_factor=1.0,
)
