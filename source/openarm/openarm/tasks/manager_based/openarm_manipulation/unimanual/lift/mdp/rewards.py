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

from __future__ import annotations

import torch
from typing import TYPE_CHECKING

from isaaclab.assets import RigidObject
from isaaclab.managers import SceneEntityCfg
from isaaclab.sensors import FrameTransformer
from isaaclab.utils.math import combine_frame_transforms

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def _object_is_held(env, max_ee_distance, object_cfg, ee_frame_cfg) -> torch.Tensor:
    """Whether the object is within ``max_ee_distance`` of the end-effector. Always true for ``None``."""
    if max_ee_distance is None:
        return torch.ones(env.num_envs, dtype=torch.bool, device=env.device)
    object_pos_w = env.scene[object_cfg.name].data.root_pos_w.torch
    ee_w = env.scene[ee_frame_cfg.name].data.target_pos_w.torch[..., 0, :]
    return torch.norm(object_pos_w - ee_w, dim=1) < max_ee_distance


def object_is_lifted(
    env: ManagerBasedRLEnv,
    minimal_height: float,
    object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
    ee_frame_cfg: SceneEntityCfg = SceneEntityCfg("ee_frame"),
    max_ee_distance: float | None = None,
) -> torch.Tensor:
    """Reward the agent for lifting the object above the minimal height.

    With ``max_ee_distance`` the object also has to be that close to the end-effector,
    so an object that was thrown into the air does not count as lifted.
    """
    object: RigidObject = env.scene[object_cfg.name]
    lifted = object.data.root_pos_w.torch[:, 2] > minimal_height
    return (lifted & _object_is_held(env, max_ee_distance, object_cfg, ee_frame_cfg)).float()


def object_ee_distance(
    env: ManagerBasedRLEnv,
    std: float,
    object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
    ee_frame_cfg: SceneEntityCfg = SceneEntityCfg("ee_frame"),
) -> torch.Tensor:
    """Reward the agent for reaching the object using tanh-kernel."""
    # extract the used quantities (to enable type-hinting)
    object: RigidObject = env.scene[object_cfg.name]
    ee_frame: FrameTransformer = env.scene[ee_frame_cfg.name]
    # Target object position: (num_envs, 3)
    cube_pos_w = object.data.root_pos_w.torch
    # End-effector position: (num_envs, 3)
    ee_w = ee_frame.data.target_pos_w.torch[..., 0, :]
    # Distance of the end-effector to the object: (num_envs,)
    object_ee_distance = torch.norm(cube_pos_w - ee_w, dim=1)

    return 1 - torch.tanh(object_ee_distance / std)


def object_goal_distance(
    env: ManagerBasedRLEnv,
    std: float,
    minimal_height: float,
    command_name: str,
    robot_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
    ee_frame_cfg: SceneEntityCfg = SceneEntityCfg("ee_frame"),
    max_ee_distance: float | None = None,
) -> torch.Tensor:
    """Reward the agent for tracking the goal pose using tanh-kernel.

    ``max_ee_distance`` has the same meaning as in :func:`object_is_lifted`.
    """
    # extract the used quantities (to enable type-hinting)
    robot: RigidObject = env.scene[robot_cfg.name]
    object: RigidObject = env.scene[object_cfg.name]
    command = env.command_manager.get_command(command_name)
    # compute the desired position in the world frame
    des_pos_b = command[:, :3]
    des_pos_w, _ = combine_frame_transforms(
        robot.data.root_pos_w.torch, robot.data.root_quat_w.torch, des_pos_b
    )
    # distance of the end-effector to the object: (num_envs,)
    distance = torch.norm(des_pos_w - object.data.root_pos_w.torch, dim=1)
    # rewarded if the object is lifted above the threshold
    lifted = object.data.root_pos_w.torch[:, 2] > minimal_height
    return (lifted & _object_is_held(env, max_ee_distance, object_cfg, ee_frame_cfg)) * (
        1 - torch.tanh(distance / std)
    )
