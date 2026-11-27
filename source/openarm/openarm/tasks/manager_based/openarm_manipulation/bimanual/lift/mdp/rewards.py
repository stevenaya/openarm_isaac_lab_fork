import torch

from isaaclab.managers import SceneEntityCfg
from isaaclab.utils.math import combine_frame_transforms, matrix_from_quat, quat_apply

from .observations import tcp_positions_w


def handle_positions_w(env, handle_offset, object_cfg=SceneEntityCfg("object")):
    """Grasp points on the left and right handle, shaped (num_envs, 2, 3)."""
    tray = env.scene[object_cfg.name]
    x, y, z = handle_offset
    offsets = torch.tensor([[x, y, z], [x, -y, z]], device=env.device).expand(env.num_envs, -1, -1)
    quat = tray.data.root_quat_w.torch.unsqueeze(1).expand(-1, 2, -1)
    return tray.data.root_pos_w.torch.unsqueeze(1) + quat_apply(quat, offsets)


def handle_tcp_distance(env, std, handle_offset, object_cfg=SceneEntityCfg("object")):
    """Reward each gripper for reaching its own handle, averaged over the two arms."""
    distance = torch.norm(handle_positions_w(env, handle_offset, object_cfg) - tcp_positions_w(env), dim=-1)
    return (1 - torch.tanh(distance / std)).mean(dim=1)


def tray_tilt(env, object_cfg=SceneEntityCfg("object")):
    """Angle between the tray normal and the vertical [rad]."""
    up = matrix_from_quat(env.scene[object_cfg.name].data.root_quat_w.torch)[:, 2, 2]
    return torch.acos(up.clamp(-1.0, 1.0))


def tray_is_lifted(env, minimal_height, max_tilt, handle_offset, max_handle_distance, object_cfg=SceneEntityCfg("object")):
    """One when the tray is above the minimal height, close to level and held at both handles."""
    height = env.scene[object_cfg.name].data.root_pos_w.torch[:, 2]
    distance = torch.norm(handle_positions_w(env, handle_offset, object_cfg) - tcp_positions_w(env), dim=-1)
    held = (distance < max_handle_distance).all(dim=1)
    return ((height > minimal_height) & (tray_tilt(env, object_cfg) < max_tilt) & held).float()


def tray_goal_distance(
    env,
    std,
    minimal_height,
    max_tilt,
    handle_offset,
    max_handle_distance,
    command_name,
    robot_cfg=SceneEntityCfg("robot"),
    object_cfg=SceneEntityCfg("object"),
):
    """Reward a lifted, level tray for approaching the commanded position."""
    robot = env.scene[robot_cfg.name]
    goal_b = env.command_manager.get_command(command_name)[:, :3]
    goal_w, _ = combine_frame_transforms(robot.data.root_pos_w.torch, robot.data.root_quat_w.torch, goal_b)
    distance = torch.norm(goal_w - env.scene[object_cfg.name].data.root_pos_w.torch, dim=1)
    lifted = tray_is_lifted(env, minimal_height, max_tilt, handle_offset, max_handle_distance, object_cfg)
    return lifted * (1 - torch.tanh(distance / std))
