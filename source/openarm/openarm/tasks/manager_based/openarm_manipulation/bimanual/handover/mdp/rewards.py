"""Staged rewards: the giver brings the cube across the handover line, then the receiver lifts it to the goal.

The handover line is a Y coordinate in the robot root frame. The cube starts on the giver's side (larger Y)
and the goal is on the receiver's side.
"""

import torch

from isaaclab.managers import SceneEntityCfg
from isaaclab.utils.math import combine_frame_transforms, subtract_frame_transforms

from ...lift.mdp.observations import tcp_positions_w


def _object_y(env, robot_cfg, object_cfg):
    robot = env.scene[robot_cfg.name]
    position, _ = subtract_frame_transforms(
        robot.data.root_pos_w.torch, robot.data.root_quat_w.torch, env.scene[object_cfg.name].data.root_pos_w.torch
    )
    return position[:, 1]


def _tcp_object_distance(env, tcp_name, object_cfg):
    tcp = tcp_positions_w(env, names=(tcp_name,))[:, 0]
    return torch.norm(env.scene[object_cfg.name].data.root_pos_w.torch - tcp, dim=1)


def giver_reaching(
    env, std, handover_y, tcp_name="left_tcp", robot_cfg=SceneEntityCfg("robot"), object_cfg=SceneEntityCfg("object")
):
    """Reward the giver for reaching the cube while the cube is still on its side."""
    waiting = _object_y(env, robot_cfg, object_cfg) > handover_y
    return waiting * (1 - torch.tanh(_tcp_object_distance(env, tcp_name, object_cfg) / std))


def object_across_handover_line(
    env, std, handover_y, robot_cfg=SceneEntityCfg("robot"), object_cfg=SceneEntityCfg("object")
):
    """Grow as the cube approaches the handover line and stay at one once it has crossed."""
    remaining = (_object_y(env, robot_cfg, object_cfg) - handover_y).clamp(min=0.0)
    return 1 - torch.tanh(remaining / std)


def receiver_reaching(
    env,
    std,
    handover_y,
    margin=0.05,
    tcp_name="right_tcp",
    robot_cfg=SceneEntityCfg("robot"),
    object_cfg=SceneEntityCfg("object"),
):
    """Reward the receiver for reaching the cube once the cube is near or across the handover line."""
    arrived = _object_y(env, robot_cfg, object_cfg) < handover_y + margin
    return arrived * (1 - torch.tanh(_tcp_object_distance(env, tcp_name, object_cfg) / std))


def object_is_received(
    env,
    minimal_height,
    handover_y,
    grasp_distance,
    tcp_name="right_tcp",
    robot_cfg=SceneEntityCfg("robot"),
    object_cfg=SceneEntityCfg("object"),
):
    """One when the cube is lifted on the receiver's side with the receiver's gripper around it."""
    cube = env.scene[object_cfg.name]
    lifted = cube.data.root_pos_w.torch[:, 2] > minimal_height
    across = _object_y(env, robot_cfg, object_cfg) < handover_y
    held = _tcp_object_distance(env, tcp_name, object_cfg) < grasp_distance
    return (lifted & across & held).float()


def received_object_goal_distance(
    env,
    std,
    minimal_height,
    handover_y,
    grasp_distance,
    command_name,
    tcp_name="right_tcp",
    robot_cfg=SceneEntityCfg("robot"),
    object_cfg=SceneEntityCfg("object"),
):
    """Reward a received cube for approaching the commanded position."""
    robot = env.scene[robot_cfg.name]
    goal_b = env.command_manager.get_command(command_name)[:, :3]
    goal_w, _ = combine_frame_transforms(robot.data.root_pos_w.torch, robot.data.root_quat_w.torch, goal_b)
    distance = torch.norm(goal_w - env.scene[object_cfg.name].data.root_pos_w.torch, dim=1)
    received = object_is_received(env, minimal_height, handover_y, grasp_distance, tcp_name, robot_cfg, object_cfg)
    return received * (1 - torch.tanh(distance / std))
