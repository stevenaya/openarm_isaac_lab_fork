"""Pose targets in arm_origin coordinates, evaluated at the massless TCP."""

import torch
from isaaclab.envs.mdp.commands import UniformPoseCommand, UniformPoseCommandCfg
from isaaclab.utils import configclass
from isaaclab.utils.math import combine_frame_transforms, quat_error_magnitude


class TcpPoseCommand(UniformPoseCommand):
    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.origin_body_id = self.robot.find_bodies(cfg.origin_body_name)[0][0]
        self.origin_offset = torch.tensor(cfg.origin_offset, device=self.device).repeat(
            self.num_envs, 1
        )

    def target_pose_world(self):
        origin_p, origin_q = combine_frame_transforms(
            self.robot.data.body_pos_w.torch[:, self.origin_body_id],
            self.robot.data.body_quat_w.torch[:, self.origin_body_id],
            self.origin_offset,
        )
        return combine_frame_transforms(
            origin_p, origin_q, self.pose_command_b[:, :3], self.pose_command_b[:, 3:]
        )

    def tcp_pose_world(self):
        data = self._env.scene[self.cfg.sensor_name].data
        return data.target_pos_w.torch[:, self.cfg.tcp_index], data.target_quat_w.torch[
            :, self.cfg.tcp_index
        ]

    def _update_command(self):
        self.pose_command_w[:, :3], self.pose_command_w[:, 3:] = (
            self.target_pose_world()
        )

    def _update_metrics(self):
        target_p, target_q = self.target_pose_world()
        tcp_p, tcp_q = self.tcp_pose_world()
        self.metrics["position_error"] = torch.linalg.vector_norm(
            target_p - tcp_p, dim=-1
        )
        self.metrics["orientation_error"] = quat_error_magnitude(target_q, tcp_q)

    def _debug_vis_callback(self, event):
        if not self.robot.is_initialized:
            return
        self.goal_pose_visualizer.visualize(*self.target_pose_world(), environment_ids=self._env.scene._ALL_INDICES)
        self.current_pose_visualizer.visualize(*self.tcp_pose_world(), environment_ids=self._env.scene._ALL_INDICES)


@configclass
class TcpPoseCommandCfg(UniformPoseCommandCfg):
    class_type: type = TcpPoseCommand
    origin_body_name: str = "openarm_body_link0"
    origin_offset: tuple[float, float, float] = (0.0, 0.0, 0.697)
    sensor_name: str = "ee_frame"
    tcp_index: int = 0


def tcp_position_error(env, command_name):
    term = env.command_manager.get_term(command_name)
    target, _ = term.target_pose_world()
    actual, _ = term.tcp_pose_world()
    return torch.linalg.vector_norm(target - actual, dim=-1)


def tcp_position_error_tanh(env, command_name, std):
    return 1 - torch.tanh(tcp_position_error(env, command_name) / std)


def tcp_orientation_error(env, command_name):
    term = env.command_manager.get_term(command_name)
    _, target = term.target_pose_world()
    _, actual = term.tcp_pose_world()
    return quat_error_magnitude(target, actual)
