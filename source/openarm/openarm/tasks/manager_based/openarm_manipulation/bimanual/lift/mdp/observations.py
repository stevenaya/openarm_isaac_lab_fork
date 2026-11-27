from isaaclab.managers import SceneEntityCfg
from isaaclab.utils.math import subtract_frame_transforms

TCP_NAMES = ("left_tcp", "right_tcp")


def tcp_positions_w(env, ee_frame_cfg=SceneEntityCfg("ee_frame"), names=TCP_NAMES):
    """World positions of the named TCP frames, shaped (num_envs, len(names), 3)."""
    data = env.scene[ee_frame_cfg.name].data
    # FrameTransformer orders its targets by body, so look the frames up by name.
    indices = [data.target_frame_names.index(name) for name in names]
    return data.target_pos_w.torch[:, indices]


def tcp_positions_in_robot_root_frame(env, robot_cfg=SceneEntityCfg("robot"), ee_frame_cfg=SceneEntityCfg("ee_frame")):
    """Left and right TCP positions in the robot root frame, flattened to six values."""
    robot = env.scene[robot_cfg.name]
    tcps = tcp_positions_w(env, ee_frame_cfg)
    root_pos = robot.data.root_pos_w.torch.unsqueeze(1).expand_as(tcps)
    root_quat = robot.data.root_quat_w.torch.unsqueeze(1).expand(-1, tcps.shape[1], -1)
    positions, _ = subtract_frame_transforms(root_pos, root_quat, tcps)
    return positions.reshape(env.num_envs, -1)
