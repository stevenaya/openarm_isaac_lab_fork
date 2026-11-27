"""Compare runtime TCP frames with forward kinematics of the exported URDF."""

from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np
from scipy.spatial.transform import Rotation


def transform(xyz, rpy):
    result = np.eye(4)
    result[:3, :3] = Rotation.from_euler("xyz", rpy).as_matrix()
    result[:3, 3] = xyz
    return result


def check_frames(env):
    robot = env.scene["robot"]
    from openarm.tasks.manager_based.openarm_manipulation.asset_paths import asset_source_directory
    directory = asset_source_directory(env.cfg.scene.robot.spawn.usd_path)
    urdf = ET.parse(directory / "source.urdf").getroot()
    world_joint = next(j for j in urdf.findall("joint") if j.find("parent").get("link") == "world")
    root_origin = world_joint.find("origin")
    source_pose = transform(
        np.fromstring(root_origin.get("xyz", "0 0 0"), sep=" "),
        np.fromstring(root_origin.get("rpy", "0 0 0"), sep=" "),
    )
    q = robot.data.joint_pos.torch.cpu().numpy()
    root_pos = robot.data.root_pos_w.torch.cpu().numpy()
    root_quat = robot.data.root_quat_w.torch.cpu().numpy()
    data = env.scene["ee_frame"].data
    actual_p, actual_q = (
        data.target_pos_w.torch.cpu().numpy(),
        data.target_quat_w.torch.cpu().numpy(),
    )
    position_error = rotation_error = 0.0
    for env_id in range(env.num_envs):
        base = np.eye(4)
        base[:3, 3] = root_pos[env_id]
        base[:3, :3] = Rotation.from_quat(root_quat[env_id]).as_matrix()
        base = base @ np.linalg.inv(source_pose)
        poses = {"world": base}
        pending = list(urdf.findall("joint"))
        while pending:
            progressed = False
            for joint in pending[:]:
                parent = joint.find("parent").get("link")
                if parent not in poses:
                    continue
                origin = joint.find("origin")
                local = transform(
                    np.fromstring(origin.get("xyz", "0 0 0"), sep=" "),
                    np.fromstring(origin.get("rpy", "0 0 0"), sep=" "),
                )
                if joint.get("type") != "fixed":
                    angle = q[env_id, robot.joint_names.index(joint.get("name"))]
                    axis = np.fromstring(joint.find("axis").get("xyz"), sep=" ")
                    motion = np.eye(4)
                    if joint.get("type") == "prismatic":
                        motion[:3, 3] = axis * angle
                    else:
                        motion[:3, :3] = Rotation.from_rotvec(axis * angle).as_matrix()
                    local = local @ motion
                poses[joint.find("child").get("link")] = poses[parent] @ local
                pending.remove(joint)
                progressed = True
            assert progressed
        for i, side in enumerate(["left", "right"]):
            expected = poses[f"openarm_{side}_grasp_frame"]
            position_error = max(
                position_error, float(abs(expected[:3, 3] - actual_p[env_id, i]).max())
            )
            measured_rotation = Rotation.from_quat(
                actual_q[env_id, i]
            ).as_matrix()
            rotation_error = max(
                rotation_error, float(abs(expected[:3, :3] - measured_rotation).max())
            )
    assert position_error < 3e-5, position_error
    assert rotation_error < 1e-4, rotation_error
    return {"position_error_m": position_error, "rotation_matrix_error": rotation_error}
