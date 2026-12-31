"""G1 model selection and joint ordering for the shared GMR solver."""

import numpy as np
from scipy.spatial.transform import Rotation as R

from deploy.teleop.pico.protocol import BODY_JOINT_NAMES

def _pico_body_poses_to_gmr_input(body_poses_np):
    """Convert PICO body pose numpy array (24, 7) to GMR input dict.

    Applies coordinate transform: Unity left-hand → Robot right-hand (Z-up).
    Same transform as XRobotStreamer.coordinate_transform_unity_data().

    Args:
        body_poses_np: np.ndarray shape (24, 7), each row [x,y,z,qx,qy,qz,qw] in Unity frame

    Returns:
        dict {joint_name: [[x,y,z], [qw,qx,qy,qz]]} in robot frame
    """
    rotation_matrix = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]])
    rotation_quat = R.from_matrix(rotation_matrix).as_quat(scalar_first=True)
    result = {}
    for i, joint_name in enumerate(BODY_JOINT_NAMES):
        x, y, z = body_poses_np[i, 0], body_poses_np[i, 1], body_poses_np[i, 2]
        qx, qy, qz, qw = body_poses_np[i, 3], body_poses_np[i, 4], body_poses_np[i, 5], body_poses_np[i, 6]
        position = np.array([x, y, z]) @ rotation_matrix.T
        # Quaternion multiplication: rotation_quat * [qw, qx, qy, qz]
        q1, q2 = rotation_quat, np.array([qw, qx, qy, qz])
        orientation = np.array(
            [
                q1[0] * q2[0] - q1[1] * q2[1] - q1[2] * q2[2] - q1[3] * q2[3],
                q1[0] * q2[1] + q1[1] * q2[0] + q1[2] * q2[3] - q1[3] * q2[2],
                q1[0] * q2[2] - q1[1] * q2[3] + q1[2] * q2[0] + q1[3] * q2[1],
                q1[0] * q2[3] + q1[1] * q2[2] - q1[2] * q2[1] + q1[3] * q2[0],
            ]
        )
        result[joint_name] = [position.tolist(), orientation.tolist()]
    return result

# MuJoCo: left leg, right leg, waist, left arm, right arm.
# Isaac Lab: interleaved left/right joints, as consumed by the G1 controller.
ISAACLAB_FROM_GMR = np.array([
    0, 6, 12, 1, 7, 13, 2, 8, 14, 3, 9, 15, 22, 4, 10,
    16, 23, 5, 11, 17, 24, 18, 25, 19, 26, 20, 27, 21, 28,
])

class G1Retargeter:
    def __init__(self, human_height: float | None = None):
        from deploy.teleop.gmr import GeneralMotionRetargeting

        self.solver = GeneralMotionRetargeting(
            src_human="xrobot",
            tgt_robot="unitree_g1",
            actual_human_height=human_height,
            verbose=False,
        )
        self.reset()

    def reset(self) -> None:
        """Start a new pose session from the default posture and a fresh heading."""
        self.solver.configuration.update(self.solver.model.qpos0.copy())
        self.solver.retarget_count = 0
        self._needs_heading_alignment = True

    def retarget(self, body_poses: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        human_data = _pico_body_poses_to_gmr_input(body_poses)
        if self._needs_heading_alignment:
            root_name = self.solver.human_root_name
            # Match the root orientation target used by GMR, including its IK
            # frame offset. Raw PICO heading is in a different coordinate frame.
            root_rotation = (
                R.from_quat(human_data[root_name][1], scalar_first=True)
                * self.solver.rot_offsets1[root_name]
            ).as_matrix()
            heading = np.arctan2(root_rotation[1, 0], root_rotation[0, 0])
            initial_qpos = self.solver.model.qpos0.copy()
            initial_qpos[3:7] = R.from_euler("z", heading).as_quat(scalar_first=True)
            self.solver.configuration.update(initial_qpos)
            self._needs_heading_alignment = False

        qpos = np.asarray(self.solver.retarget(
            human_data, offset_to_ground=False,
        ), dtype=np.float64)
        if qpos.shape != (36,) or not np.isfinite(qpos).all():
            raise ValueError("GMR did not return a finite G1 root + 29-joint reference")
        return qpos[:3].copy(), qpos[3:7].copy(), qpos[7:][ISAACLAB_FROM_GMR].copy()
