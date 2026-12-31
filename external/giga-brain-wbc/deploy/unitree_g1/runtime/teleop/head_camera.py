"""G1 camera-frame rotation from PICO head tracking."""

import numpy as np
from scipy.spatial.transform import Rotation as sRot

def _compute_rel_transform(pose, world_frame, scalar_first=True):
    """
    Transform a pose from Unity coordinate frame to robot coordinate frame.

    Args:
        pose: np.ndarray shape (7,) - [x, y, z, qx, qy, qz, qw] in Unity frame
        world_frame: np.ndarray shape (7,) - reference frame to compute relative transform
        scalar_first: bool - if True, quaternion is [qw, qx, qy, qz]; if False, [qx, qy, qz, qw]

    Returns:
        rel_pos: np.ndarray (3,) - position in robot frame
        rel_rot: np.ndarray (4,) - quaternion [qw, qx, qy, qz] in robot frame

    Coordinate transform matrix Q converts Unity (Y-up, left-handed) to Robot (Z-up, right-handed):
        Unity:  X-right, Y-up, Z-forward
        Robot:  X-forward, Y-left, Z-up
    """
    world_frame = world_frame.copy()

    # Q transforms Unity coordinates to Robot coordinates
    # Unity [x, y, z] -> Robot [-x, z, y]
    Q = np.array([[-1, 0, 0], [0, 0, 1], [0, 1, 0.0]])
    pose[:3] = Q @ pose[:3]
    world_frame[:3] = Q @ world_frame[:3]
    rot_base = sRot.from_quat(world_frame[3:], scalar_first=scalar_first).as_matrix()
    rot = sRot.from_quat(pose[3:], scalar_first=scalar_first).as_matrix()
    rel_rot = sRot.from_matrix(Q @ (rot_base.T @ rot) @ Q.T)
    rel_pos = sRot.from_matrix(Q @ rot_base.T @ Q.T).apply(pose[:3] - world_frame[:3])
    return rel_pos, rel_rot.as_quat(scalar_first=True)

class HeadCameraPose:
    """Compute a recentered PICO head rotation relative to the upper torso.

    PICO body poses are world poses in Unity coordinates.  The returned
    scalar-first quaternion is a rotation delta in the robot coordinate frame
    (X forward, Y left, Z up), so it can be applied directly to the MuJoCo
    camera's original mounting orientation.
    """

    TORSO_JOINT_INDEX = 9  # Spine3 / upper torso
    HEAD_JOINT_INDEX = 15

    def __init__(self):
        self._reference_inverse: sRot | None = None

    @staticmethod
    def _relative_rotation(body_poses_np: np.ndarray) -> sRot:
        if body_poses_np.shape[0] <= HeadCameraPose.HEAD_JOINT_INDEX:
            raise ValueError(f"Expected at least 16 PICO body joints, got {body_poses_np.shape}")
        torso = np.asarray(body_poses_np[HeadCameraPose.TORSO_JOINT_INDEX], dtype=np.float64).copy()
        head = np.asarray(body_poses_np[HeadCameraPose.HEAD_JOINT_INDEX], dtype=np.float64).copy()
        _, quat_wxyz = _compute_rel_transform(head, torso, scalar_first=False)
        return sRot.from_quat(quat_wxyz, scalar_first=True)

    def recenter(self, body_poses_np: np.ndarray) -> None:
        """Treat the operator's current head direction as camera-forward."""
        self._reference_inverse = self._relative_rotation(body_poses_np).inv()

    def update(self, body_poses_np: np.ndarray) -> np.ndarray | None:
        if self._reference_inverse is None:
            # Not calibrated yet — only explicit recenter() sets the
            # reference.  This prevents an accidental auto-calibration on
            # the very first frame (which may capture a non-neutral pose).
            return None
        relative = self._relative_rotation(body_poses_np)
        return (self._reference_inverse * relative).as_quat(scalar_first=True).astype(np.float32)
