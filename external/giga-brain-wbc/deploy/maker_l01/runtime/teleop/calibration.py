"""L01 wrist calibration using the native 31-joint URDF and 29-joint policy order."""

from pathlib import Path

import numpy as np
import pinocchio as pin
from scipy.spatial.transform import Rotation

BODY_JOINT_NAMES = (
    "waist_y_joint", "waist_x_joint", "waist_z_joint",
    "l_hip_y_joint", "l_hip_x_joint", "l_hip_z_joint",
    "l_knee_y_joint", "l_ankle_y_joint", "l_ankle_x_joint",
    "r_hip_y_joint", "r_hip_x_joint", "r_hip_z_joint",
    "r_knee_y_joint", "r_ankle_y_joint", "r_ankle_x_joint",
    "l_shoulder_y_joint", "l_shoulder_x_joint", "l_shoulder_z_joint",
    "l_elbow_y_joint", "l_wrist_x_joint", "l_wrist_y_joint", "l_wrist_z_joint",
    "r_shoulder_y_joint", "r_shoulder_x_joint", "r_shoulder_z_joint",
    "r_elbow_y_joint", "r_wrist_x_joint", "r_wrist_y_joint", "r_wrist_z_joint",
)
FRAME_NAMES = ("waist_z_link", "l_wrist_z_link", "r_wrist_z_link")


def _pose_dict(placement):
    # Preserve the original frame-local zero tool offsets and quaternion order.
    position = placement.translation + placement.rotation @ np.zeros(3, dtype=np.float64)
    quat_xyzw = Rotation.from_matrix(placement.rotation).as_quat()
    return {
        "position": np.asarray(position, dtype=np.float64).copy(),
        "orientation_xyzw": np.asarray(quat_xyzw, dtype=np.float64).copy(),
        "orientation_wxyz": np.asarray(quat_xyzw[[3, 0, 1, 2]], dtype=np.float64).copy(),
    }


class MakerL01NativeCalibrationProvider:
    """Compute wrist poses relative to waist_z_link, with neutral head joints."""

    name = "maker_l01_native"
    dof = 29

    def __init__(self):
        urdf = Path(__file__).resolve().parents[2] / "assets/maker_l01/maker_l01.urdf"
        self.model = pin.buildModelFromUrdf(str(urdf))
        if self.model.nq != 31:
            raise ValueError(f"L01 calibration requires a 31-DoF model, got {self.model.nq}")
        for name in BODY_JOINT_NAMES:
            if not self.model.existJointName(name):
                raise ValueError(f"L01 calibration joint is missing: {name}")
        self._body_indices = [self.model.joints[self.model.getJointId(name)].idx_q for name in BODY_JOINT_NAMES]
        self._frame_ids = [self.model.getFrameId(name) for name in FRAME_NAMES]
        for name, frame_id in zip(FRAME_NAMES, self._frame_ids, strict=True):
            if frame_id >= self.model.nframes:
                raise ValueError(f"L01 calibration frame is missing: {name}")
        self._data = self.model.createData()

    def get_key_frame_poses(self, body_q: np.ndarray | None = None) -> dict[str, dict[str, np.ndarray]]:
        q = pin.neutral(self.model)
        if body_q is not None:
            body_q = np.asarray(body_q, dtype=np.float64)
            if body_q.shape != (self.dof,):
                raise ValueError(f"L01 calibration expected body_q shape ({self.dof},), got {body_q.shape}")
            if not np.isfinite(body_q).all():
                raise ValueError("L01 calibration body_q contains non-finite values")
            q[self._body_indices] = body_q

        # Measured configurations must reach FK without joint-limit clipping.
        pin.framesForwardKinematics(self.model, self._data, q)
        anchor, left, right = (self._data.oMf[index].copy() for index in self._frame_ids)
        return {
            "left_wrist": _pose_dict(anchor.inverse() * left),
            "right_wrist": _pose_dict(anchor.inverse() * right),
            "torso": _pose_dict(anchor.inverse() * anchor),
        }


def create_calibration_provider():
    return MakerL01NativeCalibrationProvider()
