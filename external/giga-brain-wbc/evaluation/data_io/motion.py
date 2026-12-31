"""Load AMASS G1 motions for the synchronous WBC benchmark."""

from __future__ import annotations
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

EXPECTED_DOF_NAMES = [
    "left_hip_pitch_joint",
    "left_hip_roll_joint",
    "left_hip_yaw_joint",
    "left_knee_joint",
    "left_ankle_pitch_joint",
    "left_ankle_roll_joint",
    "right_hip_pitch_joint",
    "right_hip_roll_joint",
    "right_hip_yaw_joint",
    "right_knee_joint",
    "right_ankle_pitch_joint",
    "right_ankle_roll_joint",
    "waist_yaw_joint",
    "waist_roll_joint",
    "waist_pitch_joint",
    "left_shoulder_pitch_joint",
    "left_shoulder_roll_joint",
    "left_shoulder_yaw_joint",
    "left_elbow_joint",
    "left_wrist_roll_joint",
    "left_wrist_pitch_joint",
    "left_wrist_yaw_joint",
    "right_shoulder_pitch_joint",
    "right_shoulder_roll_joint",
    "right_shoulder_yaw_joint",
    "right_elbow_joint",
    "right_wrist_roll_joint",
    "right_wrist_pitch_joint",
    "right_wrist_yaw_joint",
]

WBC_POLICY_DOF_NAMES = [
    "left_hip_pitch_joint",
    "right_hip_pitch_joint",
    "waist_yaw_joint",
    "left_hip_roll_joint",
    "right_hip_roll_joint",
    "waist_roll_joint",
    "left_hip_yaw_joint",
    "right_hip_yaw_joint",
    "waist_pitch_joint",
    "left_knee_joint",
    "right_knee_joint",
    "left_shoulder_pitch_joint",
    "right_shoulder_pitch_joint",
    "left_ankle_pitch_joint",
    "right_ankle_pitch_joint",
    "left_shoulder_roll_joint",
    "right_shoulder_roll_joint",
    "left_ankle_roll_joint",
    "right_ankle_roll_joint",
    "left_shoulder_yaw_joint",
    "right_shoulder_yaw_joint",
    "left_elbow_joint",
    "right_elbow_joint",
    "left_wrist_roll_joint",
    "right_wrist_roll_joint",
    "left_wrist_pitch_joint",
    "right_wrist_pitch_joint",
    "left_wrist_yaw_joint",
    "right_wrist_yaw_joint",
]

MUJOCO_TO_WBC_POLICY = [EXPECTED_DOF_NAMES.index(name) for name in WBC_POLICY_DOF_NAMES]


def names(values: np.ndarray) -> list[str]:
    return [str(value) for value in np.asarray(values).reshape(-1)]


def linear_resample(values: np.ndarray, source_times: np.ndarray, target_times: np.ndarray) -> np.ndarray:
    flat = np.asarray(values, dtype=np.float64).reshape(len(source_times), -1)
    result = np.empty((len(target_times), flat.shape[1]), dtype=np.float64)
    for column in range(flat.shape[1]):
        result[:, column] = np.interp(target_times, source_times, flat[:, column])
    return result.reshape((len(target_times),) + values.shape[1:]).astype(np.float32)


def resample_quaternions(
    quaternions: np.ndarray,
    source_times: np.ndarray,
    target_times: np.ndarray,
    quaternion_format: str,
) -> np.ndarray:
    quaternions = np.asarray(quaternions, dtype=np.float64)
    if quaternion_format == "wxyz":
        xyzw = quaternions[:, [1, 2, 3, 0]]
    elif quaternion_format == "xyzw":
        xyzw = quaternions
    else:
        raise ValueError("quaternion_format must be 'wxyz' or 'xyzw'")
    result = Slerp(source_times, Rotation.from_quat(xyzw))(target_times).as_quat()
    return result[:, [3, 0, 1, 2]].astype(np.float32)


def load_and_resample(
    source: Path,
    target_fps: float = 50.0,
    quaternion_format: str = "wxyz",
) -> dict[str, np.ndarray | float]:
    data = np.load(source, allow_pickle=True)
    required = {
        "fps",
        "dof_names",
        "body_names",
        "dof_positions",
        "dof_velocities",
        "body_positions",
        "body_rotations",
    }
    missing = required.difference(data.files)
    if missing:
        raise ValueError(f"{source} missing fields: {sorted(missing)}")
    if names(data["dof_names"]) != EXPECTED_DOF_NAMES:
        raise ValueError(f"{source} joint names/order do not match the G1 benchmark")

    body_names = names(data["body_names"])
    if "pelvis" not in body_names:
        raise ValueError(f"{source} does not contain a pelvis body")
    pelvis_index = body_names.index("pelvis")

    source_fps = float(np.asarray(data["fps"]).reshape(-1)[0])
    if not np.isfinite(source_fps) or source_fps <= 0 or target_fps <= 0:
        raise ValueError("source and target FPS must be positive")
    frame_count = len(data["dof_positions"])
    if frame_count < 2:
        raise ValueError(f"{source} must contain at least two frames")
    duration = (frame_count - 1) / source_fps
    # Same-rate loading must preserve every frame (e.g. 115 / 50 * 50 < 115
    # in floating point). This also preserves exact frame-based hold prefixes.
    target_count = frame_count if source_fps == target_fps else int(np.floor(duration * target_fps)) + 1
    source_times = np.linspace(0.0, duration, frame_count, endpoint=True)
    target_times = np.linspace(0.0, duration, target_count, endpoint=True)

    return {
        "source_fps": source_fps,
        "target_fps": target_fps,
        "joint_pos": linear_resample(data["dof_positions"], source_times, target_times),
        "joint_vel": linear_resample(data["dof_velocities"], source_times, target_times),
        "body_pos": linear_resample(data["body_positions"][:, pelvis_index], source_times, target_times),
        "body_quat": resample_quaternions(
            data["body_rotations"][:, pelvis_index],
            source_times,
            target_times,
            quaternion_format,
        ),
    }
