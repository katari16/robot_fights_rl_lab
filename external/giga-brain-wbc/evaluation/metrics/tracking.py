"""Score MuJoCo state trajectories with the shared benchmark protocol."""

from __future__ import annotations
import sys
from pathlib import Path

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from evaluation.data_io.motion import linear_resample, names, resample_quaternions

KPT_NAMES = [
    "pelvis",
    "left_hip_roll_link",
    "left_knee_link",
    "left_ankle_roll_link",
    "right_hip_roll_link",
    "right_knee_link",
    "right_ankle_roll_link",
    "torso_link",
    "left_shoulder_roll_link",
    "left_elbow_link",
    "left_wrist_yaw_link",
    "right_shoulder_roll_link",
    "right_elbow_link",
    "right_wrist_yaw_link",
]

SUCCESS_HEIGHT_ERROR_THRESHOLD_M = 0.25
SUCCESS_ROTATION_ERROR_THRESHOLD_RAD = 1.0
TRACKING_HEIGHT_ERROR_THRESHOLD_M = 0.5
TRACKING_BODY_HEIGHT_THRESHOLD_M = 0.5
TRACKING_ROTATION_ERROR_THRESHOLD_RAD = 1.5


def _terrain_failure_terms(
    height_errors: np.ndarray,
    rotation_errors: np.ndarray,
    nan_failure: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    height_failure = (height_errors > SUCCESS_HEIGHT_ERROR_THRESHOLD_M).any(axis=1)
    rotation_failure = (rotation_errors > SUCCESS_ROTATION_ERROR_THRESHOLD_RAD).any(axis=1)
    return height_failure, rotation_failure, nan_failure


def _tracking_failure_terms(
    height_errors: np.ndarray,
    actual_body_heights: np.ndarray,
    rotation_errors: np.ndarray,
    nan_failure: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    both_bodies_low = (actual_body_heights < TRACKING_BODY_HEIGHT_THRESHOLD_M).all(axis=1)
    height_failure = (height_errors > TRACKING_HEIGHT_ERROR_THRESHOLD_M).any(axis=1) & both_bodies_low
    rotation_failure = (rotation_errors > TRACKING_ROTATION_ERROR_THRESHOLD_RAD).any(axis=1) & both_bodies_low
    return height_failure, rotation_failure, nan_failure


def _termination(
    failed: np.ndarray,
    height_failure: np.ndarray,
    rotation_failure: np.ndarray,
    nan_failure: np.ndarray,
    target_count: int,
) -> tuple[bool, int, str | None]:
    did_fail = bool(failed.any())
    termination_index = int(np.argmax(failed)) if did_fail else target_count - 1
    termination_step = termination_index + 1 if did_fail else target_count
    if nan_failure[termination_index]:
        reason = "nan"
    elif height_failure[termination_index]:
        reason = "height_error"
    elif rotation_failure[termination_index]:
        reason = "rotation_error"
    else:
        reason = None
    return did_fail, termination_step, reason


def _recoverable_termination(
    failed: np.ndarray,
    height_failure: np.ndarray,
    rotation_failure: np.ndarray,
    nan_failure: np.ndarray,
    target_count: int,
) -> tuple[bool, int, str | None]:
    """Score only the final active failure episode, allowing recovery."""

    if not bool(failed[-1]):
        return False, target_count, None
    trailing_start = target_count - 1
    while trailing_start > 0 and failed[trailing_start - 1]:
        trailing_start -= 1
    trailing_failed = failed[trailing_start:]
    did_fail, relative_step, reason = _termination(
        trailing_failed,
        height_failure[trailing_start:],
        rotation_failure[trailing_start:],
        nan_failure[trailing_start:],
        len(trailing_failed),
    )
    return did_fail, trailing_start + relative_step, reason


BENCHMARK_NAMES = ("standard", "fall", "terrain")


def _score_success(height_errors, body_heights, rotation_errors, nan_failure, benchmark):
    if benchmark not in BENCHMARK_NAMES:
        raise ValueError(f"Unknown benchmark: {benchmark}")
    if benchmark == "terrain":
        height_failure, rotation_failure, nan_failure = _terrain_failure_terms(height_errors, rotation_errors, nan_failure)
    else:
        height_failure, rotation_failure, nan_failure = _tracking_failure_terms(height_errors, body_heights, rotation_errors, nan_failure)
    failed = height_failure | rotation_failure | nan_failure
    scorer = _recoverable_termination if benchmark == "fall" else _termination
    return scorer(failed, height_failure, rotation_failure, nan_failure, len(failed))


def _navigation_pose(position: np.ndarray, rotation: np.ndarray) -> np.ndarray:
    x_axis = rotation[:, 0].copy()
    x_axis[2] = 0.0
    norm = np.linalg.norm(x_axis)
    if norm < 1e-8:
        # A front/back fallen pose can make the base x-axis exactly vertical.
        # Recover heading from its horizontal y-axis in that singular case.
        horizontal_y = rotation[:, 1].copy()
        horizontal_y[2] = 0.0
        y_norm = np.linalg.norm(horizontal_y)
        if y_norm < 1e-8:
            raise ValueError("Cannot construct navigation frame from base axes")
        horizontal_y /= y_norm
        x_axis = np.cross(horizontal_y, [0.0, 0.0, 1.0])
    else:
        x_axis /= norm
    z_axis = np.array([0.0, 0.0, 1.0])
    y_axis = np.cross(z_axis, x_axis)
    pose = np.eye(4)
    pose[:3, :3] = np.column_stack((x_axis, y_axis, z_axis))
    pose[:2, 3] = position[:2]
    return pose


def _pose(position: np.ndarray, quaternion_wxyz: np.ndarray) -> np.ndarray:
    result = np.eye(4)
    result[:3, :3] = Rotation.from_quat(quaternion_wxyz[[1, 2, 3, 0]]).as_matrix()
    result[:3, 3] = position
    return result


def _reference_velocity(
    root_pos: np.ndarray,
    joint_pos: np.ndarray,
    target_fps: float,
) -> np.ndarray:
    qvel = np.zeros((len(root_pos), 6 + joint_pos.shape[1]), dtype=np.float64)
    if len(root_pos) < 2:
        return qvel
    qvel[1:, :3] = np.diff(root_pos, axis=0) * target_fps
    qvel[1:, 6:] = np.diff(joint_pos, axis=0) * target_fps
    qvel[0] = qvel[1]
    qvel[-1] = 0.0
    return qvel


def _load_reference(path: Path, target_fps: float, quaternion_format: str) -> dict:
    data = np.load(path, allow_pickle=True)
    body_names = names(data["body_names"])
    dof_names = names(data["dof_names"])
    body_indices = []
    for name in KPT_NAMES:
        if name not in body_names:
            raise ValueError(f"{path} is missing benchmark body {name!r}")
        body_indices.append(body_names.index(name))

    source_fps = float(np.asarray(data["fps"]).reshape(-1)[0])
    frame_count = len(data["dof_positions"])
    duration = (frame_count - 1) / source_fps
    target_count = frame_count if source_fps == target_fps else int(np.floor(duration * target_fps)) + 1
    source_times = np.linspace(0.0, duration, frame_count, endpoint=True)
    target_times = np.linspace(0.0, duration, target_count, endpoint=True)

    all_body_positions = linear_resample(data["body_positions"], source_times, target_times)
    body_positions = all_body_positions[:, body_indices]
    body_quaternions = np.empty((target_count, len(body_indices), 4), dtype=np.float32)
    for output_index, body_index in enumerate(body_indices):
        body_quaternions[:, output_index] = resample_quaternions(
            data["body_rotations"][:, body_index],
            source_times,
            target_times,
            quaternion_format,
        )
    joint_pos = linear_resample(data["dof_positions"], source_times, target_times)
    root_pos = body_positions[:, KPT_NAMES.index("pelvis")]
    root_quat = body_quaternions[:, KPT_NAMES.index("pelvis")]
    return {
        "body_positions": body_positions,
        "all_body_positions": all_body_positions,
        "body_names": body_names,
        "dof_names": dof_names,
        "body_quaternions": body_quaternions,
        "joint_pos": joint_pos,
        "qvel": _reference_velocity(root_pos, joint_pos, target_fps),
        "root_pos": root_pos,
        "root_quat": root_quat,
    }


def evaluate_state_arrays(
    qpos: np.ndarray,
    qvel: np.ndarray,
    reference_path: Path,
    model_or_path: mujoco.MjModel | Path | str,
    target_fps: float = 50.0,
    quaternion_format: str = "wxyz",
    align_failure_to_first_frame: bool = True,
    benchmark: str = "standard",
) -> dict:
    """Score in-memory simulation states with the shared benchmark protocol."""

    reference = _load_reference(reference_path, target_fps, quaternion_format)
    target_count = len(reference["joint_pos"])
    qpos = np.asarray(qpos)
    qvel = np.asarray(qvel)
    if len(qpos) != target_count or len(qvel) != target_count:
        raise ValueError(f"Simulation has {len(qpos)} qpos/{len(qvel)} qvel frames; " f"reference has {target_count}")
    model = model_or_path if isinstance(model_or_path, mujoco.MjModel) else mujoco.MjModel.from_xml_path(str(model_or_path))
    data = mujoco.MjData(model)
    body_ids = [model.body(name).id for name in KPT_NAMES]
    actual_kpt2nav = []
    for state_qpos in qpos:
        data.qpos[:] = state_qpos
        mujoco.mj_forward(model, data)
        nav = _navigation_pose(state_qpos[:3], data.xmat[body_ids[0]].reshape(3, 3))
        world_to_nav = np.linalg.inv(nav)
        poses = []
        for body_id in body_ids:
            body_pose = np.eye(4)
            body_pose[:3, :3] = data.xmat[body_id].reshape(3, 3)
            body_pose[:3, 3] = data.xpos[body_id]
            poses.append(world_to_nav @ body_pose)
        actual_kpt2nav.append(poses)
    actual_kpt2nav = np.asarray(actual_kpt2nav)

    reference_kpt2nav = []
    for frame in range(target_count):
        root_rotation = _pose(np.zeros(3), reference["root_quat"][frame])[:3, :3]
        nav = _navigation_pose(reference["root_pos"][frame], root_rotation)
        world_to_nav = np.linalg.inv(nav)
        reference_kpt2nav.append(
            [
                world_to_nav
                @ _pose(
                    reference["body_positions"][frame, body],
                    reference["body_quaternions"][frame, body],
                )
                for body in range(len(KPT_NAMES))
            ]
        )
    reference_kpt2nav = np.asarray(reference_kpt2nav)

    error_pose = np.linalg.inv(actual_kpt2nav) @ reference_kpt2nav
    alignment = error_pose[0] if align_failure_to_first_frame else np.eye(4)
    aligned_error = error_pose @ np.linalg.inv(alignment)
    pelvis_torso = [KPT_NAMES.index("pelvis"), KPT_NAMES.index("torso_link")]

    height_errors = np.abs(aligned_error[:, pelvis_torso, 2, 3])
    actual_body_heights = actual_kpt2nav[:, pelvis_torso, 2, 3]
    rotations = aligned_error[:, pelvis_torso, :3, :3].reshape(-1, 3, 3)
    rotation_errors = np.linalg.norm(Rotation.from_matrix(rotations).as_rotvec(), axis=1).reshape(target_count, len(pelvis_torso))
    nan_failure = np.isnan(qpos).any(axis=1) | np.isnan(qvel).any(axis=1)
    did_fail, termination_step, reason = _score_success(height_errors, actual_body_heights, rotation_errors, nan_failure, benchmark)

    kpt_mpkpe = float(np.linalg.norm(error_pose[:, :, :3, 3], axis=-1).mean())
    root_position_errors = np.mean(np.abs(qpos[:, :3] - reference["root_pos"][:target_count]), axis=1) * 1000.0
    root_velocity_errors = np.mean(np.abs(qvel[:, :3] - reference["qvel"][:target_count, :3]), axis=1) * 1000.0
    if target_count >= 4:
        acceleration = np.diff(qpos[:, 7:36], n=2, axis=0) * target_fps**2
        joint_jerk = float(np.mean(np.abs(np.diff(acceleration, axis=0) * target_fps)))
    else:
        joint_jerk = float("inf")

    return {
        "file_name": reference_path.name,
        "success": not did_fail,
        "termination_step": termination_step,
        "termination_reason": reason,
        "evaluated_steps": target_count,
        "mpkpe_mm": kpt_mpkpe * 1000.0,
        "root_pos_mm": float(root_position_errors.mean()),
        "root_vel_mm_s": float(root_velocity_errors.mean()),
        "jerk_rad_s3": joint_jerk,
    }


def evaluate(
    sim_log: Path,
    reference_path: Path,
    model_path: Path,
    target_fps: float = 50.0,
    quaternion_format: str = "wxyz",
    align_failure_to_first_frame: bool = True,
    benchmark: str = "standard",
) -> dict:
    """Score a saved simulation log with the shared benchmark protocol."""

    sim = np.load(sim_log, allow_pickle=True)
    return evaluate_state_arrays(
        sim["qpos"],
        sim["qvel"],
        reference_path,
        model_path,
        target_fps,
        quaternion_format,
        align_failure_to_first_frame,
        benchmark,
    )
