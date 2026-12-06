#!/usr/bin/env python3
"""Convert G1 training motion-library PKLs to deployment reference CSV folders.

Training motion-lib sequence fields:
  root_trans_offset: (T, 3), metres
  dof:               (T, 29), radians, MuJoCo/MJCF actuator order
  root_rot:          (T, 4), quaternion in XYZW order
  fps:               source frame rate

Deployment reference fields:
  joint_pos.csv: (N, 29), radians, IsaacLab order
  joint_vel.csv: (N, 29), radians/s, IsaacLab order
  body_pos.csv:  (N, 3), pelvis position
  body_quat.csv: (N, 4), pelvis quaternion in WXYZ order

The deployment control loop advances one reference frame at 50 Hz. Therefore
the converter resamples motions to 50 Hz by default, including quaternion
SLERP, instead of merely relabelling the source frame rate.
"""

from __future__ import annotations

import argparse
import csv
import pickle
import shutil
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np


REQUIRED_FIELDS = ("root_trans_offset", "dof", "root_rot")

# For each MuJoCo DOF index, the corresponding IsaacLab DOF index.
# Inverse of the gather indices G1_MUJOCO_TO_ISAACLAB_DOF in
# giga_brain_wbc/envs/robots/g1.py. Kept here to run without Isaac Lab.
MUJOCO_TO_ISAACLAB = np.asarray(
    [
        0,
        3,
        6,
        9,
        13,
        17,
        1,
        4,
        7,
        10,
        14,
        18,
        2,
        5,
        8,
        11,
        15,
        19,
        21,
        23,
        25,
        27,
        12,
        16,
        20,
        22,
        24,
        26,
        28,
    ],
    dtype=np.int64,
)


def as_numpy(value: Any, field: str) -> np.ndarray:
    """Convert numpy/torch-like array data to a finite float64 numpy array."""
    if hasattr(value, "detach"):
        value = value.detach()
    if hasattr(value, "cpu"):
        value = value.cpu()
    if hasattr(value, "numpy"):
        value = value.numpy()
    array = np.asarray(value, dtype=np.float64)
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{field} contains NaN or infinite values")
    return array


def load_pkl(path: Path) -> Any:
    """Load a trusted joblib/pickle file."""
    joblib_error: Exception | None = None
    try:
        import joblib

        return joblib.load(path)
    except Exception as exc:  # pickle fallback also covers missing joblib
        joblib_error = exc

    try:
        with path.open("rb") as file:
            return pickle.load(file)
    except Exception as pickle_error:
        raise RuntimeError(
            f"could not load {path} with joblib ({joblib_error}) "
            f"or pickle ({pickle_error})"
        ) from pickle_error


def is_sequence(value: Any) -> bool:
    return isinstance(value, Mapping) and all(field in value for field in REQUIRED_FIELDS)


def extract_sequences(data: Any, input_stem: str) -> dict[str, Mapping[str, Any]]:
    """Accept either one sequence dict or an outer {name: sequence} dict."""
    if is_sequence(data):
        return {input_stem: data}
    if not isinstance(data, Mapping):
        raise ValueError(
            "top-level PKL value must be a motion sequence dict or a {name: sequence} dict"
        )

    sequences = {str(name): value for name, value in data.items() if is_sequence(value)}
    if not sequences:
        raise ValueError(
            "no motion sequences found; each sequence needs "
            + ", ".join(REQUIRED_FIELDS)
        )
    return sequences


def validate_sequence(
    name: str, sequence: Mapping[str, Any], source_fps_override: float | None
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    root_pos = as_numpy(sequence["root_trans_offset"], f"{name}.root_trans_offset")
    dof_mujoco = as_numpy(sequence["dof"], f"{name}.dof")
    root_quat_xyzw = as_numpy(sequence["root_rot"], f"{name}.root_rot")

    if root_pos.ndim != 2 or root_pos.shape[1] != 3:
        raise ValueError(f"{name}: expected root_trans_offset shape (T, 3), got {root_pos.shape}")
    if dof_mujoco.ndim != 2 or dof_mujoco.shape[1] != 29:
        raise ValueError(f"{name}: expected dof shape (T, 29), got {dof_mujoco.shape}")
    if root_quat_xyzw.ndim != 2 or root_quat_xyzw.shape[1] != 4:
        raise ValueError(f"{name}: expected root_rot shape (T, 4), got {root_quat_xyzw.shape}")
    if not (len(root_pos) == len(dof_mujoco) == len(root_quat_xyzw)):
        raise ValueError(
            f"{name}: frame counts differ: root={len(root_pos)}, "
            f"dof={len(dof_mujoco)}, quat={len(root_quat_xyzw)}"
        )
    if len(root_pos) == 0:
        raise ValueError(f"{name}: sequence has no frames")

    source_fps_value = (
        source_fps_override if source_fps_override is not None else sequence.get("fps")
    )
    if source_fps_value is None:
        raise ValueError(f"{name}: missing fps; pass --source-fps explicitly")
    source_fps = float(source_fps_value)
    if not np.isfinite(source_fps) or source_fps <= 0:
        raise ValueError(f"{name}: fps must be positive, got {source_fps_value!r}")

    quat_norm = np.linalg.norm(root_quat_xyzw, axis=1)
    if np.any(quat_norm < 1e-8):
        bad_frame = int(np.flatnonzero(quat_norm < 1e-8)[0])
        raise ValueError(f"{name}: zero-length root quaternion at frame {bad_frame}")
    root_quat_xyzw = root_quat_xyzw / quat_norm[:, None]

    return root_pos, dof_mujoco, root_quat_xyzw, source_fps


def destination_times(num_frames: int, source_fps: float, target_fps: float) -> np.ndarray:
    if num_frames == 1:
        return np.zeros(1, dtype=np.float64)
    if np.isclose(source_fps, target_fps):
        return np.arange(num_frames, dtype=np.float64) / source_fps

    duration = (num_frames - 1) / source_fps
    # Match giga_brain_wbc.motion.torch_humanoid_batch.Humanoid_Batch:
    # torch.arange(0, duration, 1 / target_fps). The exclusive endpoint matters
    # because this produces exactly the frames seen by the training motion lib.
    return np.arange(0.0, duration, 1.0 / target_fps, dtype=np.float64)


def resample_linear(values: np.ndarray, source_fps: float, target_times: np.ndarray) -> np.ndarray:
    if len(values) == 1:
        return np.repeat(values, len(target_times), axis=0)
    source_times = np.arange(len(values), dtype=np.float64) / source_fps
    output = np.empty((len(target_times), values.shape[1]), dtype=np.float64)
    for column in range(values.shape[1]):
        output[:, column] = np.interp(target_times, source_times, values[:, column])
    return output


def resample_quaternion_xyzw(
    quaternions: np.ndarray, source_fps: float, target_times: np.ndarray
) -> np.ndarray:
    """Quaternion SLERP with sign continuity, using XYZW input/output."""
    if len(quaternions) == 1:
        return np.repeat(quaternions, len(target_times), axis=0)

    quaternions = quaternions.copy()
    for frame in range(1, len(quaternions)):
        if np.dot(quaternions[frame - 1], quaternions[frame]) < 0.0:
            quaternions[frame] *= -1.0

    source_times = np.arange(len(quaternions), dtype=np.float64) / source_fps
    left = np.searchsorted(source_times, target_times, side="right") - 1
    left = np.clip(left, 0, len(quaternions) - 2)
    right = left + 1
    interval = source_times[right] - source_times[left]
    alpha = ((target_times - source_times[left]) / interval)[:, None]

    q0 = quaternions[left]
    q1 = quaternions[right]
    dot = np.sum(q0 * q1, axis=1, keepdims=True)
    dot = np.clip(dot, -1.0, 1.0)
    angle = np.arccos(dot)
    sin_angle = np.sin(angle)

    near = np.abs(sin_angle[:, 0]) < 1e-8
    result = np.empty_like(q0)
    if np.any(~near):
        result[~near] = (
            np.sin((1.0 - alpha[~near]) * angle[~near]) / sin_angle[~near] * q0[~near]
            + np.sin(alpha[~near] * angle[~near]) / sin_angle[~near] * q1[~near]
        )
    if np.any(near):
        result[near] = (1.0 - alpha[near]) * q0[near] + alpha[near] * q1[near]

    return result / np.linalg.norm(result, axis=1, keepdims=True)


def write_csv(path: Path, header: list[str], values: np.ndarray) -> None:
    with path.open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(header)
        writer.writerows(values.tolist())


def convert_sequence(
    name: str,
    sequence: Mapping[str, Any],
    output_base: Path,
    target_fps: float,
    source_fps_override: float | None,
    output_name: str | None,
    overwrite: bool,
) -> Path:
    root_pos, dof_mujoco, quat_xyzw, source_fps = validate_sequence(
        name, sequence, source_fps_override
    )
    target_times = destination_times(len(dof_mujoco), source_fps, target_fps)

    root_pos = resample_linear(root_pos, source_fps, target_times)
    dof_mujoco = resample_linear(dof_mujoco, source_fps, target_times)
    quat_xyzw = resample_quaternion_xyzw(quat_xyzw, source_fps, target_times)

    # Training motion-lib stores MuJoCo/MJCF order. Deployment CSVs use
    # IsaacLab order.
    joint_pos = np.empty_like(dof_mujoco)
    joint_pos[:, MUJOCO_TO_ISAACLAB] = dof_mujoco

    if len(joint_pos) == 1:
        joint_vel = np.zeros_like(joint_pos)
    else:
        joint_vel = np.gradient(joint_pos, target_times, axis=0)

    # Training root_rot is XYZW; deployment body_quat.csv is WXYZ.
    root_quat_wxyz = quat_xyzw[:, [3, 0, 1, 2]]

    directory_name = name if output_name is None else output_name
    if (
        not directory_name
        or directory_name.startswith(".")
        or Path(directory_name).name != directory_name
    ):
        raise ValueError(f"invalid output motion name: {directory_name!r}")
    output_dir = output_base / directory_name
    if output_dir.exists():
        if not overwrite:
            raise FileExistsError(f"{output_dir} already exists; pass --overwrite to replace it")
        if output_dir.is_dir():
            shutil.rmtree(output_dir)
        else:
            output_dir.unlink()
    output_dir.mkdir(parents=True)

    write_csv(
        output_dir / "joint_pos.csv",
        [f"joint_{index}" for index in range(29)],
        joint_pos,
    )
    write_csv(
        output_dir / "joint_vel.csv",
        [f"joint_vel_{index}" for index in range(29)],
        joint_vel,
    )
    write_csv(output_dir / "body_pos.csv", ["body_0_x", "body_0_y", "body_0_z"], root_pos)
    write_csv(
        output_dir / "body_quat.csv",
        ["body_0_w", "body_0_x", "body_0_y", "body_0_z"],
        root_quat_wxyz,
    )

    duration = (len(sequence["dof"]) - 1) / source_fps if len(sequence["dof"]) > 1 else 0.0
    with (output_dir / "metadata.txt").open("w") as file:
        file.write(f"Metadata for: {directory_name}\n")
        file.write("==============================\n\n")
        file.write("Body part indexes:\n")
        file.write("[0]\n\n")
        file.write(f"Total timesteps: {len(joint_pos)}\n")
        file.write(f"Source FPS: {source_fps:g}\n")
        file.write(f"Playback FPS: {target_fps:g}\n")

    print(
        f"[OK] {name}: {len(sequence['dof'])} frames @ {source_fps:g} Hz -> "
        f"{len(joint_pos)} frames @ {target_fps:g} Hz "
        f"({duration:.3f} s)\n     {output_dir}"
    )
    return output_dir


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Convert G1 training motion-library PKLs to deployment reference CSV folders."
    )
    parser.add_argument("input", type=Path, help="Training motion-lib .pkl file")
    parser.add_argument(
        "--out-base",
        type=Path,
        default=Path(__file__).resolve().parents[3] / "reference" / "custom",
        help="Parent directory for motion folders (default: reference/custom in the repository)",
    )
    parser.add_argument(
        "--motion",
        action="append",
        help="Convert only this sequence name; repeat to select multiple sequences",
    )
    parser.add_argument(
        "--name",
        help="Override the output folder name (only valid when converting one sequence)",
    )
    parser.add_argument(
        "--source-fps",
        type=float,
        help="Override missing/incorrect fps stored in the PKL",
    )
    parser.add_argument(
        "--target-fps",
        type=float,
        default=50.0,
        help="Replay frame rate (default: 50, matching the deployment control loop)",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace an existing motion folder with the same name",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if not args.input.is_file():
        print(f"error: input file does not exist: {args.input}", file=sys.stderr)
        return 2
    if not np.isfinite(args.target_fps) or args.target_fps <= 0:
        print(f"error: --target-fps must be positive, got {args.target_fps}", file=sys.stderr)
        return 2

    try:
        sequences = extract_sequences(load_pkl(args.input), args.input.stem)
        if args.motion:
            missing = [name for name in args.motion if name not in sequences]
            if missing:
                raise KeyError(
                    f"motion(s) not found: {', '.join(missing)}; "
                    f"available: {', '.join(sequences)}"
                )
            sequences = {name: sequences[name] for name in args.motion}
        if args.name and len(sequences) != 1:
            raise ValueError("--name can only be used when exactly one sequence is selected")

        for name, sequence in sequences.items():
            convert_sequence(
                name=name,
                sequence=sequence,
                output_base=args.out_base,
                target_fps=args.target_fps,
                source_fps_override=args.source_fps,
                output_name=args.name,
                overwrite=args.overwrite,
            )
    except Exception as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
