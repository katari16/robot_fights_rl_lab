#!/usr/bin/env python3
"""Convert Bones-SEED G1 CSV motions into the motion_lib PKL format.

Bones-SEED publishes retargeted G1 motions as one CSV per clip with a ``Frame``
column, six root columns (``root_translateX/Y/Z`` in centimetres and
``root_rotateX/Y/Z`` in degrees), and 29 ``*_dof`` columns in radians when
loaded. This script writes the PKL layout consumed by
:class:`giga_brain_wbc.motion.motion_lib_robot.MotionLibRobot`:

``root_trans_offset`` (T, 3), ``root_rot`` (T, 4, xyzw), ``pose_aa``
(T, 30, 3), ``dof`` (T, 29), ``smpl_joints`` (T, 24, 3) and ``fps``.

Two input layouts are accepted:

1. One directory of flat CSVs (a single recording session).
2. A parent directory whose immediate children are session directories.

Usage::

    # Parent directory of session directories, one PKL per clip
    python -m giga_brain_wbc.scripts.convert_bones_csv_to_motion_lib \
        --input /path/to/bones_seed/g1/csv \
        --output data/data_flat \
        --fps 30 --fps_source 120 --individual --num_workers 16
"""

from __future__ import annotations

import argparse
import csv
import multiprocessing
import os
import sys
import warnings

import joblib
import numpy as np
from scipy.spatial import transform

NUM_DOF = 29
NUM_BODIES = 30  # pelvis + 29 actuated links

# G1 29-DOF rotation axes, in MJCF actuator order.
DOF_AXIS = np.array(
    [
        [0, 1, 0],
        [1, 0, 0],
        [0, 0, 1],
        [0, 1, 0],
        [0, 1, 0],
        [1, 0, 0],  # left leg
        [0, 1, 0],
        [1, 0, 0],
        [0, 0, 1],
        [0, 1, 0],
        [0, 1, 0],
        [1, 0, 0],  # right leg
        [0, 0, 1],
        [1, 0, 0],
        [0, 1, 0],  # waist
        [0, 1, 0],
        [1, 0, 0],
        [0, 0, 1],
        [0, 1, 0],
        [1, 0, 0],
        [0, 1, 0],
        [0, 0, 1],  # left arm
        [0, 1, 0],
        [1, 0, 0],
        [0, 0, 1],
        [0, 1, 0],
        [1, 0, 0],
        [0, 1, 0],
        [0, 0, 1],  # right arm
    ],
    dtype=np.float32,
)

# Expected Bones-SEED ``*_dof`` column order.
BONES_CSV_JOINT_NAMES = [
    "left_hip_pitch_joint_dof",
    "left_hip_roll_joint_dof",
    "left_hip_yaw_joint_dof",
    "left_knee_joint_dof",
    "left_ankle_pitch_joint_dof",
    "left_ankle_roll_joint_dof",
    "right_hip_pitch_joint_dof",
    "right_hip_roll_joint_dof",
    "right_hip_yaw_joint_dof",
    "right_knee_joint_dof",
    "right_ankle_pitch_joint_dof",
    "right_ankle_roll_joint_dof",
    "waist_yaw_joint_dof",
    "waist_roll_joint_dof",
    "waist_pitch_joint_dof",
    "left_shoulder_pitch_joint_dof",
    "left_shoulder_roll_joint_dof",
    "left_shoulder_yaw_joint_dof",
    "left_elbow_joint_dof",
    "left_wrist_roll_joint_dof",
    "left_wrist_pitch_joint_dof",
    "left_wrist_yaw_joint_dof",
    "right_shoulder_pitch_joint_dof",
    "right_shoulder_roll_joint_dof",
    "right_shoulder_yaw_joint_dof",
    "right_elbow_joint_dof",
    "right_wrist_roll_joint_dof",
    "right_wrist_pitch_joint_dof",
    "right_wrist_yaw_joint_dof",
]


def load_bones_csv(csv_path: str) -> dict:
    """Load one Bones-SEED CSV as joint positions and a root pose."""
    with open(csv_path, newline="", encoding="utf-8-sig") as handle:
        header = next(csv.reader(handle))
    column_index = {name: index for index, name in enumerate(header)}

    missing = [name for name in BONES_CSV_JOINT_NAMES if name not in column_index]
    if missing:
        raise ValueError(f"{csv_path} is missing joint columns: {missing}")
    for name in ("root_translateX", "root_translateY", "root_translateZ",
                 "root_rotateX", "root_rotateY", "root_rotateZ"):
        if name not in column_index:
            raise ValueError(f"{csv_path} is missing column {name}")

    values = np.loadtxt(csv_path, delimiter=",", skiprows=1, dtype=np.float64, ndmin=2)
    frames = values.shape[0]
    if frames < 2:
        raise ValueError(f"{csv_path} has fewer than two frames")

    root_pos = values[:, [column_index[name] for name in
                          ("root_translateX", "root_translateY", "root_translateZ")]]
    root_pos = (root_pos / 100.0).astype(np.float32)

    euler_deg = values[:, [column_index[name] for name in
                           ("root_rotateX", "root_rotateY", "root_rotateZ")]]
    root_quat_xyzw = transform.Rotation.from_euler(
        "xyz", euler_deg, degrees=True
    ).as_quat()
    root_quat_wxyz = root_quat_xyzw[:, [3, 0, 1, 2]]

    joint_pos = np.deg2rad(
        values[:, [column_index[name] for name in BONES_CSV_JOINT_NAMES]]
    ).astype(np.float32)

    body_pos_w = np.zeros((frames, 14, 3), dtype=np.float32)
    body_pos_w[:, 0, :] = root_pos
    body_quat_w = np.zeros((frames, 14, 4), dtype=np.float32)
    body_quat_w[:, :, 0] = 1.0
    body_quat_w[:, 0, :] = root_quat_wxyz

    return {
        "joint_pos": joint_pos,
        "body_pos_w": body_pos_w,
        "body_quat_w": body_quat_w,
    }


def convert_sequence(seq_data: dict, fps: int) -> dict:
    """Convert one Bones-SEED sequence into a motion_lib entry."""
    joint_pos = seq_data["joint_pos"]
    body_pos_w = seq_data["body_pos_w"]
    body_quat_w = seq_data["body_quat_w"]

    frames = joint_pos.shape[0]
    root_trans_offset = body_pos_w[:, 0, :].copy()
    root_quat_wxyz = body_quat_w[:, 0, :]
    root_quat_xyzw = root_quat_wxyz[:, [1, 2, 3, 0]]

    dof = joint_pos[:, :NUM_DOF]
    pose_aa = np.zeros((frames, NUM_BODIES, 3), dtype=np.float32)
    pose_aa[:, 1:NUM_BODIES, :] = DOF_AXIS[None, :, :] * dof[:, :, None]
    pose_aa[:, 0, :] = transform.Rotation.from_quat(root_quat_xyzw).as_rotvec()

    return {
        "root_trans_offset": root_trans_offset.astype(np.float32),
        "pose_aa": pose_aa.astype(np.float32),
        "dof": dof.astype(np.float32),
        "root_rot": root_quat_xyzw.astype(np.float32),
        "smpl_joints": np.zeros((frames, 24, 3), dtype=np.float32),
        "fps": fps,
    }


def downsample_sequence(entry: dict, fps_source: int, fps_target: int) -> dict:
    """Stride-downsample an entry when the source rate is a multiple of target."""
    if fps_source == fps_target:
        return entry
    stride = int(fps_source / fps_target)
    if stride <= 1:
        return entry
    return {
        key: value[::stride] for key, value in entry.items() if key != "fps"
    } | {"fps": fps_target}


def convert_csv(csv_path: str, fps: int, fps_source: int | None) -> dict:
    """Load and convert one CSV file."""
    entry = convert_sequence(load_bones_csv(csv_path), fps_source or fps)
    if fps_source and fps_source != fps:
        entry = downsample_sequence(entry, fps_source, fps)
    return entry


def process_single_csv(args_tuple) -> tuple[str, str]:
    """Convert one CSV into its own PKL. Used by the worker pool."""
    csv_path, motion_name, out_dir, fps, fps_source = args_tuple
    warnings.filterwarnings("ignore")

    out_path = os.path.join(out_dir, motion_name + ".pkl")
    if os.path.exists(out_path):
        return motion_name, "skipped"

    try:
        os.makedirs(out_dir, exist_ok=True)
        joblib.dump({motion_name: convert_csv(csv_path, fps, fps_source)}, out_path, compress=True)
        return motion_name, "converted"
    except Exception as error:  # noqa: BLE001 - report and keep the batch running
        return motion_name, f"failed: {error}"


def iter_csv_files(input_root: str) -> list[tuple[str, str]]:
    """Collect ``(csv_path, output_dir_suffix)`` pairs, mirroring the input tree."""
    tasks = []
    for root, _dirs, files in os.walk(input_root):
        for name in sorted(files):
            if name.endswith(".csv"):
                relative = os.path.relpath(root, input_root)
                if relative == ".":
                    relative = ""
                tasks.append((os.path.join(root, name), relative))
    return tasks


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Convert Bones-SEED G1 CSVs into motion_lib PKLs."
    )
    parser.add_argument("--input", required=True, help="Session directory or parent of session directories")
    parser.add_argument("--output", required=True, help="Output directory; one PKL per clip")
    parser.add_argument("--fps", type=int, default=30, help="Target FPS (default: 30)")
    parser.add_argument(
        "--fps_source",
        type=int,
        default=None,
        help="Source FPS; Bones-SEED CSVs are 120 FPS. Downsampled to --fps when set.",
    )
    parser.add_argument("--num_workers", type=int, default=8, help="Worker processes (default: 8)")
    parser.add_argument(
        "--individual",
        action="store_true",
        help="Keep this flag; one PKL per clip is the only supported output layout.",
    )
    args = parser.parse_args()

    if not os.path.isdir(args.input):
        parser.error(f"not a directory: {args.input}")
    if args.fps_source and args.fps_source != args.fps and args.fps_source % args.fps:
        parser.error("--fps_source must be an integer multiple of --fps")

    tasks = [
        (csv_path, os.path.splitext(os.path.basename(csv_path))[0], os.path.join(args.output, relative), args.fps, args.fps_source)
        for csv_path, relative in iter_csv_files(args.input)
    ]
    if not tasks:
        print(f"No CSV files found under {args.input}", file=sys.stderr)
        return 1

    os.makedirs(args.output, exist_ok=True)
    print(f"Converting {len(tasks)} CSVs with {args.num_workers} workers")
    print(f"Input root:  {args.input}")
    print(f"Output root: {args.output}")

    counts = {"converted": 0, "skipped": 0, "failed": 0}
    with multiprocessing.Pool(processes=args.num_workers) as pool:
        for index, (motion_name, status) in enumerate(
            pool.imap_unordered(process_single_csv, tasks), start=1
        ):
            kind = status if status in counts else "failed"
            counts[kind] += 1
            detail = "" if status in counts else f" ({status})"
            print(f"  [{index}/{len(tasks)}] [{kind}] {motion_name}{detail}")

    print(
        f"Done: {counts['converted']} converted, {counts['skipped']} skipped, "
        f"{counts['failed']} failed, {len(tasks)} total"
    )
    return 1 if counts["failed"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
