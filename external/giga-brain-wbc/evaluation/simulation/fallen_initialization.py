"""Deterministic fallen-pose initialization for recovery benchmarks."""

from __future__ import annotations
import math
from dataclasses import asdict, dataclass

import numpy as np
from scipy.spatial.transform import Rotation

FALLEN_POSE_NAMES = ("front", "side", "back")
FALLEN_ROOT_HEIGHT_M = 0.3
_FALLEN_SEED_SALT = 0x46414C4C454E
G1_BENCHMARK_RESET_JOINT_POSITIONS = np.asarray(
    [
        -0.312,
        0.0,
        0.0,
        0.669,
        -0.363,
        0.0,
        -0.312,
        0.0,
        0.0,
        0.669,
        -0.363,
        0.0,
        0.0,
        0.0,
        0.0,
        0.2,
        0.2,
        0.0,
        0.6,
        0.0,
        0.0,
        0.0,
        0.2,
        -0.2,
        0.0,
        0.6,
        0.0,
        0.0,
        0.0,
    ],
    dtype=np.float64,
)
G1_BENCHMARK_RESET_JOINT_POSITIONS.setflags(write=False)


@dataclass(frozen=True)
class FallenInitialization:
    requested_ratio: float
    applied: bool
    pose: str | None
    side: str | None
    root_height_above_ground_m: float | None
    root_world_height_m: float | None
    estimated_ground_height_m: float | None
    seed: int

    def as_dict(self) -> dict:
        return asdict(self)


def validate_fallen_init_ratio(ratio: float) -> float:
    ratio = float(ratio)
    if not math.isfinite(ratio) or not 0.0 <= ratio <= 1.0:
        raise ValueError("fallen_init_ratio must be finite and in [0, 1]")
    return ratio


def apply_fallen_initialization(
    init_qpos: np.ndarray,
    joint_qpos_indices: np.ndarray,
    reset_joint_positions: np.ndarray,
    ratio: float,
    seed: int,
    *,
    root_height_m: float = FALLEN_ROOT_HEIGHT_M,
    ground_height_m: float = 0.0,
) -> tuple[np.ndarray, FallenInitialization]:
    """Sample and apply a reproducible front/side/back fallen reset pose."""

    ratio = validate_fallen_init_ratio(ratio)
    if not math.isfinite(root_height_m) or root_height_m <= 0.0:
        raise ValueError("root_height_m must be finite and positive")
    if not math.isfinite(ground_height_m):
        raise ValueError("ground_height_m must be finite")

    qpos = np.asarray(init_qpos, dtype=np.float64).copy()
    joint_indices = np.asarray(joint_qpos_indices, dtype=np.int64)
    reset_positions = np.asarray(reset_joint_positions, dtype=np.float64)
    if qpos.ndim != 1 or qpos.size < 7:
        raise ValueError("init_qpos must be a one-dimensional free-joint state")
    if joint_indices.shape != reset_positions.shape:
        raise ValueError("joint indices and reset positions must have matching shapes")

    rng = np.random.default_rng(int(seed) ^ _FALLEN_SEED_SALT)
    applied = bool(rng.random() < ratio)
    if not applied:
        return qpos, FallenInitialization(ratio, False, None, None, None, None, None, int(seed))

    pose = FALLEN_POSE_NAMES[int(rng.integers(len(FALLEN_POSE_NAMES)))]
    side = None
    if pose == "front":
        tilt = Rotation.from_euler("y", 0.5 * np.pi)
    elif pose == "back":
        tilt = Rotation.from_euler("y", -0.5 * np.pi)
    else:
        side = "left" if bool(rng.integers(2)) else "right"
        roll = -0.5 * np.pi if side == "left" else 0.5 * np.pi
        tilt = Rotation.from_euler("x", roll)

    original = Rotation.from_quat(qpos[[4, 5, 6, 3]])
    yaw = original.as_euler("xyz")[2]
    fallen = Rotation.from_euler("z", yaw) * tilt
    qpos[2] = ground_height_m + root_height_m
    qpos[3:7] = fallen.as_quat()[[3, 0, 1, 2]]
    qpos[joint_indices] = reset_positions
    return qpos, FallenInitialization(
        ratio,
        True,
        pose,
        side,
        float(root_height_m),
        float(qpos[2]),
        float(ground_height_m),
        int(seed),
    )
