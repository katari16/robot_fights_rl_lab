"""Target-relative root-height/root-tilt gating for recovery rewards."""

from __future__ import annotations

from typing import NamedTuple

import torch


class RecoveryGateState(NamedTuple):
    height_error_m: torch.Tensor
    tilt_error_rad: torch.Tensor
    height_score: torch.Tensor
    tilt_score: torch.Tensor
    gate: torch.Tensor


def _quaternion_up_vector(quaternion_wxyz: torch.Tensor) -> torch.Tensor:
    """Rotate local +Z using normalized wxyz quaternions without simulator imports."""
    quaternion = quaternion_wxyz / torch.linalg.vector_norm(
        quaternion_wxyz, dim=-1, keepdim=True
    ).clamp_min(torch.finfo(quaternion_wxyz.dtype).eps)
    w, x, y, z = quaternion.unbind(dim=-1)
    return torch.stack(
        (
            2.0 * (x * z + w * y),
            2.0 * (y * z - w * x),
            1.0 - 2.0 * (x.square() + y.square()),
        ),
        dim=-1,
    )


def smooth_tolerance(
    error: torch.Tensor,
    inner_threshold: float,
    outer_threshold: float,
) -> torch.Tensor:
    """Return one inside ``inner``, zero outside ``outer``, with a smooth transition."""
    inner = float(inner_threshold)
    outer = float(outer_threshold)
    if inner < 0.0 or outer <= inner:
        raise ValueError(
            "Recovery thresholds must satisfy 0 <= inner_threshold < outer_threshold"
        )
    normalized = ((error - inner) / (outer - inner)).clamp(0.0, 1.0)
    return 1.0 - normalized.square() * (3.0 - 2.0 * normalized)


def root_height_tilt_errors(
    robot_root_pos_w: torch.Tensor,
    robot_root_quat_w: torch.Tensor,
    reference_root_pos_w: torch.Tensor,
    reference_root_quat_w: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute reference-relative height and yaw-invariant tilt errors."""
    if robot_root_pos_w.shape != reference_root_pos_w.shape:
        raise ValueError("Robot and reference root-position shapes differ")
    if robot_root_quat_w.shape != reference_root_quat_w.shape:
        raise ValueError("Robot and reference root-quaternion shapes differ")
    robot_up_w = _quaternion_up_vector(robot_root_quat_w)
    reference_up_w = _quaternion_up_vector(reference_root_quat_w)
    cosine = (robot_up_w * reference_up_w).sum(dim=-1).clamp(-1.0, 1.0)
    sine = torch.linalg.vector_norm(
        torch.linalg.cross(robot_up_w, reference_up_w), dim=-1
    )
    return (
        (robot_root_pos_w[..., 2] - reference_root_pos_w[..., 2]).abs(),
        torch.atan2(sine, cosine),
    )


def target_relative_recovery_gate(
    robot_root_pos_w: torch.Tensor,
    robot_root_quat_w: torch.Tensor,
    reference_root_pos_w: torch.Tensor,
    reference_root_quat_w: torch.Tensor,
    *,
    height_inner_m: float,
    height_outer_m: float,
    tilt_inner_rad: float,
    tilt_outer_rad: float,
) -> RecoveryGateState:
    height_error, tilt_error = root_height_tilt_errors(
        robot_root_pos_w,
        robot_root_quat_w,
        reference_root_pos_w,
        reference_root_quat_w,
    )
    height_score = smooth_tolerance(height_error, height_inner_m, height_outer_m)
    tilt_score = smooth_tolerance(tilt_error, tilt_inner_rad, tilt_outer_rad)
    return RecoveryGateState(
        height_error,
        tilt_error,
        height_score,
        tilt_score,
        height_score * tilt_score,
    )
