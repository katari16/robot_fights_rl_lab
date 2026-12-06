"""Simulator-independent helpers for environment termination conditions."""

import torch

from giga_brain_wbc.envs.recovery.sampling import synthetic_episode_mask


def sample_tracking_termination_exemptions(
    reset_mode: torch.Tensor,
    nominal_probability: float,
    nominal_eligible: torch.Tensor | None = None,
) -> torch.Tensor:
    """Exempt all fallen resets and a random share of eligible nominal resets.

    Call once per reset and retain the result for the entire episode, shared by
    every tracking-error termination. Safety guards and timeouts do not use it.
    Recovery callers can pass ``nominal_eligible`` to exclude terrain motions;
    omitting it preserves the all-nominal behavior used by non-recovery modes.
    """
    if not 0.0 <= nominal_probability <= 1.0:
        raise ValueError("tracking_termination_exemption_probability must be between 0 and 1")
    synthetic = synthetic_episode_mask(reset_mode)
    if nominal_eligible is None:
        nominal_eligible = ~synthetic
    else:
        if nominal_eligible.shape != synthetic.shape or nominal_eligible.dtype != torch.bool:
            raise ValueError("nominal_eligible must be a boolean mask matching recovery reset modes")
        nominal_eligible = nominal_eligible.to(device=reset_mode.device) & ~synthetic
    if nominal_probability == 0.0:
        return synthetic
    if nominal_probability == 1.0:
        return synthetic | nominal_eligible
    nominal_draw = torch.rand(reset_mode.shape, device=reset_mode.device) < nominal_probability
    return synthetic | (nominal_eligible & nominal_draw)


def exceeds_reference_root_xy_distance(
    robot_root_pos_w: torch.Tensor,
    reference_root_pos_w: torch.Tensor,
    max_distance: float,
) -> torch.Tensor:
    """Return environments whose robot/reference root XY error exceeds the limit."""
    root_error_xy = robot_root_pos_w[..., :2] - reference_root_pos_w[..., :2]
    return torch.linalg.vector_norm(root_error_xy, dim=-1).gt(max_distance)
