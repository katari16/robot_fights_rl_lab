"""Simulator-independent helpers for adaptive sampling."""

import torch


def select_adaptive_sampling_step_context(
    reset_mask: torch.Tensor,
    current_motion_ids: torch.Tensor,
    current_motion_time_steps: torch.Tensor,
    step_motion_ids: torch.Tensor,
    step_motion_time_steps: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Use pre-reset command state for transitions that completed an episode."""
    reset_mask = reset_mask.to(device=current_motion_ids.device, dtype=torch.bool)
    motion_ids = torch.where(reset_mask, step_motion_ids, current_motion_ids)
    motion_time_steps = torch.where(
        reset_mask,
        step_motion_time_steps,
        current_motion_time_steps,
    )
    return motion_ids, motion_time_steps
