"""Simulator-independent exact-quota sampling helpers."""

from fractions import Fraction

import torch


def exact_ratio_cycle(
    probability: float,
    false_value: int | bool,
    true_value: int | bool,
    *,
    dtype: torch.dtype,
    device: torch.device,
) -> torch.Tensor:
    """Return a shuffled minimal cycle with the requested rational ratio."""
    if not 0.0 <= probability <= 1.0:
        raise ValueError("probability must be between zero and one")
    fraction = Fraction(str(probability)).limit_denominator(1000)
    values = torch.tensor([false_value, true_value], dtype=dtype, device=device)
    counts = torch.tensor(
        [fraction.denominator - fraction.numerator, fraction.numerator],
        dtype=torch.long,
        device=device,
    )
    cycle = torch.repeat_interleave(values, counts)
    return cycle[torch.randperm(len(cycle), device=device)]


def synthetic_episode_mask(reset_mode: torch.Tensor | None) -> torch.Tensor:
    """Return the per-environment mask for synthetic-reset episodes."""
    if reset_mode is None:
        raise RuntimeError("synthetic-scoped behavior requires recovery reset modes")
    if reset_mode.ndim != 1:
        raise ValueError("recovery reset modes must be a one-dimensional tensor")
    # RecoveryResetMode.SYNTHETIC is represented by one. Keeping this helper
    # simulator-independent avoids importing IsaacLab in focused tests.
    return reset_mode == 1


def recovery_episode_scope_mask(
    reset_mode: torch.Tensor | None,
    scope: str,
) -> torch.Tensor:
    """Return the per-environment mask for a recovery episode scope."""
    if scope not in ("all", "nominal", "synthetic"):
        raise ValueError(
            "recovery episode scope must be one of: all, nominal, synthetic"
        )
    synthetic = synthetic_episode_mask(reset_mode)
    if scope == "all":
        return torch.ones_like(synthetic)
    if scope == "synthetic":
        return synthetic
    return ~synthetic


def apply_recovery_episode_scope(
    value: torch.Tensor,
    reset_mode: torch.Tensor | None,
    scope: str,
) -> torch.Tensor:
    """Zero values outside the requested recovery episode scope."""
    mask = recovery_episode_scope_mask(reset_mode, scope).to(device=value.device)
    if mask.shape != value.shape:
        raise ValueError("recovery reset modes must match the per-environment value shape")
    return value * mask.to(dtype=value.dtype)


def restrict_recovery_gate_to_synthetic(
    gate: torch.Tensor,
    reset_mode: torch.Tensor | None,
    synthetic_only: bool,
) -> torch.Tensor:
    """Keep the recovery gate fully open outside synthetic-reset episodes."""
    if not synthetic_only:
        return gate
    synthetic = synthetic_episode_mask(reset_mode).to(device=gate.device)
    if synthetic.shape != gate.shape:
        raise ValueError("recovery reset modes must match the recovery gate shape")
    return torch.where(synthetic, gate, torch.ones_like(gate))


def consume_first_control_step_mask(
    skip_next: torch.Tensor,
    *,
    enabled: bool,
) -> torch.Tensor:
    """Consume and clear a per-environment first-post-reset exclusion mask."""
    if skip_next.ndim != 1 or skip_next.dtype != torch.bool:
        raise ValueError("skip_next must be a one-dimensional boolean tensor")
    eligible = ~skip_next if enabled else torch.ones_like(skip_next)
    skip_next.zero_()
    return eligible


def contact_force_reward_eligibility(
    skip_next: torch.Tensor,
    *,
    ignore_first_control_step: bool,
    reset_mode: torch.Tensor | None = None,
    synthetic_only: bool = False,
) -> torch.Tensor:
    """Combine the first-step exception with an optional synthetic-episode mask."""
    eligible = consume_first_control_step_mask(
        skip_next,
        enabled=ignore_first_control_step,
    )
    if not synthetic_only:
        return eligible
    episode_mask = synthetic_episode_mask(reset_mode).to(device=eligible.device)
    if episode_mask.shape != eligible.shape:
        raise ValueError("recovery reset modes must match the environment mask shape")
    return eligible & episode_mask
