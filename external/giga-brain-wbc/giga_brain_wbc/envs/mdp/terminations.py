"""Termination conditions for motion-tracking environments."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv

from isaaclab.assets import Articulation
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils import configclass
from isaaclab.utils.math import quat_error_magnitude

from giga_brain_wbc.envs.mdp.commands import TrackingCommand, _get_body_indexes
from giga_brain_wbc.envs.recovery.sampling import apply_recovery_episode_scope
from giga_brain_wbc.envs.mdp.termination_helpers import exceeds_reference_root_xy_distance


@configclass
class TerminationsCfg:
    """Termination terms for the MDP."""

    time_out = None
    anchor_pos = None
    anchor_pos_full = None
    anchor_ori = None
    anchor_ori_full = None
    ee_body_pos = None
    anchor_pos_xy = None
    foot_pos_xyz = None
    cumm_body_pos_error = None
    cumm_body_ori_error = None
    cumm_body_pos_error_local = None
    cumm_body_ori_error_local = None
    nonfinite_robot_state = None
    catastrophic_below_ground = None
    root_out_of_bounds = None


def nonfinite_robot_state(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg,
    command_name: str = "motion",
    recovery_episode_scope: str = "all",
) -> torch.Tensor:
    asset: Articulation = env.scene[asset_cfg.name]
    invalid = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
    for state in (
        asset.data.root_state_w,
        asset.data.joint_pos,
        asset.data.joint_vel,
        asset.data.body_state_w,
    ):
        invalid |= ~torch.isfinite(state).flatten(start_dim=1).all(dim=1)
    if recovery_episode_scope == "all":
        return invalid
    command: TrackingCommand = env.command_manager.get_term(command_name)
    return apply_recovery_episode_scope(
        invalid, command._reset_mode, recovery_episode_scope
    )


def catastrophic_below_ground(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg,
    minimum_body_height: float,
    command_name: str = "motion",
    recovery_episode_scope: str = "all",
) -> torch.Tensor:
    asset: Articulation = env.scene[asset_cfg.name]
    body_pos = asset.data.body_pos_w[:, asset_cfg.body_ids]
    relative_height = body_pos[..., 2] - env.scene.env_origins[:, None, 2]
    terminated = relative_height.lt(minimum_body_height).any(dim=1)
    if recovery_episode_scope == "all":
        return terminated
    command: TrackingCommand = env.command_manager.get_term(command_name)
    return apply_recovery_episode_scope(
        terminated, command._reset_mode, recovery_episode_scope
    )


def root_out_of_bounds(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg,
    max_distance: float,
    command_name: str = "motion",
    recovery_episode_scope: str = "all",
) -> torch.Tensor:
    """Terminate when the robot root drifts too far from the reference root in XY.

    Measuring the displacement relative to the reference keeps this safety guard
    independent of the motion dataset's global XY origin. This is important for
    clips whose valid reference trajectory is not centered on the environment
    origin.
    """
    asset: Articulation = env.scene[asset_cfg.name]
    command: TrackingCommand = env.command_manager.get_term(command_name)
    terminated = exceeds_reference_root_xy_distance(
        asset.data.root_pos_w,
        command.anchor_pos_w,
        max_distance,
    )
    if recovery_episode_scope == "all":
        return terminated
    return apply_recovery_episode_scope(
        terminated, command._reset_mode, recovery_episode_scope
    )


def _apply_tracking_termination_scope(
    terminated: torch.Tensor,
    command: TrackingCommand,
    recovery_episode_scope: str,
) -> torch.Tensor:
    """Apply the shared episode exemption to tracking errors only."""
    return apply_recovery_episode_scope(
        terminated, command._reset_mode, recovery_episode_scope
    ) & ~command._tracking_termination_exempt


def exceeded_anchor_pos_full(
    env: ManagerBasedRLEnv,
    command_name: str,
    threshold: float,
    recovery_episode_scope: str = "all",
) -> torch.Tensor:
    """Terminate if the full 3D anchor (root) position error exceeds a threshold.

    Compute the L2 norm between the reference and robot anchor positions in world
    frame and flag environments where the error exceeds ``threshold``.

    Args:
        env: The manager-based RL environment.
        command_name: Name of the tracking command term.
        threshold: Maximum allowed position error in meters.

    Returns:
        Boolean tensor of shape ``(num_envs,)``.
    """
    command: TrackingCommand = env.command_manager.get_term(command_name)
    pos_diff = command.anchor_pos_w - command.robot_anchor_pos_w
    terminated = pos_diff.norm(dim=1).gt(threshold)
    return _apply_tracking_termination_scope(
        terminated, command, recovery_episode_scope
    )


def exceeded_anchor_height(
    env: ManagerBasedRLEnv,
    command_name: str,
    threshold: float,
    threshold_adaptive: bool = False,
    down_threshold: float = 0.5,
    root_height_threshold: float = 1.0,
    recovery_episode_scope: str = "all",
) -> torch.Tensor:
    """Terminate if anchor Z-height error exceeds a threshold.

    When ``threshold_adaptive`` is True, use a looser ``down_threshold`` for
    environments whose reference root height is below ``root_height_threshold``
    (e.g. crouching or sitting motions).

    Args:
        env: The manager-based RL environment.
        command_name: Name of the tracking command term.
        threshold: Default maximum allowed height error in meters.
        threshold_adaptive: Enable per-env adaptive thresholding.
        down_threshold: Looser threshold applied when the reference root is low.
        root_height_threshold: Height below which ``down_threshold`` is used.

    Returns:
        Boolean tensor of shape ``(num_envs,)``.
    """
    command: TrackingCommand = env.command_manager.get_term(command_name)
    height_diff = (command.anchor_pos_w[:, 2] - command.robot_anchor_pos_w[:, 2]).abs()
    if threshold_adaptive:
        thresh = torch.full_like(height_diff, threshold)
        thresh[command.running_ref_root_height < root_height_threshold] = down_threshold
        terminated = height_diff.gt(thresh)
    else:
        terminated = height_diff.gt(threshold)
    return _apply_tracking_termination_scope(
        terminated, command, recovery_episode_scope
    )


def exceeded_anchor_ori(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg,
    command_name: str,
    threshold: float,
    recovery_episode_scope: str = "all",
) -> torch.Tensor:
    """Terminate if the squared anchor orientation error exceeds a threshold.

    Compute the full quaternion error magnitude between reference and robot
    anchor orientations, then compare the squared value against ``threshold``.

    Args:
        env: The manager-based RL environment.
        asset_cfg: Scene entity config (unused but required by termination API).
        command_name: Name of the tracking command term.
        threshold: Maximum allowed squared orientation error (radians^2).

    Returns:
        Boolean tensor of shape ``(num_envs,)``.
    """
    command: TrackingCommand = env.command_manager.get_term(command_name)
    angular_err = quat_error_magnitude(command.anchor_quat_w, command.robot_anchor_quat_w)
    terminated = angular_err.square().gt(threshold)
    return _apply_tracking_termination_scope(
        terminated, command, recovery_episode_scope
    )


def exceeded_body_pos(
    env: ManagerBasedRLEnv,
    command_name: str,
    threshold: float,
    body_names: list[str] | None = None,
    recovery_episode_scope: str = "all",
) -> torch.Tensor:
    """Terminate if any tracked body position error exceeds a distance threshold.

    Compare per-body world-frame positions between the reference motion and the
    robot, and terminate if *any* body exceeds ``threshold``.

    Args:
        env: The manager-based RL environment.
        command_name: Name of the tracking command term.
        threshold: Maximum allowed position error per body in meters.
        body_names: Optional list of body names to check. If ``None``, all
            tracked bodies from the command are used.

    Returns:
        Boolean tensor of shape ``(num_envs,)``.
    """
    command: TrackingCommand = env.command_manager.get_term(command_name)
    tracked = _get_body_indexes(command, body_names)
    pos_diff = command.body_pos_relative_w[:, tracked] - command.robot_body_pos_w[:, tracked]
    terminated = pos_diff.norm(dim=-1).gt(threshold).any(dim=-1)
    return _apply_tracking_termination_scope(
        terminated, command, recovery_episode_scope
    )


def exceeded_body_height(
    env: ManagerBasedRLEnv,
    command_name: str,
    threshold: float,
    threshold_adaptive: bool = False,
    down_threshold: float = 0.5,
    body_names: list[str] | None = None,
    root_height_threshold: float = 0.5,
    recovery_episode_scope: str = "all",
) -> torch.Tensor:
    """Terminate if any tracked body Z-height error exceeds a threshold.

    When ``threshold_adaptive`` is True, use a looser ``down_threshold`` for
    environments whose reference root height is below ``root_height_threshold``.

    Args:
        env: The manager-based RL environment.
        command_name: Name of the tracking command term.
        threshold: Default maximum allowed height error per body in meters.
        threshold_adaptive: Enable per-env adaptive thresholding.
        down_threshold: Looser threshold applied when the reference root is low.
        body_names: Optional list of body names to check. If ``None``, all
            tracked bodies from the command are used.
        root_height_threshold: Height below which ``down_threshold`` is used.

    Returns:
        Boolean tensor of shape ``(num_envs,)``.
    """
    command: TrackingCommand = env.command_manager.get_term(command_name)
    tracked = _get_body_indexes(command, body_names)
    height_err = (
        command.body_pos_relative_w[:, tracked, 2] - command.robot_body_pos_w[:, tracked, 2]
    ).abs()
    if threshold_adaptive:
        thresh = torch.full_like(height_err, threshold)
        thresh[command.running_ref_root_height < root_height_threshold] = down_threshold
        terminated = height_err.gt(thresh).any(dim=-1)
    else:
        terminated = height_err.gt(threshold).any(dim=-1)
    return _apply_tracking_termination_scope(
        terminated, command, recovery_episode_scope
    )


def tracking_time_out(env: ManagerBasedRLEnv, command_name: str) -> torch.Tensor:
    """Terminate when the motion clip has been fully played.

    Compare the elapsed simulation steps (including the motion start offset)
    against the total length of each environment's assigned motion clip.

    Args:
        env: The manager-based RL environment.
        command_name: Name of the tracking command term.

    Returns:
        Boolean tensor of shape ``(num_envs,)``.
    """
    command: TrackingCommand = env.command_manager.get_term(command_name)
    elapsed = command.time_steps + command.motion_start_time_steps + 1
    total = command.motion_lib.get_time_step_total(command.motion_ids)
    return elapsed >= total


