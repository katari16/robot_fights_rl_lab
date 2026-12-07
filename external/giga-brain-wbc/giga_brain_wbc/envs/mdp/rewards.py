"""Reward functions for the manager-based RL environment MDP."""

from __future__ import annotations

from typing import TYPE_CHECKING

from isaaclab.managers import ManagerTermBase, RewardTermCfg, SceneEntityCfg
from isaaclab.sensors import ContactSensor
from isaaclab.utils import configclass
from isaaclab.utils.math import (
    quat_apply,
    quat_error_magnitude,
    quat_inv,
    quat_mul,
)
import torch

from giga_brain_wbc.envs.mdp.commands import TrackingCommand, _get_body_indexes
from giga_brain_wbc.envs.recovery.sampling import apply_recovery_episode_scope, contact_force_reward_eligibility, synthetic_episode_mask

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


@configclass
class RewardsCfg:
    """Reward terms for the MDP."""

    tracking_anchor_pos = None
    tracking_anchor_ori = None
    tracking_anchor_pos_wide_z = None
    tracking_anchor_ori_wide = None
    tracking_relative_body_pos = None
    tracking_relative_body_ori = None
    tracking_relative_body_ori_weighted = None
    tracking_body_linvel = None
    tracking_body_angvel = None
    action_rate_l2 = None
    joint_limit = None
    undesired_contacts = None
    undesired_contacts_no_hands = None
    undesired_contacts_no_ankle_hand = None
    tracking_body_pos = None
    tracking_body_ori = None
    tracking_vr_3point_global = None
    tracking_vr_3point_local = None
    tracking_vr_3point_force = None
    tracking_vr_2wrists_ori_tight = None
    tracking_vr_2wrists_local_ori = None
    tracking_head_local_ori = None
    anti_shake_ang_vel = None
    tracking_vr_5point_local = None
    tracking_local_vr_2wrists_ori = None
    tracking_local_vr_feet = None
    motion_5point_local_pos = None
    feet_acc = None
    joint_velocity_excess_v4 = None
    contact_peak_force_excess = None
    is_terminated = None
    upright_penalty = None


def _gate_motion_tracking_reward(
    reward: torch.Tensor,
    command: TrackingCommand,
    recovery_gate: bool,
    control_step: int | None = None,
) -> torch.Tensor:
    if not recovery_gate:
        return reward
    if not command.recovery_gate_enabled:
        raise RuntimeError(
            "A reward requested recovery_gate=true, but the command gate is disabled"
        )
    if control_step is not None:
        command.refresh_recovery_gate_for_reward(control_step)
    return reward * command.recovery_gate


def tracking_anchor_pos_error(
    env: ManagerBasedRLEnv,
    command_name: str,
    std: float,
    recovery_gate: bool = False,
) -> torch.Tensor:
    """Compute anchor position tracking reward using a Gaussian kernel.

    Encourages the robot's anchor (root) position to match the reference motion anchor.

    Args:
        env: The environment.
        command_name: Name of the tracking command term.
        std: Standard deviation for the Gaussian kernel. Smaller values produce
            sharper falloff and stricter tracking.

    Returns:
        Reward tensor of shape (num_envs,) in [0, 1].
    """
    command: TrackingCommand = env.command_manager.get_term(command_name)
    diff = command.anchor_pos_w - command.robot_anchor_pos_w
    sq_dist = (diff * diff).sum(dim=-1)
    reward = torch.exp(-sq_dist / (std * std))
    return _gate_motion_tracking_reward(
        reward, command, recovery_gate, env.common_step_counter
    )


def tracking_anchor_ori_error(
    env: ManagerBasedRLEnv,
    command_name: str,
    std: float,
    recovery_gate: bool = False,
) -> torch.Tensor:
    """Compute anchor orientation tracking reward using a Gaussian kernel.

    Encourages the robot's anchor (root) orientation to match the reference motion anchor.

    Args:
        env: The environment.
        command_name: Name of the tracking command term.
        std: Standard deviation for the Gaussian kernel on the angular error.

    Returns:
        Reward tensor of shape (num_envs,) in [0, 1].
    """
    command: TrackingCommand = env.command_manager.get_term(command_name)
    angular_err = quat_error_magnitude(command.anchor_quat_w, command.robot_anchor_quat_w)
    reward = torch.exp(-angular_err.square() / (std * std))
    return _gate_motion_tracking_reward(
        reward, command, recovery_gate, env.common_step_counter
    )


def tracking_anchor_pos_cauchy_axes(
    env: ManagerBasedRLEnv,
    command_name: str,
    scale: float,
    axes: list[int],
    recovery_episode_scope: str = "all",
) -> torch.Tensor:
    """Broad reference-relative root-position reward on selected axes."""
    if scale <= 0.0:
        raise ValueError("Cauchy reward scale must be positive")
    if not axes or any(axis not in (0, 1, 2) for axis in axes):
        raise ValueError("axes must contain position-axis indices from {0, 1, 2}")
    command: TrackingCommand = env.command_manager.get_term(command_name)
    error = torch.linalg.vector_norm(
        (command.anchor_pos_w - command.robot_anchor_pos_w)[..., axes],
        dim=-1,
    )
    reward = 1.0 / (1.0 + (error / scale).square())
    return apply_recovery_episode_scope(
        reward, command._reset_mode, recovery_episode_scope
    )


def tracking_anchor_ori_cauchy(
    env: ManagerBasedRLEnv,
    command_name: str,
    scale: float,
    recovery_episode_scope: str = "all",
) -> torch.Tensor:
    """Broad reference-relative full root-orientation reward."""
    if scale <= 0.0:
        raise ValueError("Cauchy reward scale must be positive")
    command: TrackingCommand = env.command_manager.get_term(command_name)
    error = quat_error_magnitude(
        command.anchor_quat_w, command.robot_anchor_quat_w
    )
    reward = 1.0 / (1.0 + (error / scale).square())
    return apply_recovery_episode_scope(
        reward, command._reset_mode, recovery_episode_scope
    )


def tracking_local_vr_2wrists_ori_error(
    env: ManagerBasedRLEnv,
    command_name: str,
    std: float,
    body_names: list[str] | None = None,
    recovery_gate: bool = False,
) -> torch.Tensor:
    """Compute wrist orientation tracking reward in the anchor's local frame.

    Transform both reference and robot wrist orientations into the anchor (root)
    frame before computing the angular error. This makes the reward invariant to
    global root orientation.

    Args:
        env: The environment.
        command_name: Name of the tracking command term.
        std: Standard deviation for the Gaussian kernel on the angular error.
        body_names: List of wrist body names (must be provided).

    Returns:
        Reward tensor of shape (num_envs,) in [0, 1].
    """
    command: TrackingCommand = env.command_manager.get_term(command_name)
    assert body_names is not None, "body_names must be provided"
    body_indexes = _get_body_indexes(command, body_names)
    num_bodies = len(body_indexes)

    # reference motion
    ref_wrist_quat_w = command.body_quat_w[:, body_indexes]
    ref_anchor_quat_w = command.anchor_quat_w.view(env.num_envs, 1, 4).repeat(1, num_bodies, 1)
    ref_wrist_quat_local = quat_mul(quat_inv(ref_anchor_quat_w), ref_wrist_quat_w)

    # robot
    robot_wrist_quat_w = command.robot_body_quat_w[:, body_indexes]
    robot_anchor_quat_w = command.robot_anchor_quat_w.view(env.num_envs, 1, 4).repeat(
        1, num_bodies, 1
    )
    robot_wrist_quat_local = quat_mul(quat_inv(robot_anchor_quat_w), robot_wrist_quat_w)

    error = quat_error_magnitude(ref_wrist_quat_local, robot_wrist_quat_local) ** 2
    reward = torch.exp(-error.mean(-1) / std**2)
    return _gate_motion_tracking_reward(
        reward, command, recovery_gate, env.common_step_counter
    )




def tracking_local_vr_5point_error(
    env: ManagerBasedRLEnv,
    command_name: str,
    std: float,
    reward_point_body: list[str] | None = None,
    reward_point_body_offset: list[list[float]] | None = None,
    recovery_gate: bool = False,
):
    """Compute VR 5-point tracking reward in the anchor's local frame.

    Same approach as tracking_local_vr_3point_error but with 5 tracking points
    (e.g., 2 wrists + head + 2 feet). Supports optional override of the tracked
    body list and offsets for independent weighting of upper/lower body.

    Args:
        env: The environment.
        command_name: Name of the tracking command term.
        std: Standard deviation for the Gaussian kernel.
        reward_point_body: Optional override for tracked body names.
            If None, uses command.cfg.reward_point_body (original behavior).
        reward_point_body_offset: Optional override for body offsets.
            If None, uses command.cfg.reward_point_body_offset (original behavior).

    Returns:
        Reward tensor of shape (num_envs,) in [0, 1].
    """
    command: TrackingCommand = env.command_manager.get_term(command_name)

    # When no override, use the original pre-computed reward_point_body positions
    # which already include offsets from command.cfg.reward_point_body_offset
    if reward_point_body is None and reward_point_body_offset is None:
        bodies = command.cfg.reward_point_body
        ref_diff = command.reward_point_body_pos_w - command.anchor_pos_w[:, None, :]
        ref_root_quat = command.anchor_quat_w.view(env.num_envs, 1, 4).repeat(1, len(bodies), 1)
        ref_pos = quat_apply(quat_inv(ref_root_quat), ref_diff)
        robot_root_quat = command.robot_anchor_quat_w.view(env.num_envs, 1, 4).repeat(1, len(bodies), 1)
        robot_diff = command.robot_reward_point_body_pos_w - command.robot_anchor_pos_w[:, None, :]
        robot_pos = quat_apply(quat_inv(robot_root_quat), robot_diff)
    else:
        # Custom body tracking (e.g., feet-only tracking)
        bodies = reward_point_body if reward_point_body is not None else command.cfg.reward_point_body
        offsets = reward_point_body_offset if reward_point_body_offset is not None else command.cfg.reward_point_body_offset

        all_body_names = command.cfg.body_names
        body_indices = [all_body_names.index(name) for name in bodies]

        ref_body_pos_w = command.body_pos_w[:, body_indices]
        ref_diff = ref_body_pos_w - command.anchor_pos_w[:, None, :]
        ref_root_quat = command.anchor_quat_w.view(env.num_envs, 1, 4).repeat(1, len(bodies), 1)
        ref_pos = quat_apply(quat_inv(ref_root_quat), ref_diff)

        robot_body_pos_w = command.robot_body_pos_w[:, body_indices]
        robot_root_quat = command.robot_anchor_quat_w.view(env.num_envs, 1, 4).repeat(1, len(bodies), 1)
        robot_diff = robot_body_pos_w - command.robot_anchor_pos_w[:, None, :]
        robot_pos = quat_apply(quat_inv(robot_root_quat), robot_diff)

        if offsets is not None:
            offset_tensor = torch.tensor(offsets, device=env.device, dtype=ref_pos.dtype)
            ref_pos = ref_pos + offset_tensor[None, :, :]

    diff = robot_pos - ref_pos
    error = torch.sum(torch.square(diff), dim=-1)
    reward = torch.exp(-error.mean(-1) / std**2)
    return _gate_motion_tracking_reward(
        reward, command, recovery_gate, env.common_step_counter
    )


def tracking_relative_body_pos_error(
    env: ManagerBasedRLEnv,
    command_name: str,
    std: float,
    body_names: list[str] | None = None,
    recovery_gate: bool = False,
) -> torch.Tensor:
    """Compute body position tracking reward using anchor-relative reference positions.

    Use reference body positions that have been shifted to share the robot's anchor
    (root) position, so only the relative pose matters rather than absolute position.

    Args:
        env: The environment.
        command_name: Name of the tracking command term.
        std: Standard deviation for the Gaussian kernel.
        body_names: Subset of bodies to track. If None, uses all tracked bodies.

    Returns:
        Reward tensor of shape (num_envs,) in [0, 1].
    """
    command: TrackingCommand = env.command_manager.get_term(command_name)
    tracked = _get_body_indexes(command, body_names)
    pos_diff = command.body_pos_relative_w[:, tracked] - command.robot_body_pos_w[:, tracked]
    per_body_err = (pos_diff * pos_diff).sum(dim=-1)
    reward = torch.exp(-per_body_err.mean(dim=-1) / (std * std))
    return _gate_motion_tracking_reward(
        reward, command, recovery_gate, env.common_step_counter
    )


def tracking_relative_body_ori_error(
    env: ManagerBasedRLEnv,
    command_name: str,
    std: float,
    body_names: list[str] | None = None,
    recovery_gate: bool = False,
) -> torch.Tensor:
    """Compute body orientation tracking reward using anchor-relative reference orientations.

    Use reference body orientations that have been transformed to share the robot's
    anchor (root) orientation, making the reward invariant to global heading.

    Args:
        env: The environment.
        command_name: Name of the tracking command term.
        std: Standard deviation for the Gaussian kernel on the angular error.
        body_names: Subset of bodies to track. If None, uses all tracked bodies.

    Returns:
        Reward tensor of shape (num_envs,) in [0, 1].
    """
    command: TrackingCommand = env.command_manager.get_term(command_name)
    tracked = _get_body_indexes(command, body_names)
    angular_err = quat_error_magnitude(
        command.body_quat_relative_w[:, tracked],
        command.robot_body_quat_w[:, tracked],
    )
    reward = torch.exp(-angular_err.square().mean(dim=-1) / (std * std))
    return _gate_motion_tracking_reward(
        reward, command, recovery_gate, env.common_step_counter
    )


def tracking_body_linvel_error(
    env: ManagerBasedRLEnv,
    command_name: str,
    std: float,
    body_names: list[str] | None = None,
    recovery_gate: bool = False,
) -> torch.Tensor:
    """Compute body linear velocity tracking reward using a Gaussian kernel.

    Encourages tracked body linear velocities to match the reference motion.

    Args:
        env: The environment.
        command_name: Name of the tracking command term.
        std: Standard deviation for the Gaussian kernel.
        body_names: Subset of bodies to track. If None, uses all tracked bodies.

    Returns:
        Reward tensor of shape (num_envs,) in [0, 1].
    """
    command: TrackingCommand = env.command_manager.get_term(command_name)
    tracked = _get_body_indexes(command, body_names)
    vel_diff = command.body_lin_vel_w[:, tracked] - command.robot_body_lin_vel_w[:, tracked]
    per_body_err = (vel_diff * vel_diff).sum(dim=-1)
    reward = torch.exp(-per_body_err.mean(dim=-1) / (std * std))
    return _gate_motion_tracking_reward(
        reward, command, recovery_gate, env.common_step_counter
    )


def tracking_body_angvel_error(
    env: ManagerBasedRLEnv,
    command_name: str,
    std: float,
    body_names: list[str] | None = None,
    recovery_gate: bool = False,
) -> torch.Tensor:
    """Compute body angular velocity tracking reward using a Gaussian kernel.

    Encourages tracked body angular velocities to match the reference motion.

    Args:
        env: The environment.
        command_name: Name of the tracking command term.
        std: Standard deviation for the Gaussian kernel.
        body_names: Subset of bodies to track. If None, uses all tracked bodies.

    Returns:
        Reward tensor of shape (num_envs,) in [0, 1].
    """
    command: TrackingCommand = env.command_manager.get_term(command_name)
    tracked = _get_body_indexes(command, body_names)
    vel_diff = command.body_ang_vel_w[:, tracked] - command.robot_body_ang_vel_w[:, tracked]
    per_body_err = (vel_diff * vel_diff).sum(dim=-1)
    reward = torch.exp(-per_body_err.mean(dim=-1) / (std * std))
    return _gate_motion_tracking_reward(
        reward, command, recovery_gate, env.common_step_counter
    )


def anti_shake_ang_vel_l2(
    env: ManagerBasedRLEnv,
    command_name: str,
    threshold: float = 1.5,
    body_names: list[str] | None = None,
) -> torch.Tensor:
    """Penalize excessive angular velocity on selected bodies with a deadzone.

    Discourage high-frequency jitter on small links (wrists, head) while allowing
    normal intentional motion within the threshold. Speeds below the threshold
    incur zero penalty.

    Args:
        env: The environment.
        command_name: Name of the tracking command term.
        threshold: Angular velocity deadzone (rad/s). No penalty below this.
        body_names: Bodies to penalize. If None, uses all tracked bodies.

    Returns:
        Penalty tensor of shape (num_envs,). Positive values (use negative weight).
    """
    command: TrackingCommand = env.command_manager.get_term(command_name)
    body_indexes = _get_body_indexes(command, body_names)
    # [E, B, 3]
    ang_vel = command.robot_body_ang_vel_w[:, body_indexes]
    # magnitude per body: [E, B]
    speed = torch.linalg.norm(ang_vel, dim=-1)
    # deadzone then square: [E, B]
    excess = torch.relu(speed - threshold)
    penalty = (excess * excess).mean(dim=-1)
    return penalty


def two_tier_excess_cost_per_channel(
    magnitude: torch.Tensor,
    soft_thresholds: torch.Tensor,
    hard_thresholds: torch.Tensor,
    *,
    huber_delta: float = 0.25,
    hard_cost: float = 2.0,
    transition_fraction: float = 0.0,
) -> torch.Tensor:
    """Dead-zone + Huber soft tier with a bounded hard-threshold cost."""
    if soft_thresholds.shape != hard_thresholds.shape or soft_thresholds.ndim != 1:
        raise ValueError("Soft and hard thresholds must be equal-length vectors")
    if magnitude.shape[-1] != soft_thresholds.numel():
        raise ValueError("Threshold count must match magnitude channels")
    if (soft_thresholds <= 0).any() or (hard_thresholds <= soft_thresholds).any():
        raise ValueError("Thresholds must satisfy 0 < soft < hard")
    if huber_delta <= 0 or hard_cost <= 0:
        raise ValueError("huber_delta and hard_cost must be positive")
    if not 0.0 <= transition_fraction < 1.0:
        raise ValueError("transition_fraction must be in [0, 1)")

    soft = soft_thresholds.to(device=magnitude.device, dtype=magnitude.dtype)
    hard = hard_thresholds.to(device=magnitude.device, dtype=magnitude.dtype)
    normalized = torch.relu((magnitude.abs() - soft) / (hard - soft))
    soft_cost = torch.where(
        normalized <= huber_delta,
        0.5 * normalized.square() / huber_delta,
        normalized - 0.5 * huber_delta,
    )
    if transition_fraction:
        blend = (
            (normalized - (1.0 - transition_fraction)) / transition_fraction
        ).clamp(0.0, 1.0)
        blend = blend.square() * (3.0 - 2.0 * blend)
        soft_cost = torch.lerp(
            soft_cost, torch.full_like(soft_cost, hard_cost), blend
        )
    return torch.where(magnitude.abs() >= hard, hard_cost, soft_cost)


class JointVelocityTwoTier(ManagerTermBase):
    """Sum calibrated soft/hard-tier costs over joints."""

    def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        self.asset_cfg: SceneEntityCfg = cfg.params["asset_cfg"]
        asset = env.scene[self.asset_cfg.name]
        if isinstance(self.asset_cfg.joint_ids, slice):
            names = list(asset.joint_names[self.asset_cfg.joint_ids])
        else:
            names = [
                asset.joint_names[index] for index in self.asset_cfg.joint_ids
            ]
        self.soft_thresholds = self._threshold_tensor(
            cfg.params["soft_thresholds"], names, "soft", env.device
        )
        self.hard_thresholds = self._threshold_tensor(
            cfg.params["hard_thresholds"], names, "hard", env.device
        )
        if (self.hard_thresholds <= self.soft_thresholds).any():
            raise ValueError("Every hard joint threshold must exceed its soft threshold")

    @staticmethod
    def _threshold_tensor(thresholds, names, label, device):
        missing = [name for name in names if name not in thresholds]
        if missing:
            raise ValueError(f"Missing {label} joint thresholds for: {missing}")
        return torch.tensor(
            [float(thresholds[name]) for name in names],
            dtype=torch.float32,
            device=device,
        )

    def __call__(
        self,
        env: ManagerBasedRLEnv,
        soft_thresholds,
        hard_thresholds,
        asset_cfg,
        huber_delta=0.25,
        hard_cost=2.0,
        transition_fraction=0.0,
        synthetic_only=False,
        command_name="motion",
    ):
        del soft_thresholds, hard_thresholds, asset_cfg
        velocity = env.scene[self.asset_cfg.name].data.joint_vel[
            :, self.asset_cfg.joint_ids
        ]
        cost = two_tier_excess_cost_per_channel(
            velocity,
            self.soft_thresholds,
            self.hard_thresholds,
            huber_delta=huber_delta,
            hard_cost=hard_cost,
            transition_fraction=transition_fraction,
        ).sum(dim=-1)
        if synthetic_only:
            command: TrackingCommand = env.command_manager.get_term(command_name)
            episode_mask = synthetic_episode_mask(
                getattr(command, "_reset_mode", None)
            ).to(device=cost.device)
            if episode_mask.shape != cost.shape:
                raise ValueError(
                    "recovery reset modes must match the joint-velocity cost shape"
                )
            cost = cost * episode_mask.to(dtype=cost.dtype)
        return cost


class ContactPeakForceTwoTier(ManagerTermBase):
    """Sum calibrated peak-force costs and skip the first post-reset force step."""

    def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        self.sensor_cfg: SceneEntityCfg = cfg.params["sensor_cfg"]
        sensor: ContactSensor = env.scene.sensors[self.sensor_cfg.name]
        if isinstance(self.sensor_cfg.body_ids, slice):
            names = list(sensor.body_names[self.sensor_cfg.body_ids])
        else:
            names = [
                sensor.body_names[index] for index in self.sensor_cfg.body_ids
            ]
        self.soft_thresholds = JointVelocityTwoTier._threshold_tensor(
            cfg.params["soft_thresholds"], names, "soft peak-force", env.device
        )
        self.hard_thresholds = JointVelocityTwoTier._threshold_tensor(
            cfg.params["hard_thresholds"], names, "hard peak-force", env.device
        )
        if (self.hard_thresholds <= self.soft_thresholds).any():
            raise ValueError("Every hard force threshold must exceed its soft threshold")
        self._skip_next = torch.ones(
            env.num_envs,
            dtype=torch.bool,
            device=sensor.data.net_forces_w_history.device,
        )

    def __call__(
        self,
        env: ManagerBasedRLEnv,
        soft_thresholds,
        hard_thresholds,
        sensor_cfg,
        huber_delta=0.25,
        hard_cost=2.0,
        transition_fraction=0.0,
        ignore_first_control_step=True,
        synthetic_only=False,
        command_name="motion",
    ):
        del soft_thresholds, hard_thresholds, sensor_cfg
        sensor: ContactSensor = env.scene.sensors[self.sensor_cfg.name]
        force_history = sensor.data.net_forces_w_history[
            :, :, self.sensor_cfg.body_ids
        ]
        peak_force = torch.linalg.vector_norm(force_history, dim=-1).max(dim=1).values
        cost = two_tier_excess_cost_per_channel(
            peak_force,
            self.soft_thresholds,
            self.hard_thresholds,
            huber_delta=huber_delta,
            hard_cost=hard_cost,
            transition_fraction=transition_fraction,
        ).sum(dim=-1)
        reset_mode = None
        if synthetic_only:
            command: TrackingCommand = env.command_manager.get_term(command_name)
            reset_mode = getattr(command, "_reset_mode", None)
        eligible = contact_force_reward_eligibility(
            self._skip_next,
            ignore_first_control_step=ignore_first_control_step,
            reset_mode=reset_mode,
            synthetic_only=synthetic_only,
        )
        return cost * eligible.to(dtype=cost.dtype)

    def reset(self, env_ids: torch.Tensor | slice) -> None:
        if isinstance(env_ids, slice):
            self._skip_next[env_ids] = True
        else:
            self._skip_next[env_ids.to(device=self._skip_next.device)] = True
