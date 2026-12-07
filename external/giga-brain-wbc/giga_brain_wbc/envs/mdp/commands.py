"""Motion tracking command terms for humanoid whole-body control RL environments."""

from __future__ import annotations

from collections.abc import Sequence
import copy
import dataclasses
import glob
import os
from typing import TYPE_CHECKING

import easydict
from isaaclab.assets import Articulation
from isaaclab.managers import CommandTerm, CommandTermCfg
from isaaclab.markers import VisualizationMarkers, VisualizationMarkersCfg
from isaaclab.markers.config import DEFORMABLE_TARGET_MARKER_CFG
import isaaclab.sim as sim_utils
from isaaclab.utils import configclass
from isaaclab.utils.math import (
    matrix_from_quat,
    quat_apply,
    quat_apply_yaw,
    quat_error_magnitude,
    quat_from_euler_xyz,
    quat_inv,
    quat_mul,
    sample_uniform,
    subtract_frame_transforms,
)
import numpy as np
import torch

from giga_brain_wbc.utils import joints as joint_utils
from giga_brain_wbc.envs.recovery.reset import (
    RecoveryResetMode,
    RecoveryResetSampler,
)
from giga_brain_wbc.geometry import rotations
from giga_brain_wbc.learning.utils import common
from giga_brain_wbc.utils import order_converter
from giga_brain_wbc.geometry import torch_transform
from giga_brain_wbc.motion.sampling import select_adaptive_sampling_step_context
from giga_brain_wbc.motion import motion_lib_robot
from giga_brain_wbc.envs.recovery.gate import target_relative_recovery_gate
from giga_brain_wbc.envs.recovery.sampling import restrict_recovery_gate_to_synthetic
from giga_brain_wbc.envs.mdp.termination_helpers import sample_tracking_termination_exemptions

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv

@configclass
class CommandsCfg:
    """Command specifications for the MDP."""

    motion = None

class TrackingCommand(CommandTerm):
    """Serve G1 reference trajectories, masks, and recovery resets to the environment."""

    cfg: TrackingCommandCfg

    def __init__(
        self, cfg: TrackingCommandCfg, env: ManagerBasedRLEnv, max_num_load_motions: int = None  # noqa: RUF013
    ):
        """Load motions and initialize joint mappings and reference windows."""
        super().__init__(cfg, env)

        self.is_evaluating = False
        self._force_motion_resample_once = False
        self.cmd_body_names = self.cfg.body_names
        self.robot: Articulation = env.scene[cfg.asset_name]
        mapping_resolver = getattr(env.cfg, "robot_mapping_resolver", None)
        if mapping_resolver is not None:
            env.cfg.isaaclab_to_mujoco_mapping = mapping_resolver(
                self.robot.joint_names, self.robot.body_names
            )
        self.policy_joint_indices = slice(None)
        if cfg.policy_joint_names is not None:
            self.policy_joint_indices = [self.robot.joint_names.index(name) for name in cfg.policy_joint_names]
        self.physical_root_body_index = None
        if cfg.physical_root_body is not None:
            self.physical_root_body_index = self.robot.body_names.index(cfg.physical_root_body)
            if self.physical_root_body_index != 0:
                raise ValueError("physical_root_body must be the articulation's free root at index 0")
        self.robot_anchor_body_index = self.robot.body_names.index(self.cfg.anchor_body)
        self.motion_anchor_body_index = self.cfg.body_names.index(self.cfg.anchor_body)
        self.vr_3point_body_indices = [
            self.robot.body_names.index(name) for name in self.cfg.vr_3point_body
        ]
        self.vr_3point_body_indices_motion = [
            self.cfg.body_names.index(name) for name in self.cfg.vr_3point_body
        ]
        self.vr_3point_body_offsets = (
            torch.tensor(self.cfg.vr_3point_body_offset, dtype=torch.float32, device=self.device)
            .view(1, -1, 3)
            .repeat(self.num_envs, 1, 1)
        )

        self.reward_point_body_indices = [
            self.robot.body_names.index(name) for name in self.cfg.reward_point_body
        ]
        self.reward_point_body_offsets = (
            torch.tensor(self.cfg.reward_point_body_offset, dtype=torch.float32, device=self.device)
            .view(1, -1, 3)
            .repeat(self.num_envs, 1, 1)
        )
        self.reward_point_body_indices_motion = [
            self.cfg.body_names.index(name) for name in self.cfg.reward_point_body
        ]

        self.down_dir = (
            torch.tensor([0.0, 0.0, -1.0], dtype=torch.float32, device=self.device)
            .view(1, -1)
            .repeat(self.num_envs, 1)
        )
        self.body_indexes = torch.tensor(
            self.robot.find_bodies(self.cfg.body_names, preserve_order=True)[0],
            dtype=torch.long,
            device=self.device,
        )

        isaac_lab_joints = env.cfg.isaaclab_to_mujoco_mapping["isaaclab_joints"]

        self.isaaclab_to_mujoco_dof = env.cfg.isaaclab_to_mujoco_mapping["isaaclab_to_mujoco_dof"]
        self.mujoco_to_isaaclab_dof = env.cfg.isaaclab_to_mujoco_mapping["mujoco_to_isaaclab_dof"]
        self.lower_joint_indices_mujoco = list(range(12))
        self.lower_joint_isaaclab_indices = [
            self.isaaclab_to_mujoco_dof[i] for i in self.lower_joint_indices_mujoco
        ]
        if cfg.lower_body_joint_names is not None:
            self.lower_joint_isaaclab_indices = [
                self.robot.joint_names.index(name) for name in cfg.lower_body_joint_names
            ]
            self.lower_joint_indices_mujoco = [
                self.mujoco_to_isaaclab_dof[i] for i in self.lower_joint_isaaclab_indices
            ]
        self.isaaclab_to_mujoco_body = env.cfg.isaaclab_to_mujoco_mapping["isaaclab_to_mujoco_body"]
        self.mujoco_to_isaaclab_body = env.cfg.isaaclab_to_mujoco_mapping["mujoco_to_isaaclab_body"]
        self.running_ref_root_height = torch.zeros(
            self.num_envs, dtype=torch.float, device=self.device
        )
        self.body_indexes_data = [isaac_lab_joints.index(name) for name in self.cfg.body_names]
        if self.cfg.motion_lib_cfg is not None:
            motion_lib_cfg = easydict.EasyDict(self.cfg.motion_lib_cfg)
        else:
            motion_lib_cfg = easydict.EasyDict(
                {
                    "motion_file": self.cfg.motion_file,
                    "asset": {
                        "assetRoot": "giga_brain_wbc/assets/g1/mjcf/",
                        "assetFileName": "g1_29dof_rev_1_0.xml",
                        "urdfFileName": "",
                    },
                    "extend_config": [],
                    "target_fps": 50,
                    "multi_thread": True,
                    "filter_motion_keys": self.cfg.filter_motion_keys,
                }
            )
        terrain_type_sampling_cfg = motion_lib_cfg.get("terrain_type_sampling", None)
        env_config = getattr(env.cfg, "config", {})
        motion_terrain_root = None
        if isinstance(env_config, dict):
            motion_terrain_root = env_config.get("motion_terrain_root", None)
        elif hasattr(env_config, "get"):
            motion_terrain_root = env_config.get("motion_terrain_root", None)
        if terrain_type_sampling_cfg is not None and motion_terrain_root is not None:
            terrain_type_sampling_cfg = easydict.EasyDict(terrain_type_sampling_cfg)
            terrain_type_sampling_cfg["terrain_root"] = motion_terrain_root
            motion_lib_cfg["terrain_type_sampling"] = terrain_type_sampling_cfg
        # Only override filter_motion_keys if explicitly set at command level
        # (don't overwrite the value from motion_lib_cfg if it exists there)
        filter_keys = self.cfg.filter_motion_keys
        if filter_keys is None:
            filter_keys = motion_lib_cfg.get("filter_motion_keys", None)

        motion_lib_cfg.update(
            {
                "mujoco_to_isaaclab_dof": self.mujoco_to_isaaclab_dof,
                "mujoco_to_isaaclab_body": self.mujoco_to_isaaclab_body,
                "isaaclab_to_mujoco_dof": self.isaaclab_to_mujoco_dof,
                "isaaclab_to_mujoco_body": self.isaaclab_to_mujoco_body,
                "body_indexes": self.body_indexes,
                "body_indexes_data": self.body_indexes_data,
                "anchor_body_idx_full": self.robot_anchor_body_index,
                "filter_motion_keys": filter_keys,
                "lower_joint_indices_mujoco": self.lower_joint_indices_mujoco,
                "cat_upper_body_poses": self.cfg.cat_upper_body_poses,
                "cat_upper_body_poses_prob": self.cfg.cat_upper_body_poses_prob,
                "randomize_heading": self.cfg.randomize_heading,
                "freeze_frame_aug": self.cfg.freeze_frame_aug,
                "freeze_frame_aug_prob": self.cfg.freeze_frame_aug_prob,
                "randomize_wrist_poses": self.cfg.randomize_wrist_poses,
                "randomize_wrist_prob": self.cfg.randomize_wrist_prob,
                "randomize_wrist_std": self.cfg.randomize_wrist_std,
            }
        )

        self.motion_lib = motion_lib_robot.MotionLibRobot(
            motion_lib_cfg, self.num_envs, self.device
        )
        if max_num_load_motions is None:
            max_num_load_motions = cfg.max_num_load_motions
        if max_num_load_motions is None:
            self.max_num_load_motions = min(
                self.num_envs,
                1024,
                self.motion_lib.get_num_batch_eligible_motions(),
            )
        else:
            self.max_num_load_motions = max_num_load_motions
        self.motion_lib.load_motions_for_training(max_num_seqs=self.max_num_load_motions)
        self.use_adaptive_sampling = self.motion_lib.use_adaptive_sampling

        # Setup DOF mapping for handling mismatch between motion library and robot

        self.robot_num_dof = self.robot.num_joints
        self.motion_lib_num_dof = self.cfg.motion_lib_num_dof
        if self.motion_lib_num_dof is None:
            self.motion_lib_num_dof = self.robot_num_dof

        self.extra_num_dof = self.robot_num_dof - self.motion_lib_num_dof
        self.has_dof_mismatch = self.extra_num_dof > 0

        if self.has_dof_mismatch:
            self.body_joint_indices = joint_utils.get_body_joint_indices(self.robot)
            self.extra_joint_indices = joint_utils.get_hand_joint_indices(self.robot)
            self.extra_default_positions = torch.tensor(
                self.cfg.hand_default_positions or [0.0] * self.extra_num_dof,
                dtype=torch.float32,
                device=self.device,
            )
            self.extra_default_velocities = torch.tensor(
                self.cfg.hand_default_velocities or [0.0] * self.extra_num_dof,
                dtype=torch.float32,
                device=self.device,
            )

        # Step 1: Select which motions to use
        if getattr(self.cfg, "sample_unique_motions", False):
            # Sample without replacement - each env gets a unique motion
            num_available = len(self.motion_lib._curr_motion_ids)  # noqa: SLF001
            if self.num_envs > num_available:
                raise ValueError(
                    f"sample_unique_motions=True requires num_envs ({self.num_envs}) <= "
                    f"num_available_motions ({num_available})"
                )
            perm = torch.randperm(num_available, device=self.device)[: self.num_envs]
            self.motion_ids = perm
            print(  # noqa: T201
                f"[TrackingCommand] Sampled {self.num_envs} unique motions (no duplicates)"
            )
        else:
            # Random sampling (can have duplicates)
            self.motion_ids = self.motion_lib.sample_motions(self.num_envs)

        # Step 2: Sample start time steps for selected motions
        self.motion_start_time_steps = self.motion_lib.sample_time_steps(
            self.motion_ids, truncate_time=None
        )

        # # Debug: print motion assignments
        # motion_keys = self.motion_lib._motion_data_keys
        # for env_id in range(self.num_envs):
        #     motion_id = int(self.motion_ids[env_id].item())
        #     motion_key = motion_keys[motion_id]
        #     print(f"env {env_id}: motion_id={motion_id}, motion_key={motion_key}")

        # Step 3: Override start time steps if configured
        if self.cfg.sample_from_n_initial_frames is not None:
            # Sample uniformly from first N frames
            n_frames = self.cfg.sample_from_n_initial_frames
            self.motion_start_time_steps = torch.randint(
                0,
                n_frames,
                (self.num_envs,),
                dtype=self.motion_start_time_steps.dtype,
                device=self.device,
            )
        elif self.cfg.start_from_first_frame:
            self.motion_start_time_steps.zero_()
        self.motion_num_steps = self.motion_lib.get_motion_num_steps(self.motion_ids)

        self.time_steps = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)

        # IsaacLab resets command terms before their per-step update. Keep the
        # command state that produced the transition so adaptive failures can be
        # attributed to the episode that actually terminated.
        self._adaptive_step_motion_ids = self.motion_ids.clone()
        self._adaptive_step_motion_time_steps = (
            self.motion_start_time_steps + self.time_steps
        ).clone()

        # Object position randomization offset (per-env, resampled at reset)

        self.body_pos_relative_w = torch.zeros(
            self.num_envs, len(cfg.body_names), 3, device=self.device
        )
        self.body_quat_relative_w = torch.zeros(
            self.num_envs, len(cfg.body_names), 4, device=self.device
        )
        self.body_quat_relative_w[:, :, 0] = 1.0

        self.num_future_frames = self.cfg.num_future_frames
        # Motion lib is at target_fps; ref frames are spaced by dt_future_ref_frames (seconds).
        # frame_skips = number of motion-lib steps between consecutive ref frames (integer).
        # Effective spacing equals dt_future_ref_frames only when (dt_future_ref_frames * target_fps) is an integer;  # noqa: E501
        # otherwise integer division truncates and the velocity calculation will be incorrect.
        self.frame_skips = self.cfg.dt_future_ref_frames // (1.0 / motion_lib_cfg.target_fps)
        steps_exact = self.cfg.dt_future_ref_frames * motion_lib_cfg.target_fps
        if abs(steps_exact - round(steps_exact)) > 1e-9:
            import warnings

            warnings.warn(
                f"dt_future_ref_frames={self.cfg.dt_future_ref_frames} * target_fps={motion_lib_cfg.target_fps} "
                f"= {steps_exact} is not an integer; "
                f"using frame_skips={self.frame_skips} so effective ref-frame spacing is "
                f"{self.frame_skips / motion_lib_cfg.target_fps:.4f}s (not {self.cfg.dt_future_ref_frames}s). "
                "Velocity-based losses may use incorrect dt.",
                stacklevel=2,
            )

        self.future_time_steps_init = (
            (
                torch.arange(self.num_future_frames, device=self.device, dtype=torch.long)
                * self.frame_skips
            )
            .view(1, -1)
            .repeat(self.num_envs, 1)
        )

        self.future_motion_ids = self.motion_ids.repeat_interleave(self.num_future_frames)

        # g1_anchor future frames (50Hz, 0.02s spacing — tighter than original 0.1s G1 frames)
        self.g1_anchor_num_future_frames = self.cfg.g1_anchor_num_future_frames
        self.g1_anchor_frame_skips = self.cfg.g1_anchor_dt_future_ref_frames // (
            1.0 / motion_lib_cfg.target_fps
        )
        self.g1_anchor_future_time_steps_init = (
            torch.arange(self.g1_anchor_num_future_frames, device=self.device, dtype=torch.long)
            * self.g1_anchor_frame_skips
        ).view(1, -1).repeat(self.num_envs, 1)
        self.g1_anchor_future_motion_ids = self.motion_ids.repeat_interleave(
            self.g1_anchor_num_future_frames
        )

        # Masked uses one encoder for every environment.  Instead of choosing
        # an encoder at reset, each environment carries one of four information
        # mask types.  The interval event resamples this buffer independently;
        # ordinary episode resets intentionally leave the selected type intact.
        self.masked_mask_type = torch.zeros(
            self.num_envs, dtype=torch.long, device=self.device
        )
        if self.cfg.masked_mask_enabled:
            self.resample_masked_mask()

        self.metrics["error_anchor_pos"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["error_anchor_rot"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["error_anchor_lin_vel"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["error_anchor_ang_vel"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["error_body_pos"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["error_body_rot"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["error_joint_pos"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["error_joint_vel"] = torch.zeros(self.num_envs, device=self.device)

        recovery_gate_cfg = self.cfg.recovery_gate or {}
        self.recovery_gate_enabled = bool(recovery_gate_cfg.get("enabled", False))
        self.recovery_gate_synthetic_only = bool(
            recovery_gate_cfg.get("synthetic_only", False)
        )
        self.recovery_gate = torch.ones(self.num_envs, device=self.device)
        self._recovery_gate_reward_step = -1
        if self.recovery_gate_enabled:
            required = (
                "height_inner_m",
                "height_outer_m",
                "tilt_inner_deg",
                "tilt_outer_deg",
            )
            missing = [name for name in required if name not in recovery_gate_cfg]
            if missing:
                raise ValueError(
                    "recovery_gate is missing required thresholds: "
                    + ", ".join(missing)
                )
            self._recovery_gate_height_inner_m = float(
                recovery_gate_cfg["height_inner_m"]
            )
            self._recovery_gate_height_outer_m = float(
                recovery_gate_cfg["height_outer_m"]
            )
            self._recovery_gate_tilt_inner_rad = float(
                np.deg2rad(recovery_gate_cfg["tilt_inner_deg"])
            )
            self._recovery_gate_tilt_outer_rad = float(
                np.deg2rad(recovery_gate_cfg["tilt_outer_deg"])
            )
            self.metrics["recovery_gate/mean"] = torch.ones(
                self.num_envs, device=self.device
            )
            self.metrics["recovery_gate/low_fraction"] = torch.zeros(
                self.num_envs, device=self.device
            )
            self.metrics["recovery_gate/high_fraction"] = torch.ones(
                self.num_envs, device=self.device
            )

        self._reset_mode = torch.full(
            (self.num_envs,),
            RecoveryResetMode.NOMINAL,
            dtype=torch.long,
            device=self.device,
        )
        probability = self.cfg.tracking_termination_exemption_probability
        if not 0.0 <= probability <= 1.0:
            raise ValueError("tracking_termination_exemption_probability must be between 0 and 1")
        self._tracking_termination_exempt = torch.zeros(
            self.num_envs, dtype=torch.bool, device=self.device
        )
        self.metrics["tracking_termination/exempt"] = torch.zeros(
            self.num_envs, device=self.device
        )
        self._recovery_reset_eligible = torch.zeros(
            self.num_envs, dtype=torch.bool, device=self.device
        )
        # Authoritative per-motion classification, populated immediately after
        # motion IDs are sampled. Recovery eligibility and terrain-specific
        # reset randomization both consume this same buffer.
        self._sampled_motion_has_terrain = torch.zeros(
            self.num_envs, dtype=torch.bool, device=self.device
        )
        self._fallen_init_mask = torch.zeros(
            self.num_envs, dtype=torch.bool, device=self.device
        )
        self._fallen_init_axis = torch.full(
            (self.num_envs,), -1, dtype=torch.long, device=self.device
        )
        self._fallen_init_sign = torch.zeros(self.num_envs, device=self.device)
        self._recovery_severity = torch.zeros(self.num_envs, device=self.device)
        self._recovery_stage = torch.full(
            (self.num_envs,), -1, dtype=torch.long, device=self.device
        )
        self.metrics["recovery_reset/eligible_no_terrain"] = torch.zeros(
            self.num_envs, device=self.device
        )
        self.metrics["recovery_reset/terrain_motion"] = torch.zeros(
            self.num_envs, device=self.device
        )
        self.metrics["recovery_reset/nominal"] = torch.ones(
            self.num_envs, device=self.device
        )
        self.metrics["recovery_reset/synthetic"] = torch.zeros(
            self.num_envs, device=self.device
        )
        self.metrics["recovery_reset/severity"] = torch.zeros(
            self.num_envs, device=self.device
        )
        self.metrics["recovery_reset/stage"] = torch.full(
            (self.num_envs,), -1.0, device=self.device
        )
        self._recovery_reset_sampler = (
            RecoveryResetSampler(
                self.cfg.recovery_reset_sampler,
                self.device,
                list(self._env.cfg.isaaclab_to_mujoco_mapping["isaaclab_joints"]),
            )
            if self.cfg.recovery_reset_sampler is not None
            and self.cfg.recovery_reset_sampler.get("enabled", False)
            else None
        )

        self.use_ref_motion_root_quat_w_as_anchor = False
        self.ref_motion_root_rotation_noise = None
        self.num_bodies = len(self.cfg.body_names)

    # =========================================================================
    # Offline (kinematic-only) factory
    # =========================================================================

    def resample_masked_mask(self, env_ids: torch.Tensor | Sequence[int] | None = None) -> None:
        """Resample Masked mask types from the command's canonical distribution.

        Both command initialization and the interval event call this method so
        they share the same parameters, validation, and sampling semantics.
        """
        if not self.cfg.masked_mask_enabled:
            return

        num_mask_types = int(self.cfg.masked_num_mask_types)
        if num_mask_types <= 0:
            raise ValueError(
                f"masked_num_mask_types must be positive, got {num_mask_types}"
            )

        if env_ids is None:
            env_ids_tensor = torch.arange(self.num_envs, device=self.device)
        else:
            env_ids_tensor = torch.as_tensor(
                env_ids, dtype=torch.long, device=self.device
            ).flatten()
        if env_ids_tensor.numel() == 0:
            return

        if self.is_evaluating:
            self.masked_mask_type[env_ids_tensor] = 1
            return

        probs = self.cfg.masked_mask_probs
        if probs is None:
            sampled = torch.randint(
                num_mask_types,
                (env_ids_tensor.numel(),),
                dtype=self.masked_mask_type.dtype,
                device=self.device,
            )
        else:
            weights = torch.as_tensor(probs, dtype=torch.float, device=self.device)
            if weights.ndim != 1 or weights.numel() != num_mask_types:
                raise ValueError(
                    "masked_mask_probs must contain exactly "
                    f"{num_mask_types} weights, got shape {tuple(weights.shape)}"
                )
            if not torch.isfinite(weights).all():
                raise ValueError("masked_mask_probs must contain only finite values")
            if (weights < 0).any() or weights.sum() <= 0:
                raise ValueError(
                    "masked_mask_probs must be non-negative with a positive sum"
                )
            sampled = torch.multinomial(
                weights.expand(env_ids_tensor.numel(), -1), num_samples=1
            ).squeeze(-1)

        self.masked_mask_type[env_ids_tensor] = sampled.to(
            dtype=self.masked_mask_type.dtype
        )

    def set_is_evaluating(self, is_evaluating: bool = True):
        """Toggle reset randomization and use mask 1 during evaluation."""
        changed = self.is_evaluating != is_evaluating
        self.is_evaluating = is_evaluating
        if changed:
            self.resample_masked_mask()

    def forward_motion_samples(self, env_ids: Sequence[int]):
        """Assign sequential motion IDs and reset time steps for given envs.

        Used during sequential evaluation to deterministically cycle through
        motions. Updates motion IDs, start times, motion lengths, and caches
        the initial body pose for relative-frame computation.

        Args:
            env_ids: Environment indices to reassign motions for.
        """
        self.motion_ids[env_ids] = (
            torch.arange(self.num_envs).to(self.device)
            % self.motion_lib._num_motions  # noqa: SLF001
        )[env_ids]
        sampled_times = self.motion_lib.sample_time_steps(
            self.motion_ids[env_ids], truncate_time=None
        )
        if self.cfg.sample_from_n_initial_frames is not None:
            # Sample uniformly from first N frames
            n_frames = self.cfg.sample_from_n_initial_frames
            sampled_times = torch.randint(
                0, n_frames, (len(env_ids),), dtype=sampled_times.dtype, device=self.device
            )
        elif self.cfg.start_from_first_frame:
            sampled_times.zero_()
        self.motion_start_time_steps[env_ids] = sampled_times
        self.motion_num_steps[env_ids] = self.motion_lib.get_motion_num_steps(
            self.motion_ids[env_ids]
        )
        self.time_steps[env_ids] = 0
        self.body_pos_relative_w[env_ids] = self.motion_lib.get_body_pos_w(
            self.motion_ids[env_ids], self.motion_start_time_steps[env_ids]
        )
        self.body_quat_relative_w[env_ids] = self.motion_lib.get_body_quat_w(
            self.motion_ids[env_ids], self.motion_start_time_steps[env_ids]
        )

    @property
    def command(self) -> torch.Tensor:
        """Return current-frame joint positions and velocities concatenated.

        Returns:
            Tensor of shape ``(num_envs, 2 * num_dof)``.
        """
        return torch.cat([self.joint_pos, self.joint_vel], dim=1)

    @property
    def command_z(self) -> torch.Tensor:
        """Return reference root height (z) for the current frame.

        Returns:
            Tensor of shape ``(num_envs, 1)``.
        """
        return self.root_z

    @property
    def command_z_multi_future(self) -> torch.Tensor:
        """Return reference root height (z) for the first future frame.

        Returns:
            Tensor of shape ``(num_envs, 1)``.
        """
        return self.root_z_multi_future

    @property
    def command_vel(self) -> torch.Tensor:
        """Return reference root velocity (2D linear + 1D angular) in body frame.

        Returns:
            Tensor of shape ``(num_envs, 3)``.
        """
        return torch.cat([self.root_lin_vel_b_2d, self.root_ang_vel_b_1d], dim=1)

    @property
    def command_max(self) -> torch.Tensor:
        """Return all body state (pos, quat, lin_vel, ang_vel) flattened.

        Returns:
            Tensor of shape ``(num_envs, num_bodies * 13)``.
        """
        return torch.cat(
            [self.body_pos_w, self.body_quat_w, self.body_lin_vel_w, self.body_ang_vel_w], dim=-1
        ).view(self.num_envs, -1)

    @property
    def command_max(self) -> torch.Tensor:  # noqa: F811
        """Return all body state (pos, quat, lin_vel, ang_vel) flattened.

        Returns:
            Tensor of shape ``(num_envs, num_bodies * 13)``.
        """
        return torch.cat(
            [self.body_pos_w, self.body_quat_w, self.body_lin_vel_w, self.body_ang_vel_w], dim=-1
        ).view(self.num_envs, -1)

    @property
    def command_max_diff_l(self) -> torch.Tensor:
        """Return body state differences in robot-local frame, flattened.

        Returns:
            Tensor of shape ``(num_envs, num_bodies * 13)``.
        """
        return torch.cat(
            [
                self.body_pos_dif_l.view(self.num_envs, -1),
                self.body_quat_dif_l.view(self.num_envs, -1),
                self.body_lin_vel_l,
                self.body_ang_vel_l,
            ],
            dim=-1,
        ).view(self.num_envs, -1)

    @property
    def command_max_diff_l_multi_future(self) -> torch.Tensor:
        """Return multi-future body state diffs and local poses concatenated.

        Returns:
            Tensor of shape ``(num_envs, <variable>)`` depending on body count and future frames.
        """
        return torch.cat(
            [
                self.body_pos_dif_l_multi_future.view(self.num_envs, -1),
                self.body_quat_dif_l_multi_future.view(self.num_envs, -1),
                self.body_lin_vel_dif_l_multi_future,
                self.body_ang_vel_dif_l_multi_future,
                self.bod_pos_local_multi_future,
                self.body_quat_local_multi_future,
                self.body_lin_vel_l_multi_future,
                self.body_ang_vel_l_multi_future,
            ],
            dim=-1,
        ).view(self.num_envs, -1)

    @property
    def command_max_multi_future(self) -> torch.Tensor:
        """Return all body state for all future frames in world frame.

        Returns:
            Tensor of shape ``(num_envs, num_future_frames * num_bodies * 13)``.
        """
        return torch.cat(
            [
                self.body_pos_w_multi_future,
                self.body_quat_w_multi_future,
                self.body_lin_vel_w_multi_future,
                self.body_ang_vel_w_multi_future,
            ],
            dim=1,
        )

    @property
    def command_multi_future(self) -> torch.Tensor:
        """Return joint positions and velocities for all future frames, flattened.

        Returns:
            Tensor of shape ``(num_envs, 2 * num_future_frames * num_dof)``.
        """
        return torch.cat([self.joint_pos_multi_future, self.joint_vel_multi_future], dim=1)

    @property
    def command_multi_future_joint_pos(self) -> torch.Tensor:
        """Return joint positions for all future frames, flattened.

        Returns:
            Tensor of shape ``(num_envs, num_future_frames * num_dof)``.
        """
        return self.joint_pos_multi_future

    @property
    def command_multi_future_joint_body_pos(self) -> torch.Tensor:
        """Return joint positions and anchor-relative body positions for all future frames.

        Body positions are expressed relative to each frame's anchor position,
        rotated into the anchor's yaw-inverse frame.

        Returns:
            Tensor of shape ``(num_envs, num_future_frames * num_dof + num_future_frames * num_bodies * 3)``.
        """
        body_pos_multi_frame = self.motion_lib.get_body_pos_w(
            self.future_motion_ids, self.future_time_steps
        ).view(self.num_envs, self.num_future_frames, self.num_bodies, 3)
        anchor_pos_multi_frame = (
            self.motion_lib.get_body_pos_w(self.future_motion_ids, self.future_time_steps)[
                :, self.motion_anchor_body_index
            ]
            .view(self.num_envs, self.num_future_frames, 1, 3)
            .expand(self.num_envs, self.num_future_frames, self.num_bodies, 3)
        )
        body_pos_relative_to_anchor_multi_frame = body_pos_multi_frame - anchor_pos_multi_frame
        anchor_quat_w_repeat = self.anchor_quat_w_multi_future.view(
            self.num_envs, self.num_future_frames, 1, 4
        ).expand(self.num_envs, self.num_future_frames, self.num_bodies, 4)
        body_pos_multi_frame = quat_apply_yaw(
            quat_inv(anchor_quat_w_repeat), body_pos_relative_to_anchor_multi_frame
        ).reshape(self.num_envs, -1)
        return torch.cat([self.joint_pos_multi_future, body_pos_multi_frame], dim=1)

    @property
    def command_multi_future_joint_body_abs_pos(self) -> torch.Tensor:
        """Return joint positions and anchor-relative body positions (without rotation).

        Unlike ``command_multi_future_joint_body_pos``, the body position deltas
        are not rotated into the anchor's local frame.

        Returns:
            Tensor of shape ``(num_envs, num_future_frames * num_dof + num_future_frames * num_bodies * 3)``.
        """
        body_pos_multi_frame = self.motion_lib.get_body_pos_w(
            self.future_motion_ids, self.future_time_steps
        ).reshape(self.num_envs, -1)
        anchor_pos_multi_frame = (
            self.motion_lib.get_body_pos_w(self.future_motion_ids, self.future_time_steps)[
                :, self.motion_anchor_body_index
            ]
            .view(self.num_envs, self.num_future_frames, 1, 3)
            .expand(self.num_envs, self.num_future_frames, self.num_bodies, 3)
            .reshape(self.num_envs, -1)
        )
        body_pos_relative_to_anchor_multi_frame = body_pos_multi_frame - anchor_pos_multi_frame
        return torch.cat(
            [self.joint_pos_multi_future, body_pos_relative_to_anchor_multi_frame], dim=1
        )

    # @property
    # def command_multi_future_joint_body_diff_pos(self) -> torch.Tensor:
    #     body_pos_w = self.motion_lib.get_body_pos_w(self.future_motion_ids, self.future_time_steps).view(self.num_envs, self.num_future_frames, -1, 3)  # noqa: E501
    #     body_pos_w_env = body_pos_w + self._env.scene.env_origins[:, None, None, :]
    #     body_pos_dif = body_pos_w_env - self.robot_body_pos_w[:, None, :, :]
    #     body_pos_relative_to_robot_anchor_multi_frame = quat_apply_yaw(quat_inv(self.robot_anchor_quat_w.repeat(1, self.num_future_frames, self.num_bodies, 1)), body_pos_dif).reshape(self.num_envs, -1)  # noqa: E501
    #     return torch.cat([self.joint_pos_multi_future, body_pos_relative_to_robot_anchor_multi_frame], dim=1)

    @property
    def command_multi_future_joint_body_diff_pos(self) -> torch.Tensor:
        """Return joint positions and robot-relative body position differences.

        Computes body positions in robot-anchor-relative frame: positions are
        translated so the XY comes from the robot root and Z from the reference
        anchor, then rotated by the heading difference. The result is the
        difference from the current robot body positions, expressed in the
        robot's local frame.

        Returns:
            Tensor of shape ``(num_envs, num_future_frames * num_dof + num_future_frames * num_bodies * 3)``.
        """
        N, F, B = self.num_envs, self.num_future_frames, self.num_bodies
        anchor_pos_w_repeat = self.anchor_pos_w_multi_future.view(N, F, 1, 3).expand(N, F, B, 3)
        anchor_quat_w_repeat = self.anchor_quat_w_multi_future.view(N, F, 1, 4).expand(N, F, B, 4)
        robot_anchor_pos_w_repeat = self.robot_anchor_pos_w[:, None, None, :].expand(N, F, B, 3)
        robot_anchor_quat_w_repeat = self.robot_anchor_quat_w[:, None, None, :].expand(N, F, B, 4)

        delta_pos_w = robot_anchor_pos_w_repeat.clone()  # Root position of the robot
        delta_pos_w[..., 2] = anchor_pos_w_repeat[..., 2]
        delta_ori_w = torch_transform.get_heading_q(
            quat_mul(robot_anchor_quat_w_repeat, quat_inv(anchor_quat_w_repeat))
        )
        body_pos_relative_w_multi_frame = delta_pos_w + quat_apply(
            delta_ori_w, self.body_pos_w_multi_future.view(N, F, B, 3) - anchor_pos_w_repeat
        )
        body_pos_dif = body_pos_relative_w_multi_frame - self.robot_body_pos_w.view(
            N, 1, B, 3
        ).expand(N, F, B, 3)
        body_pos_relative_to_robot_anchor_multi_frame = quat_apply_yaw(
            quat_inv(robot_anchor_quat_w_repeat), body_pos_dif
        ).reshape(N, -1)
        return torch.cat(
            [self.joint_pos_multi_future, body_pos_relative_to_robot_anchor_multi_frame], dim=1
        )

    @property
    def command_multi_future_lower_body(self) -> torch.Tensor:
        return torch.cat(
            [self.joint_pos_lower_body_multi_future, self.joint_vel_lower_body_multi_future], dim=1
        )

    @property
    def command_multi_future_lower_body_joint_pos(self) -> torch.Tensor:
        return self.joint_pos_lower_body_multi_future

    # =========================================================================
    # Egocentric joint transforms (positions + rotations) for reference frames
    # =========================================================================

    @property
    def num_bodies_full(self) -> int:
        """Get the full number of bodies (all bodies, not just selected body_indexes)."""
        return self.motion_lib.num_bodies_full

    @property
    def joint_pos(self) -> torch.Tensor:
        """Return reference joint positions for the current frame.

        Returns:
            Tensor of shape ``(num_envs, num_dof)``.
        """
        return self.motion_lib.get_dof_pos(
            self.motion_ids, self.motion_start_time_steps + self.time_steps
        )

    @property
    def joint_pos_multi_future(self) -> torch.Tensor:
        """Return reference joint positions for all future frames, flattened.

        Returns:
            Tensor of shape ``(num_envs, num_future_frames * num_dof)``.
        """
        return self.motion_lib.get_dof_pos(self.future_motion_ids, self.future_time_steps).view(
            self.num_envs, -1
        )

    @property
    def joint_pos_lower_body_multi_future(self) -> torch.Tensor:
        return self.motion_lib.get_dof_pos(self.future_motion_ids, self.future_time_steps)[
            ..., self.lower_joint_isaaclab_indices
        ].view(self.num_envs, -1)

    @property
    def joint_vel(self) -> torch.Tensor:
        """Return reference joint velocities for the current frame.

        Returns:
            Tensor of shape ``(num_envs, num_dof)``.
        """
        return self.motion_lib.get_dof_vel(
            self.motion_ids, self.motion_start_time_steps + self.time_steps
        )

    @property
    def joint_vel_multi_future(self) -> torch.Tensor:
        """Return reference joint velocities for all future frames, flattened.

        Returns:
            Tensor of shape ``(num_envs, num_future_frames * num_dof)``.
        """
        return self.motion_lib.get_dof_vel(self.future_motion_ids, self.future_time_steps).view(
            self.num_envs, -1
        )

    @property
    def root_z(self) -> torch.Tensor:
        return self.motion_lib.get_root_pos_w(
            self.motion_ids, self.motion_start_time_steps + self.time_steps
        )[:, 2:3].view(self.num_envs, -1)

    @property
    def root_z_multi_future(self) -> torch.Tensor:
        return self.motion_lib.get_root_pos_w(self.future_motion_ids, self.future_time_steps)[
            :, 2:3
        ].view(self.num_envs, -1)

    @property
    def joint_vel_lower_body_multi_future(self) -> torch.Tensor:
        return self.motion_lib.get_dof_vel(self.future_motion_ids, self.future_time_steps)[
            ..., self.lower_joint_isaaclab_indices
        ].view(self.num_envs, -1)

    @property
    def body_pos_w(self) -> torch.Tensor:
        """Return reference body positions in world frame for the current frame.

        Returns:
            Tensor of shape ``(num_envs, num_bodies, 3)``.
        """
        return (
            self.motion_lib.get_body_pos_w(
                self.motion_ids, self.motion_start_time_steps + self.time_steps
            )
            + self._env.scene.env_origins[:, None, :]
        )

    @property
    def body_pos_w_multi_future(self) -> torch.Tensor:
        """Return reference body positions in world frame for all future frames.

        Returns:
            Tensor of shape ``(num_envs, num_future_frames * num_bodies * 3)``.
        """
        body_pos_w = self.motion_lib.get_body_pos_w(
            self.future_motion_ids, self.future_time_steps
        ).view(self.num_envs, self.num_future_frames, -1, 3)
        body_pos_w_env = body_pos_w + self._env.scene.env_origins[:, None, None, :]
        return body_pos_w_env.reshape(self.num_envs, -1)

    @property
    def body_pos_dif_w(self) -> torch.Tensor:
        """Return position difference (reference - robot) in world frame.

        Returns:
            Tensor of shape ``(num_envs, num_bodies, 3)``.
        """
        body_pos_w = self.motion_lib.get_body_pos_w(
            self.motion_ids, self.motion_start_time_steps + self.time_steps
        )
        body_pos_w_env = body_pos_w + self._env.scene.env_origins[:, None, :]
        body_pos_dif = body_pos_w_env - self.robot_body_pos_w
        return body_pos_dif

    @property
    def body_pos_dif_w_multi_future(self) -> torch.Tensor:
        body_pos_w = self.motion_lib.get_body_pos_w(
            self.future_motion_ids, self.future_time_steps
        ).view(self.num_envs, self.num_future_frames, -1, 3)
        body_pos_w_env = body_pos_w + self._env.scene.env_origins[:, None, None, :]
        body_pos_dif = body_pos_w_env - self.robot_body_pos_w[:, None, :, :]
        return body_pos_dif.reshape(self.num_envs, -1)

    @property
    def body_pos_dif_l(self) -> torch.Tensor:
        """Return body position difference de-headed into robot-local frame.

        Returns:
            Tensor of shape ``(num_envs, num_bodies, 3)``.
        """
        body_pos_dif_w = self.body_pos_dif_w
        root_quat = self.robot_anchor_quat_w.view(self.num_envs, 1, 4).repeat(1, self.num_bodies, 1)
        deheaded_dif_l = quat_apply_yaw(quat_inv(root_quat), body_pos_dif_w)
        return deheaded_dif_l

    @property
    def body_pos_dif_l_multi_future(self) -> torch.Tensor:
        body_pos_dif_w = self.body_pos_dif_w_multi_future
        root_quat = self.robot_anchor_quat_w.view(self.num_envs, 1, 1, 4).repeat(
            1, self.num_future_frames, self.num_bodies, 1
        )
        deheaded_dif_l = quat_apply_yaw(quat_inv(root_quat), body_pos_dif_w)
        return deheaded_dif_l

    @property
    def root_lin_vel_b_2d(self) -> torch.Tensor:
        """Return reference root linear velocity (XY only) in body frame.

        Returns:
            Tensor of shape ``(num_envs, 2)``.
        """
        root_lin_vel_w = self.motion_lib.get_root_lin_vel_w(
            self.motion_ids, self.motion_start_time_steps + self.time_steps
        )
        root_quat = self.anchor_quat_w.view(self.num_envs, 1, 4)
        root_lin_vel_l = quat_apply_yaw(quat_inv(root_quat), root_lin_vel_w)[:, :2]
        return root_lin_vel_l

    @property
    def root_ang_vel_b_1d(self) -> torch.Tensor:
        """Return reference root angular velocity (yaw only) in body frame.

        Returns:
            Tensor of shape ``(num_envs, 1)``.
        """
        root_ang_vel_w = self.motion_lib.get_root_ang_vel_w(
            self.motion_ids, self.motion_start_time_steps + self.time_steps
        )
        root_quat = self.anchor_quat_w.view(self.num_envs, 1, 4)
        root_ang_vel_l = quat_apply_yaw(quat_inv(root_quat), root_ang_vel_w)[:, 2:3]
        return root_ang_vel_l

    @property
    def body_quat_w(self) -> torch.Tensor:
        """Return reference body quaternions in world frame for the current frame.

        Returns:
            Tensor of shape ``(num_envs, num_bodies, 4)``.
        """
        return self.motion_lib.get_body_quat_w(
            self.motion_ids, self.motion_start_time_steps + self.time_steps
        )

    @property
    def body_quat_w_multi_future(self) -> torch.Tensor:
        return self.motion_lib.get_body_quat_w(self.future_motion_ids, self.future_time_steps).view(
            self.num_envs, -1
        )

    @property
    def anchor_heading_quat(self) -> torch.Tensor:
        """Return robot anchor heading quaternion (yaw-only, pitch/roll removed).

        Returns:
            Tensor of shape ``(num_envs, 4)``.
        """
        return torch_transform.get_heading_q(self.robot_anchor_quat_w)

    # @property
    # def body_quat_dif_l(self) -> torch.Tensor:
    #     body_quat_dif_w = self.body_quat_dif_w
    #     root_heading = self.anchor_heading_quat.view(self.num_envs, 1, 4).repeat(1, self.num_bodies, 1)
    #     root_heading_inv = quat_inv(self.anchor_heading_quat).view(self.num_envs, 1, 4).repeat(1, self.num_bodies, 1)  # noqa: E501
    #     deheaded_dif_l = quat_mul(quat_mul(root_heading_inv, body_quat_dif_w), root_heading)
    #     mat = matrix_from_quat(deheaded_dif_l)
    #     deheaded_dif_l_mat = mat[..., :2].reshape(mat.shape[0], -1)
    #     return deheaded_dif_l_mat

    # @property
    # def body_quat_dif_l_multi_future(self) -> torch.Tensor:
    #     body_quat_dif_w = self.body_quat_dif_w_multi_future
    #     root_heading = self.anchor_heading_quat.view(self.num_envs, 1, 1, 4).repeat(1, self.num_future_frames, self.num_bodies, 1)  # noqa: E501
    #     root_heading_inv = quat_inv(self.anchor_heading_quat).view(self.num_envs, 1, 1, 4).repeat(1, self.num_future_frames, self.num_bodies, 1)  # noqa: E501
    #     deheaded_dif_l = quat_mul(quat_mul(root_heading_inv, body_quat_dif_w), root_heading)
    #     mat = matrix_from_quat(deheaded_dif_l)
    #     deheaded_dif_l_mat = mat[..., :2].reshape(mat.shape[0], -1)
    #     return deheaded_dif_l_mat

    @property
    def heading_diff_robot_ref(self) -> torch.Tensor:
        """Relative heading rotation from robot heading to reference first frame heading.

        Computes quat_mul(quat_inv(robot_heading), ref_first_heading), expressing
        the reference motion's heading direction in the robot's heading frame.

        Returns:
            torch.Tensor: 6D rotation matrix representation, shape (num_envs, 6)
        """
        ref_root_quat = self.motion_lib.get_root_quat_w(
            self.future_motion_ids, self.future_time_steps
        ).view(self.num_envs, self.num_future_frames, 4)
        ref_first_heading = torch_transform.get_heading_q(ref_root_quat[:, 0, :])
        heading_diff = quat_mul(quat_inv(self.anchor_heading_quat), ref_first_heading)
        mat = matrix_from_quat(heading_diff)
        return mat[..., :2].reshape(self.num_envs, -1)  # (num_envs, 6)

    @property
    def body_lin_vel_w(self) -> torch.Tensor:
        return self.motion_lib.get_body_lin_vel_w(
            self.motion_ids, self.motion_start_time_steps + self.time_steps
        )

    @property
    def body_lin_vel_w_multi_future(self) -> torch.Tensor:
        return self.motion_lib.get_body_lin_vel_w(
            self.future_motion_ids, self.future_time_steps
        ).view(self.num_envs, -1)

    @property
    def body_lin_vel_l(self) -> torch.Tensor:
        body_lin_vel_w = self.body_lin_vel_w
        root_quat = self.robot_anchor_quat_w.view(self.num_envs, 1, 4).repeat(1, self.num_bodies, 1)
        deheaded_vel_l = quat_apply_yaw(quat_inv(root_quat), body_lin_vel_w)
        return deheaded_vel_l

    @property
    def body_lin_vel_l_multi_future(self) -> torch.Tensor:
        body_lin_vel_w = self.body_lin_vel_w_multi_future
        root_quat = self.robot_anchor_quat_w.view(self.num_envs, 1, 1, 4).repeat(
            1, self.num_future_frames, self.num_bodies, 1
        )
        deheaded_vel_l = quat_apply_yaw(quat_inv(root_quat), body_lin_vel_w)
        return deheaded_vel_l

    @property
    def body_ang_vel_w(self) -> torch.Tensor:
        return self.motion_lib.get_body_ang_vel_w(
            self.motion_ids, self.motion_start_time_steps + self.time_steps
        )

    def _reference_root_state(self):
        """Read the free-root reset state independently of the tracking anchor."""
        if self.physical_root_body_index is None:
            return (
                self.body_pos_w[:, 0].clone(),
                self.body_quat_w[:, 0].clone(),
                self.body_lin_vel_w[:, 0].clone(),
                self.body_ang_vel_w[:, 0].clone(),
            )
        steps = self.motion_start_time_steps + self.time_steps
        index = self.physical_root_body_index
        return (
            self.motion_lib.get_body_pos_w_full(self.motion_ids, steps)[:, index].clone()
            + self._env.scene.env_origins,
            self.motion_lib.get_body_quat_w_full(self.motion_ids, steps)[:, index].clone(),
            self.motion_lib.get_body_lin_vel_w_full(self.motion_ids, steps)[:, index].clone(),
            self.motion_lib.get_body_ang_vel_w_full(self.motion_ids, steps)[:, index].clone(),
        )

    @property
    def body_ang_vel_w_multi_future(self) -> torch.Tensor:
        return self.motion_lib.get_body_ang_vel_w(
            self.future_motion_ids, self.future_time_steps
        ).view(self.num_envs, -1)

    @property
    def body_ang_vel_l(self) -> torch.Tensor:
        body_ang_vel_w = self.body_ang_vel_w
        root_quat = self.robot_anchor_quat_w.view(self.num_envs, 1, 4).repeat(1, self.num_bodies, 1)
        deheaded_vel_l = quat_apply_yaw(quat_inv(root_quat), body_ang_vel_w)
        return deheaded_vel_l

    @property
    def body_ang_vel_l_multi_future(self) -> torch.Tensor:
        body_ang_vel_w = self.body_ang_vel_w_multi_future
        root_quat = self.robot_anchor_quat_w.view(self.num_envs, 1, 1, 4).repeat(
            1, self.num_future_frames, self.num_bodies, 1
        )
        deheaded_vel_l = quat_apply_yaw(quat_inv(root_quat), body_ang_vel_w)
        return deheaded_vel_l

    @property
    def anchor_pos_w(self) -> torch.Tensor:
        """Return reference anchor body position in world frame.

        Returns:
            Tensor of shape ``(num_envs, 3)``.
        """
        return (
            self.motion_lib.get_body_pos_w(
                self.motion_ids, self.motion_start_time_steps + self.time_steps
            )[:, self.motion_anchor_body_index]
            + self._env.scene.env_origins
        )

    @property
    def anchor_pos_w_multi_future(self) -> torch.Tensor:
        """Return reference anchor positions for all future frames in world frame.

        Returns:
            Tensor of shape ``(num_envs, num_future_frames * 3)``.
        """
        anchor_pos_w = self.motion_lib.get_body_pos_w(
            self.future_motion_ids, self.future_time_steps
        )[:, self.motion_anchor_body_index].view(self.num_envs, self.num_future_frames, -1)
        anchor_pos_w_env = anchor_pos_w + self._env.scene.env_origins[:, None, :]
        return anchor_pos_w_env.reshape(self.num_envs, -1)

    @property
    def anchor_quat_w(self) -> torch.Tensor:
        """Return reference anchor body quaternion in world frame.

        Returns:
            Tensor of shape ``(num_envs, 4)``.
        """
        return self.motion_lib.get_body_quat_w(
            self.motion_ids, self.motion_start_time_steps + self.time_steps
        )[:, self.motion_anchor_body_index]

    @property
    def anchor_quat_w_multi_future(self) -> torch.Tensor:
        """Return reference anchor quaternions for all future frames.

        Returns:
            Tensor of shape ``(num_envs, num_future_frames * 4)``.
        """
        return self.motion_lib.get_body_quat_w(self.future_motion_ids, self.future_time_steps)[
            :, self.motion_anchor_body_index
        ].reshape(self.num_envs, -1)

    @property
    def anchor_lin_vel_w(self) -> torch.Tensor:
        return self.motion_lib.get_body_lin_vel_w(
            self.motion_ids, self.motion_start_time_steps + self.time_steps
        )[:, self.motion_anchor_body_index]

    @property
    def anchor_ang_vel_w(self) -> torch.Tensor:
        return self.motion_lib.get_body_ang_vel_w(
            self.motion_ids, self.motion_start_time_steps + self.time_steps
        )[:, self.motion_anchor_body_index]

    @property
    def reward_point_body_quat_w(self) -> torch.Tensor:
        return self.motion_lib.get_body_quat_w(
            self.motion_ids, self.motion_start_time_steps + self.time_steps
        )[:, self.reward_point_body_indices_motion]

    @property
    def reward_point_body_pos_w(self) -> torch.Tensor:
        reward_point_original = self.motion_lib.get_body_pos_w(
            self.motion_ids, self.motion_start_time_steps + self.time_steps
        )[:, self.reward_point_body_indices_motion]
        return (
            reward_point_original
            + quat_apply(self.reward_point_body_quat_w, self.reward_point_body_offsets)
            + self._env.scene.env_origins[:, None, :]
        )

    @property
    def robot_joint_pos(self) -> torch.Tensor:
        return self.robot.data.joint_pos

    @property
    def robot_joint_vel(self) -> torch.Tensor:
        return self.robot.data.joint_vel

    @property
    def robot_body_pos_w(self) -> torch.Tensor:
        return self.robot.data.body_pos_w[:, self.body_indexes]

    @property
    def robot_body_quat_w(self) -> torch.Tensor:
        return self.robot.data.body_quat_w[:, self.body_indexes]

    @property
    def robot_body_lin_vel_w(self) -> torch.Tensor:
        return self.robot.data.body_lin_vel_w[:, self.body_indexes]

    @property
    def robot_body_ang_vel_w(self) -> torch.Tensor:
        return self.robot.data.body_ang_vel_w[:, self.body_indexes]

    @property
    def robot_anchor_pos_w(self) -> torch.Tensor:
        """Return the robot's current anchor body position in world frame.

        In offline mode, falls back to the reference motion root position.

        Returns:
            Tensor of shape ``(num_envs, 3)``.
        """
        if getattr(self, "_offline", False):
            return self.motion_lib.get_root_pos_w(
                self.motion_ids, self.motion_start_time_steps + self.time_steps
            )
        return self.robot.data.body_pos_w[:, self.robot_anchor_body_index]

    @property
    def robot_anchor_quat_w(self) -> torch.Tensor:
        """Return the robot's current anchor body quaternion in world frame.

        When ``use_ref_motion_root_quat_w_as_anchor`` is True or in offline mode,
        returns the reference motion root orientation (optionally with added noise)
        instead of the simulated robot state.

        Returns:
            Tensor of shape ``(num_envs, 4)``.
        """
        if self.use_ref_motion_root_quat_w_as_anchor or getattr(self, "_offline", False):
            ref_root_quat = self.motion_lib.get_root_quat_w(
                self.motion_ids, self.motion_start_time_steps + self.time_steps
            )
            if self.ref_motion_root_rotation_noise is not None:
                ref_root_quat = quat_mul(ref_root_quat, self.ref_motion_root_rotation_noise)
            return ref_root_quat
        return self.robot.data.body_quat_w[:, self.robot_anchor_body_index]

    @property
    def robot_anchor_lin_vel_w(self) -> torch.Tensor:
        assert not getattr(
            self, "_offline", False
        ), "robot_anchor_lin_vel_w is not available in offline mode"
        return self.robot.data.body_lin_vel_w[:, self.robot_anchor_body_index]

    @property
    def robot_anchor_ang_vel_w(self) -> torch.Tensor:
        assert not getattr(
            self, "_offline", False
        ), "robot_anchor_ang_vel_w is not available in offline mode"
        return self.robot.data.body_ang_vel_w[:, self.robot_anchor_body_index]

    @property
    def robot_reward_point_body_pos_w(self) -> torch.Tensor:
        return self.robot.data.body_pos_w[:, self.reward_point_body_indices] + quat_apply(
            self.robot.data.body_quat_w[:, self.reward_point_body_indices],
            self.reward_point_body_offsets,
        )

    @property
    def feet_l(self) -> torch.Tensor:
        return self.motion_lib.get_feet_l(
            self.motion_ids, self.motion_start_time_steps + self.time_steps
        )

    @property
    def feet_r(self) -> torch.Tensor:
        return self.motion_lib.get_feet_r(
            self.motion_ids, self.motion_start_time_steps + self.time_steps
        )

    def _update_metrics(self):
        """Compute tracking error metrics between reference motion and robot state.

        Populates ``self.metrics`` with per-env errors for anchor position/rotation,
        body position/rotation, and joint position/velocity. When there is a DOF
        mismatch (extra finger joints), only body joints are compared.
        """
        self.metrics["error_anchor_pos"] = torch.norm(
            self.anchor_pos_w - self.robot_anchor_pos_w, dim=-1
        )
        self.metrics["error_anchor_rot"] = quat_error_magnitude(
            self.anchor_quat_w, self.robot_anchor_quat_w
        )
        self.metrics["error_anchor_lin_vel"] = torch.norm(
            self.anchor_lin_vel_w - self.robot_anchor_lin_vel_w, dim=-1
        )
        self.metrics["error_anchor_ang_vel"] = torch.norm(
            self.anchor_ang_vel_w - self.robot_anchor_ang_vel_w, dim=-1
        )

        self.metrics["error_body_pos"] = torch.norm(
            self.body_pos_relative_w - self.robot_body_pos_w, dim=-1
        ).mean(dim=-1)
        self.metrics["error_body_rot"] = quat_error_magnitude(
            self.body_quat_relative_w, self.robot_body_quat_w
        ).mean(dim=-1)

        self.metrics["error_body_lin_vel"] = torch.norm(
            self.body_lin_vel_w - self.robot_body_lin_vel_w, dim=-1
        ).mean(dim=-1)
        self.metrics["error_body_ang_vel"] = torch.norm(
            self.body_ang_vel_w - self.robot_body_ang_vel_w, dim=-1
        ).mean(dim=-1)

        # Compare only body joints when there's a DOF mismatch (motion lib has fewer DOFs than robot)
        if self.has_dof_mismatch:
            robot_body_joint_pos = self.robot_joint_pos[:, self.body_joint_indices]
            robot_body_joint_vel = self.robot_joint_vel[:, self.body_joint_indices]
            self.metrics["error_joint_pos"] = torch.abs(self.joint_pos - robot_body_joint_pos).mean(
                dim=-1
            )
            self.metrics["error_joint_vel"] = torch.abs(self.joint_vel - robot_body_joint_vel).mean(
                dim=-1
            )
        else:
            self.metrics["error_joint_pos"] = torch.abs(self.joint_pos - self.robot_joint_pos).mean(
                dim=-1
            )
            self.metrics["error_joint_vel"] = torch.abs(self.joint_vel - self.robot_joint_vel).mean(
                dim=-1
            )
        self._update_recovery_gate()

    def _update_recovery_gate(self) -> None:
        if not self.recovery_gate_enabled:
            return
        gate_state = target_relative_recovery_gate(
            self.robot_anchor_pos_w,
            self.robot_anchor_quat_w,
            self.anchor_pos_w,
            self.anchor_quat_w,
            height_inner_m=self._recovery_gate_height_inner_m,
            height_outer_m=self._recovery_gate_height_outer_m,
            tilt_inner_rad=self._recovery_gate_tilt_inner_rad,
            tilt_outer_rad=self._recovery_gate_tilt_outer_rad,
        )
        gate = restrict_recovery_gate_to_synthetic(
            gate_state.gate,
            self._reset_mode,
            self.recovery_gate_synthetic_only,
        )
        self.recovery_gate = gate
        self.metrics["recovery_gate/mean"][:] = gate.mean()
        self.metrics["recovery_gate/low_fraction"][:] = (
            gate <= 0.1
        ).float().mean()
        self.metrics["recovery_gate/high_fraction"][:] = (
            gate >= 0.9
        ).float().mean()

    def refresh_recovery_gate_for_reward(self, control_step: int) -> None:
        """Refresh at most once per control step, including the first post-reset reward."""
        if not self.recovery_gate_enabled:
            return
        control_step = int(control_step)
        if self._recovery_gate_reward_step == control_step:
            return
        self._update_recovery_gate()
        self._recovery_gate_reward_step = control_step

    def force_motion_resample_once(self):
        """Allow the next reset to sample new motion IDs even when sampling is frozen."""
        self._force_motion_resample_once = True

    def _apply_motion_start_overrides(
        self, env_ids: torch.Tensor, sampled_times: torch.Tensor
    ) -> torch.Tensor:
        """Apply configured start-frame constraints after motion time sampling."""
        if self.cfg.sample_from_n_initial_frames is not None:
            n_frames = self.cfg.sample_from_n_initial_frames
            sampled_times = torch.randint(
                0, n_frames, (len(env_ids),), dtype=sampled_times.dtype, device=self.device
            )
        elif self.cfg.start_from_first_frame:
            sampled_times.zero_()

        return sampled_times

    def _classify_sampled_motion_terrain(self, env_ids: torch.Tensor) -> None:
        """Classify sampled motion IDs with the terrain sampler's canonical mask."""
        self._sampled_motion_has_terrain[env_ids] = False
        self.metrics["recovery_reset/terrain_motion"][env_ids] = 0.0
        if len(env_ids) == 0:
            return
        env_config = getattr(self._env.cfg, "config", {})
        if not bool(env_config.get("motion_terrain_enabled", False)):
            return
        if (
            not self.motion_lib.terrain_type_sampling_enabled
            or self.motion_lib.terrain_type_sampling_background_mask is None
        ):
            raise RuntimeError(
                "motion_terrain_enabled=true requires terrain_type_sampling "
                "with an available terrain/background classification. The "
                "same classification is required by reset randomization and "
                "fallen-reset eligibility."
            )
        self._sampled_motion_has_terrain[env_ids] = (
            self.motion_lib.motion_ids_have_terrain(self.motion_ids[env_ids])
            .to(device=self.device, dtype=torch.bool)
        )
        self.metrics["recovery_reset/terrain_motion"][env_ids] = (
            self._sampled_motion_has_terrain[env_ids].float()
        )

    @property
    def sampled_motion_has_terrain(self) -> torch.Tensor:
        """Return the canonical per-environment terrain-motion classification."""
        return self._sampled_motion_has_terrain

    def _assign_recovery_reset_modes(self, env_ids: torch.Tensor) -> None:
        """Assign synthetic resets only to sampled background motions."""
        self._reset_mode[env_ids] = RecoveryResetMode.NOMINAL
        self._recovery_reset_eligible[env_ids] = False
        active = self._recovery_reset_sampler is not None and (
            not self.is_evaluating or self.cfg.recovery_reset_during_evaluation
        )
        if not active or len(env_ids) == 0:
            self._update_recovery_reset_metrics()
            return

        env_config = getattr(self._env.cfg, "config", {})
        motion_terrain_enabled = bool(
            env_config.get("motion_terrain_enabled", False)
        )
        if motion_terrain_enabled and not self.cfg.recovery_only_without_motion_terrain:
            raise RuntimeError(
                "Terrain motions are never eligible for fallen initialization; "
                "recovery_only_without_motion_terrain must remain true when "
                "motion_terrain_enabled=true."
            )
        eligible = ~self._sampled_motion_has_terrain[env_ids]

        eligible_env_ids = env_ids[eligible]
        self._recovery_reset_eligible[eligible_env_ids] = True
        if len(eligible_env_ids) > 0:
            self._reset_mode[eligible_env_ids] = (
                self._recovery_reset_sampler.sample_modes(len(eligible_env_ids))
            )
        self._update_recovery_reset_metrics()

    def _assign_tracking_termination_exemptions(self, env_ids: torch.Tensor) -> None:
        """Draw episode exemptions, restricting recovery nominal draws to background."""
        probability = (
            0.0 if self.is_evaluating
            else self.cfg.tracking_termination_exemption_probability
        )
        nominal_eligible = (
            ~self._sampled_motion_has_terrain[env_ids]
            if self._recovery_reset_sampler is not None
            else None
        )
        self._tracking_termination_exempt[env_ids] = sample_tracking_termination_exemptions(
            self._reset_mode[env_ids], probability, nominal_eligible=nominal_eligible
        )
        self.metrics["tracking_termination/exempt"][env_ids] = (
            self._tracking_termination_exempt[env_ids].float()
        )

    def _apply_recovery_reset(
        self,
        env_ids: torch.Tensor,
        root_pos: torch.Tensor,
        root_ori: torch.Tensor,
        root_ang_vel: torch.Tensor,
        reference_body_pos_full: torch.Tensor | None,
        reference_body_quat_full: torch.Tensor | None,
    ) -> None:
        """Apply the selected reset state without changing motion/reference time."""
        self._fallen_init_mask[env_ids] = False
        self._fallen_init_axis[env_ids] = -1
        self._fallen_init_sign[env_ids] = 0.0
        self._recovery_severity[env_ids] = 0.0
        self._recovery_stage[env_ids] = -1
        if self._recovery_reset_sampler is None:
            self._update_recovery_reset_metrics()
            return

        synthetic_mask = self._reset_mode[env_ids] == RecoveryResetMode.SYNTHETIC
        if (synthetic_mask & self._sampled_motion_has_terrain[env_ids]).any():
            raise RuntimeError(
                "Internal reset invariant violated: a terrain motion was "
                "assigned synthetic fallen initialization."
            )
        if not synthetic_mask.any():
            self._update_recovery_reset_metrics()
            return
        if reference_body_pos_full is None or reference_body_quat_full is None:
            raise RuntimeError("Synthetic recovery reset is missing full-body transforms")
        result = self._recovery_reset_sampler.apply_synthetic_pose(
            env_ids=env_ids,
            synthetic_mask=synthetic_mask,
            root_pos=root_pos,
            root_ori=root_ori,
            root_ang_vel=root_ang_vel,
            env_origins=self._env.scene.env_origins,
            common_step_counter=int(
                getattr(self._env, "common_step_counter", 0)
            ),
            reference_body_pos_full=reference_body_pos_full,
            reference_body_quat_full=reference_body_quat_full,
        )
        fallen_env_ids = result["env_ids"]
        self._fallen_init_mask[fallen_env_ids] = True
        self._fallen_init_axis[fallen_env_ids] = result["axes"]
        self._fallen_init_sign[fallen_env_ids] = result["signs"]
        self._recovery_severity[fallen_env_ids] = (
            result["magnitudes_deg"] / 90.0
        )
        self._recovery_stage[fallen_env_ids] = int(result["stage"])
        self._update_recovery_reset_metrics()

    def _update_recovery_reset_metrics(self) -> None:
        self.metrics["recovery_reset/eligible_no_terrain"] = (
            self._recovery_reset_eligible.float()
        )
        self.metrics["recovery_reset/nominal"] = (
            self._reset_mode == RecoveryResetMode.NOMINAL
        ).float()
        self.metrics["recovery_reset/synthetic"] = (
            self._reset_mode == RecoveryResetMode.SYNTHETIC
        ).float()
        self.metrics["recovery_reset/severity"] = self._recovery_severity
        self.metrics["recovery_reset/stage"] = self._recovery_stage.float()

    def _resample_command(self, env_ids: Sequence[int]):
        """Resample clips and start times, then reset the robot with configured noise."""
        env_ids = torch.as_tensor(env_ids, dtype=torch.long, device=self.device)
        self.time_steps[env_ids] = 0
        freeze_motion_ids = (
            self.cfg.freeze_motion_sampling_on_episode_reset
            and not self.is_evaluating
            and not self._force_motion_resample_once
        )
        if len(env_ids) > 0:
            if self.is_evaluating:
                self.motion_ids[env_ids] = (
                    torch.arange(self.num_envs).to(self.device)
                    % self.motion_lib._num_motions  # noqa: SLF001
                )[env_ids]
                self.motion_start_time_steps[env_ids] = 0
            elif freeze_motion_ids:
                if (
                    self.cfg.resample_time_when_motion_sampling_frozen
                    and self.use_adaptive_sampling
                ):
                    sampled_times = self.motion_lib.sample_time_steps_for_motion_ids_adaptive(
                        self.motion_ids[env_ids]
                    )
                elif self.cfg.resample_time_when_motion_sampling_frozen:
                    sampled_times = self.motion_lib.sample_time_steps(
                        self.motion_ids[env_ids], truncate_time=None
                    )
                else:
                    sampled_times = self.motion_start_time_steps[env_ids]

                sampled_times = self._apply_motion_start_overrides(env_ids, sampled_times)
                self.motion_start_time_steps[env_ids] = sampled_times
            else:
                # New IDs are only safe at a synchronized terrain rebuild (or
                # with terrain disabled). Episode resets must keep the ID that
                # owns the existing terrain; evaluation must keep its sequence.
                if self.use_adaptive_sampling:
                    sampled_ids, sampled_times = self.motion_lib.sample_motion_ids_and_time_steps(
                        len(env_ids)
                    )
                    self.motion_ids[env_ids] = sampled_ids.to(self.motion_ids.dtype)
                    sampled_times = sampled_times.to(self.motion_start_time_steps.dtype)
                else:
                    self.motion_ids[env_ids] = self.motion_lib.sample_motions(len(env_ids))
                    sampled_times = self.motion_lib.sample_time_steps(
                        self.motion_ids[env_ids], truncate_time=None
                    )

                sampled_times = self._apply_motion_start_overrides(env_ids, sampled_times)
                self.motion_start_time_steps[env_ids] = sampled_times

            self.motion_num_steps[env_ids] = self.motion_lib.get_motion_num_steps(
                self.motion_ids[env_ids]
            )
            if self.num_future_frames > 1:
                self.future_motion_ids = self.motion_ids.repeat_interleave(self.num_future_frames)
                self.g1_anchor_future_motion_ids = self.motion_ids.repeat_interleave(
                    self.g1_anchor_num_future_frames
                )
                self.motion_num_steps[env_ids] = self.motion_lib.get_motion_num_steps(
                    self.motion_ids[env_ids]
                )

            # Update per-env first contact frame based on assigned motion
            # Recovery eligibility depends on the motion selected above. Terrain
            # motions remain nominal; exact reset quotas are consumed only by
            # the no-terrain subset.
            self._classify_sampled_motion_terrain(env_ids)
            self._assign_recovery_reset_modes(env_ids)
            self._assign_tracking_termination_exemptions(env_ids)
        if (
            self._force_motion_resample_once
            and len(env_ids) == self.num_envs
            and torch.equal(env_ids, torch.arange(self.num_envs, device=self.device))
        ):
            self._force_motion_resample_once = False

        wrapper = getattr(self._env, "wrapper", None)
        if (
            wrapper is not None
            and getattr(wrapper, "_motion_terrain_rebuild_pending", False)
            and len(env_ids) == self.num_envs
        ):
            wrapper.rebuild_motion_terrain_from_command()

        root_pos, root_ori, root_lin_vel, root_ang_vel = self._reference_root_state()

        self.running_ref_root_height[env_ids] = self.anchor_pos_w[env_ids, 2]

        # Skip reset randomizations during evaluation — they cause visible stumbling
        # at the start of rendered episodes and are only needed for training robustness.
        if not self.is_evaluating:
            terrain_reset_cfg = self.cfg.terrain_reset_randomization or {}
            terrain_env_ids = env_ids[
                self._sampled_motion_has_terrain[env_ids]
            ]
            background_env_ids = env_ids[
                ~self._sampled_motion_has_terrain[env_ids]
            ]
            range_keys = ["x", "y", "z", "roll", "pitch", "yaw"]

            def apply_root_randomization(
                target_env_ids: torch.Tensor,
                pose_range,
                velocity_range,
            ) -> None:
                if len(target_env_ids) == 0:
                    return
                pose_ranges = torch.tensor(
                    [
                        pose_range.get(key, (0.0, 0.0))
                        for key in range_keys
                    ],
                    device=self.device,
                )
                pose_samples = sample_uniform(
                    pose_ranges[:, 0],
                    pose_ranges[:, 1],
                    (len(target_env_ids), 6),
                    device=self.device,
                )
                root_pos[target_env_ids] += pose_samples[:, :3]
                orientations_delta = quat_from_euler_xyz(
                    pose_samples[:, 3],
                    pose_samples[:, 4],
                    pose_samples[:, 5],
                )
                root_ori[target_env_ids] = quat_mul(
                    orientations_delta, root_ori[target_env_ids]
                )

                velocity_ranges = torch.tensor(
                    [
                        velocity_range.get(key, (0.0, 0.0))
                        for key in range_keys
                    ],
                    device=self.device,
                )
                velocity_samples = sample_uniform(
                    velocity_ranges[:, 0],
                    velocity_ranges[:, 1],
                    (len(target_env_ids), 6),
                    device=self.device,
                )
                root_lin_vel[target_env_ids] += velocity_samples[:, :3]
                root_ang_vel[target_env_ids] += velocity_samples[:, 3:]

            # Background motions retain the current Anchor-scale reset noise.
            apply_root_randomization(
                background_env_ids,
                self.cfg.pose_range,
                self.cfg.velocity_range,
            )
            # Terrain motions use the historical Masked ten-times-smaller
            # reset ranges, configured independently below.
            apply_root_randomization(
                terrain_env_ids,
                terrain_reset_cfg.get("pose_range", self.cfg.pose_range),
                terrain_reset_cfg.get(
                    "velocity_range", self.cfg.velocity_range
                ),
            )

        # Handle DOF mismatch between motion library and robot
        motion_lib_joint_pos = self.joint_pos.clone()  # Shape: [num_envs, motion_lib_num_dof]
        motion_lib_joint_vel = self.joint_vel.clone()  # Shape: [num_envs, motion_lib_num_dof]

        if self.has_dof_mismatch:
            # Create full robot joint tensors and map using name-based indices
            joint_pos = torch.zeros(
                self.num_envs, self.robot_num_dof, dtype=torch.float32, device=self.device
            )
            joint_vel = torch.zeros(
                self.num_envs, self.robot_num_dof, dtype=torch.float32, device=self.device
            )
            joint_pos[:, self.body_joint_indices] = motion_lib_joint_pos
            joint_vel[:, self.body_joint_indices] = motion_lib_joint_vel
            joint_pos[:, self.extra_joint_indices] = self.extra_default_positions
            joint_vel[:, self.extra_joint_indices] = self.extra_default_velocities
        else:
            joint_pos = motion_lib_joint_pos
            joint_vel = motion_lib_joint_vel

        synthetic_mask = self._reset_mode[env_ids] == RecoveryResetMode.SYNTHETIC
        synthetic_env_ids = env_ids[synthetic_mask]
        nominal_env_ids = env_ids[~synthetic_mask]
        if not self.is_evaluating:
            # Collision placement uses the exact reference articulation for
            # synthetic fallen states. Nominal joint noise follows the same
            # terrain/background split as root-state noise.
            terrain_reset_cfg = self.cfg.terrain_reset_randomization or {}
            terrain_nominal_env_ids = nominal_env_ids[
                self._sampled_motion_has_terrain[nominal_env_ids]
            ]
            background_nominal_env_ids = nominal_env_ids[
                ~self._sampled_motion_has_terrain[nominal_env_ids]
            ]
            if len(background_nominal_env_ids) > 0:
                joint_pos[background_nominal_env_ids] += sample_uniform(
                    *self.cfg.joint_position_range,
                    (len(background_nominal_env_ids), joint_pos.shape[-1]),
                    joint_pos.device,
                )
            if len(terrain_nominal_env_ids) > 0:
                terrain_joint_position_range = terrain_reset_cfg.get(
                    "joint_position_range", self.cfg.joint_position_range
                )
                joint_pos[terrain_nominal_env_ids] += sample_uniform(
                    *terrain_joint_position_range,
                    (len(terrain_nominal_env_ids), joint_pos.shape[-1]),
                    joint_pos.device,
                )

            terrain_env_ids = env_ids[
                self._sampled_motion_has_terrain[env_ids]
            ]
            background_env_ids = env_ids[
                ~self._sampled_motion_has_terrain[env_ids]
            ]
            if len(background_env_ids) > 0:
                joint_vel[background_env_ids] += sample_uniform(
                    *self.cfg.joint_velocity_range,
                    (len(background_env_ids), joint_vel.shape[-1]),
                    joint_vel.device,
                )
            if len(terrain_env_ids) > 0:
                terrain_joint_velocity_range = terrain_reset_cfg.get(
                    "joint_velocity_range", self.cfg.joint_velocity_range
                )
                joint_vel[terrain_env_ids] += sample_uniform(
                    *terrain_joint_velocity_range,
                    (len(terrain_env_ids), joint_vel.shape[-1]),
                    joint_vel.device,
                )

        # Soft limits are a learning margin, not simulator hard limits. Preserve
        # the exact reference pose for proxy-placed synthetic states.
        if len(nominal_env_ids) > 0:
            nominal_limits = self.robot.data.soft_joint_pos_limits[nominal_env_ids]
            joint_pos[nominal_env_ids] = torch.clip(
                joint_pos[nominal_env_ids],
                nominal_limits[:, :, 0],
                nominal_limits[:, :, 1],
            )

        reference_body_pos_full = None
        reference_body_quat_full = None
        if len(synthetic_env_ids) > 0:
            current_steps = (
                self.motion_start_time_steps[synthetic_env_ids]
                + self.time_steps[synthetic_env_ids]
            )
            reference_body_pos_full = self.motion_lib.get_body_pos_w_full(
                self.motion_ids[synthetic_env_ids], current_steps
            ) + self._env.scene.env_origins[synthetic_env_ids, None, :]
            reference_body_quat_full = self.motion_lib.get_body_quat_w_full(
                self.motion_ids[synthetic_env_ids], current_steps
            )
        self._apply_recovery_reset(
            env_ids,
            root_pos,
            root_ori,
            root_ang_vel,
            reference_body_pos_full,
            reference_body_quat_full,
        )

        ####### Resetting Humaonid States #######
        self.robot.write_joint_state_to_sim(joint_pos[env_ids], joint_vel[env_ids], env_ids=env_ids)
        self.robot.write_root_state_to_sim(
            torch.cat(
                [
                    root_pos[env_ids],
                    root_ori[env_ids],
                    root_lin_vel[env_ids],
                    root_ang_vel[env_ids],
                ],
                dim=-1,
            ),
            env_ids=env_ids,
        )

        anchor_pos_w_repeat = self.anchor_pos_w[:, None, :].repeat(1, len(self.cfg.body_names), 1)
        anchor_quat_w_repeat = self.anchor_quat_w[:, None, :].repeat(1, len(self.cfg.body_names), 1)
        robot_anchor_pos_w_repeat = self.robot_anchor_pos_w[:, None, :].repeat(
            1, len(self.cfg.body_names), 1
        )
        robot_anchor_quat_w_repeat = self.robot_anchor_quat_w[:, None, :].repeat(
            1, len(self.cfg.body_names), 1
        )

        delta_pos_w = robot_anchor_pos_w_repeat  # Root position of the robot
        delta_pos_w[..., 2] = anchor_pos_w_repeat[..., 2]
        delta_ori_w = torch_transform.get_heading_q(
            quat_mul(robot_anchor_quat_w_repeat, quat_inv(anchor_quat_w_repeat))
        )

        self.body_quat_relative_w = quat_mul(delta_ori_w, self.body_quat_w)
        self.body_pos_relative_w = delta_pos_w + quat_apply(
            delta_ori_w, self.body_pos_w - anchor_pos_w_repeat
        )

    def capture_adaptive_sampling_step_context(self) -> None:
        """Capture the motion/frame state used for the next environment transition."""
        if not self.use_adaptive_sampling:
            return
        self._adaptive_step_motion_ids.copy_(self.motion_ids)
        self._adaptive_step_motion_time_steps.copy_(
            self.motion_start_time_steps + self.time_steps
        )

    def _update_adaptive_sampling_statistics(self) -> None:
        """Update adaptive statistics using pre-reset state for completed episodes."""
        motion_ids = self.motion_ids
        motion_time_steps = self.motion_start_time_steps + self.time_steps
        reset_mask = getattr(self._env, "reset_buf", None)
        if reset_mask is not None:
            motion_ids, motion_time_steps = select_adaptive_sampling_step_context(
                reset_mask,
                motion_ids,
                motion_time_steps,
                self._adaptive_step_motion_ids,
                self._adaptive_step_motion_time_steps,
            )
        self.motion_lib.update_adaptive_sampling(
            self._env.reset_terminated,
            motion_ids,
            motion_time_steps,
        )

    def _update_command(self):
        """Advance reference time, update sampling statistics, and wrap finished clips."""
        if self.use_adaptive_sampling:
            with common.Timer("update_adaptive_sampling"):
                self._update_adaptive_sampling_statistics()
        self.time_steps += 1
        env_ids = torch.where(
            self.time_steps + self.motion_start_time_steps
            >= self.motion_lib.get_time_step_total(self.motion_ids)
        )[0]
        self._resample_command(env_ids)

        self.capture_adaptive_sampling_step_context()

        # Exponential moving average update for running_ref_root_height.
        # Update the smoothed reference height.
        ema_alpha = 0.1  # Smoothing factor, adjust as needed
        self.running_ref_root_height = (
            ema_alpha * self.anchor_pos_w[:, 2] + (1 - ema_alpha) * self.running_ref_root_height
        )

    @property
    def future_time_steps(self) -> torch.Tensor:
        """Compute absolute time-step indices for all future reference frames.

        Clamps to the last valid frame of each motion to avoid out-of-bounds access.

        Returns:
            Flattened tensor of shape ``(num_envs * num_future_frames,)``.
        """
        return (
            torch.clip(
                self.future_time_steps_init
                + self.time_steps[:, None]
                + self.motion_start_time_steps[:, None],
                max=self.motion_num_steps[:, None] - 1,
            )
            .flatten()
            .long()
        )

    @property
    def g1_anchor_future_time_steps(self) -> torch.Tensor:
        """Compute absolute time-step indices for g1_anchor future reference frames.

        g1_anchor frames use 50Hz (0.02s) spacing — tighter than original G1 (0.1s).

        Returns:
            Flattened tensor of shape ``(num_envs * g1_anchor_num_future_frames,)``.
        """
        return (
            torch.clip(
                self.g1_anchor_future_time_steps_init
                + self.time_steps[:, None]
                + self.motion_start_time_steps[:, None],
                max=self.motion_num_steps[:, None] - 1,
            )
            .flatten()
            .long()
        )

    @property
    def g1_anchor_joint_pos_multi_future(self) -> torch.Tensor:
        """Return reference joint positions for g1_anchor future frames, flattened.

        Returns:
            Tensor of shape ``(num_envs, g1_anchor_num_future_frames * num_dof)``.
        """
        values = self.motion_lib.get_dof_pos(
            self.g1_anchor_future_motion_ids, self.g1_anchor_future_time_steps
        )
        return values[..., self.policy_joint_indices].reshape(self.num_envs, -1)

    @property
    def g1_anchor_joint_vel_multi_future(self) -> torch.Tensor:
        """Return reference joint velocities for g1_anchor future frames, flattened.

        Returns:
            Tensor of shape ``(num_envs, g1_anchor_num_future_frames * num_dof)``.
        """
        values = self.motion_lib.get_dof_vel(
            self.g1_anchor_future_motion_ids, self.g1_anchor_future_time_steps
        )
        return values[..., self.policy_joint_indices].reshape(self.num_envs, -1)

    @property
    def g1_anchor_root_rot_dif_l_multi_future(self) -> torch.Tensor:
        """Reference root orientation relative to current simulated robot, all g1_anchor future frames.

        Uses the single current robot_anchor_quat_w repeated for all future frames,
        matching the pattern of root_rot_dif_l_multi_future but at 50Hz spacing.

        Returns:
            Tensor of shape ``(num_envs, g1_anchor_num_future_frames * 6)``.
        """
        ref_root_quat = self.motion_lib.get_root_quat_w(
            self.g1_anchor_future_motion_ids, self.g1_anchor_future_time_steps
        )
        root_rot_dif = quat_mul(
            quat_inv(
                self.robot_anchor_quat_w.view(self.num_envs, 1, 4).repeat(
                    1, self.g1_anchor_num_future_frames, 1
                )
            ),
            ref_root_quat.view(self.num_envs, self.g1_anchor_num_future_frames, 4),
        )
        mat = matrix_from_quat(root_rot_dif)
        return mat[..., :2].reshape(mat.shape[0], -1)

    @property
    def g1_anchor_root_pos_dif_l_multi_future(self) -> torch.Tensor:
        """Reference root position relative to current simulated robot, all g1_anchor future frames.

        Position offset of reference anchor vs robot anchor, expressed in robot-local frame.
        Uses the single current robot_anchor_pos_w/quat_w repeated for all future frames.

        Returns:
            Tensor of shape ``(num_envs, g1_anchor_num_future_frames * 3)``.
        """
        anchor_pos_w = self.motion_lib.get_body_pos_w(
            self.g1_anchor_future_motion_ids, self.g1_anchor_future_time_steps
        )[:, self.motion_anchor_body_index].view(
            self.num_envs, self.g1_anchor_num_future_frames, 3
        )
        # Account for per-environment world offsets so that robot-relative
        # translation reflects tracking error, not env_spacing.
        env_origins = self._env.scene.env_origins.view(self.num_envs, 1, 3)
        anchor_pos_w = anchor_pos_w + env_origins
        robot_anchor_pos = self.robot_anchor_pos_w.view(self.num_envs, 1, 3).repeat(
            1, self.g1_anchor_num_future_frames, 1
        )
        robot_anchor_quat = self.robot_anchor_quat_w.view(self.num_envs, 1, 4).repeat(
            1, self.g1_anchor_num_future_frames, 1
        )
        pos_dif_l = quat_apply(quat_inv(robot_anchor_quat), anchor_pos_w - robot_anchor_pos)
        return pos_dif_l.view(self.num_envs, -1)

    # ==========================================================================
    # g1_anchor Ref-Diff Properties (Reference: reference-internal differences)
    # ==========================================================================

    @property
    def g1_anchor_root_pos_ref_dif_l_multi_future(self) -> torch.Tensor:
        """Reference root position at t→t+9 relative to reference root at t-1.

        Pure reference-internal position difference, expressed in the t-1 reference
        root's local frame. Does NOT use robot state.

        Returns:
            Tensor of shape ``(num_envs, g1_anchor_num_future_frames * 3)``.
        """
        # Reference root position and orientation at t-1
        ref_time_step_t_minus_1 = torch.clip(
            self.time_steps + self.motion_start_time_steps - 1,
            min=torch.zeros_like(self.motion_num_steps),
            max=self.motion_num_steps - 1,
        ).long()
        ref_root_pos_t_minus_1 = self.motion_lib.get_body_pos_w(
            self.motion_ids, ref_time_step_t_minus_1
        )[:, self.motion_anchor_body_index]
        ref_root_quat_t_minus_1 = self.motion_lib.get_root_quat_w(
            self.motion_ids, ref_time_step_t_minus_1
        )

        # Reference root position at future frames t→t+9
        anchor_pos_w = self.motion_lib.get_body_pos_w(
            self.g1_anchor_future_motion_ids, self.g1_anchor_future_time_steps
        )[:, self.motion_anchor_body_index].view(
            self.num_envs, self.g1_anchor_num_future_frames, 3
        )

        # Position difference in t-1's local frame
        ref_pos_base = ref_root_pos_t_minus_1.view(self.num_envs, 1, 3).repeat(
            1, self.g1_anchor_num_future_frames, 1
        )
        ref_quat_base = ref_root_quat_t_minus_1.view(self.num_envs, 1, 4).repeat(
            1, self.g1_anchor_num_future_frames, 1
        )
        pos_dif_l = quat_apply(quat_inv(ref_quat_base), anchor_pos_w - ref_pos_base)
        return pos_dif_l.view(self.num_envs, -1)

    @property
    def g1_anchor_gravity_dir_multi_future(self) -> torch.Tensor:
        """Gravity direction in reference anchor frame for g1_anchor future frames.

        Computes the world-frame down vector [0,0,-1] rotated into each future
        reference anchor body's local frame. Pure reference-internal information
        — does NOT use robot state.

        Returns:
            Tensor of shape ``(num_envs, g1_anchor_num_future_frames * 3)``.
        """
        anchor_quat_w = self.motion_lib.get_body_quat_w(
            self.g1_anchor_future_motion_ids, self.g1_anchor_future_time_steps
        )[:, self.motion_anchor_body_index].view(
            self.num_envs, self.g1_anchor_num_future_frames, 4
        )
        gravity_dir = quat_apply(
            quat_inv(anchor_quat_w),
            self.down_dir.view(self.num_envs, 1, 3).repeat(
                1, self.g1_anchor_num_future_frames, 1
            ),
        )
        return gravity_dir.reshape(self.num_envs, -1)

    # ==========================================================================
    # ==========================================================================

    def _set_debug_vis_impl(self, debug_vis: bool):
        """Create or toggle reference body and foot-contact markers."""
        if debug_vis:
            if not hasattr(self, "goal_pos_visualizer"):
                self.goal_pos_visualizer = VisualizationMarkers(
                    self.cfg.body_pos_visualizer_cfg.replace(
                        prim_path="/Visuals/goal_marker_sphere"
                    )
                )

                self.feet_contact_goal_visualizers = []

                for name in self.cfg.feet_body_names:
                    self.feet_contact_goal_visualizers.append(
                        VisualizationMarkers(
                            self.cfg.feet_contact_visualizer_cfg.replace(
                                prim_path="/Visuals/Command/goal/" + name
                            )
                        )
                    )

            self.goal_pos_visualizer.set_visibility(True)
            for i in range(len(self.cfg.feet_body_names)):
                self.feet_contact_goal_visualizers[i].set_visibility(True)

            # Contact center visualizers: deferred to _debug_vis_callback (lazy init)
            # because motion_lib is not yet available during super().__init__()

        else:
            if hasattr(self, "goal_pos_visualizer"):
                self.goal_pos_visualizer.set_visibility(False)
            if hasattr(self, "feet_contact_goal_visualizers"):
                for vis in self.feet_contact_goal_visualizers:
                    vis.set_visibility(False)

    def _debug_vis_callback(self, event):  # noqa: ARG002
        """Draw the reference body positions and foot-contact indicators."""
        if not self.robot.is_initialized:
            return

        if not hasattr(self, "goal_pos_visualizer"):
            return

        self.goal_pos_visualizer.visualize(self.body_pos_w.view(-1, 3))

        if hasattr(self, "feet_contact_goal_visualizers"):
            for i in range(len(self.cfg.body_names)):
                if self.cfg.body_names[i] == "left_ankle_roll_link":
                    self.feet_contact_goal_visualizers[0].visualize(
                        translations=self.body_pos_relative_w[:, i],
                        marker_indices=self.feet_l.int().reshape(-1),
                    )
                if self.cfg.body_names[i] == "right_ankle_roll_link":
                    self.feet_contact_goal_visualizers[1].visualize(
                        translations=self.body_pos_relative_w[:, i],
                        marker_indices=self.feet_r.int().reshape(-1),
                    )

        # Contact center visualization (lazy init on first callback)

@configclass
class TrackingCommandCfg(CommandTermCfg):
    """Configure G1 reference loading, masking, reset sampling, and visualization."""

    class_type: type = TrackingCommand

    asset_name: str = dataclasses.MISSING

    motion_lib_cfg: dict = None
    motion_file: str = None
    filter_motion_keys: list[str] = None
    anchor_body: str = dataclasses.MISSING
    body_names: list[str] = dataclasses.MISSING

    # Optional embodiment boundaries. Defaults retain G1 ordering and reset behavior.
    policy_joint_names: list[str] | None = None
    lower_body_joint_names: list[str] | None = None
    physical_root_body: str | None = None
    max_num_load_motions: int | None = None

    vr_3point_body: list[str] = []  # noqa: RUF012
    vr_3point_body_offset: list[list[float]] = []  # noqa: RUF012

    reward_point_body: list[str] = []  # noqa: RUF012
    reward_point_body_offset: list[list[float]] = []  # noqa: RUF012

    num_future_frames: int = 1
    dt_future_ref_frames: float = 0.1
    randomize_heading: bool = False

    freeze_frame_aug: bool = False
    freeze_frame_aug_prob: float = 0.1

    # g1_anchor future frames (50Hz, 0.02s spacing — tighter than 0.1s G1 frames)
    g1_anchor_num_future_frames: int = 10
    g1_anchor_dt_future_ref_frames: float = 0.02

    # Masked single-encoder information masking.  The selected type is held
    # in TrackingCommand and periodically resampled by an interval event.
    masked_mask_enabled: bool = False
    masked_num_mask_types: int = 2
    masked_mask_probs: list[float] | None = [1.0, 2.0]

    # Optional reset-only fallen-state sampling. The exact reset quota is
    # consumed only by motion-level no-terrain environments.
    recovery_reset_sampler: dict | None = None
    recovery_reset_during_evaluation: bool = False
    recovery_only_without_motion_terrain: bool = True
    # Training-only nominal-episode exemption probability; synthetic resets
    # always remain exempt. All tracking-error terms share the episode mask.
    tracking_termination_exemption_probability: float = 0.0
    # Optional reset-noise override for sampled terrain motions. Background
    # motions continue to use the standard pose/velocity/joint range fields.
    terrain_reset_randomization: dict | None = None
    # Stateless target-relative reward gate; no actor/critic observation is added.
    recovery_gate: dict | None = None

    # Always start from the first frame of the motion file during resampling
    # Useful for debugging and replaying specific motions from the beginning
    start_from_first_frame: bool = False

    # Sample each motion at most once (no duplicates across environments)
    # Requires num_envs <= num_available_motions, otherwise will error
    # Useful for replay/evaluation to ensure coverage of all unique motions
    sample_unique_motions: bool = False

    # Sample from the first N frames of the motion (random uniform in [0, N-1])
    # If set, this takes precedence over start_from_first_frame
    # Useful for adding slight variation while still starting near the beginning
    sample_from_n_initial_frames: int = None

    # When True, ordinary episode resets keep each env's assigned motion clip.
    # Call force_motion_resample_once() before a synchronized all-env reset to
    # start a new terrain/motion epoch.
    freeze_motion_sampling_on_episode_reset: bool = False

    # When motion IDs are frozen, ordinary episode resets still resample the
    # start frame inside the assigned clip. If adaptive sampling is enabled,
    # this samples bins within that fixed clip according to their difficulty.
    resample_time_when_motion_sampling_frozen: bool = True

    pose_range: dict[str, tuple[float, float]] = {}  # noqa: RUF012
    velocity_range: dict[str, tuple[float, float]] = {}  # noqa: RUF012

    joint_position_range: tuple[float, float] = (-0.52, 0.52)
    joint_velocity_range: tuple[float, float] = (-0, 0)

    body_pos_visualizer_cfg: VisualizationMarkersCfg = DEFORMABLE_TARGET_MARKER_CFG.replace(
        prim_path="/Visuals/goal_marker_sphere"
    )
    body_pos_visualizer_cfg.markers["target"].radius = 0.05
    body_pos_visualizer_cfg.markers["target"].visual_material = sim_utils.PreviewSurfaceCfg(
        diffuse_color=(1.0, 1.0, 0.0)
    )

    feet_contact_visualizer_cfg: VisualizationMarkersCfg = DEFORMABLE_TARGET_MARKER_CFG.replace(
        prim_path="/Visuals/goal_marker_sphere"
    )
    feet_contact_visualizer_cfg.markers = {  # noqa: RUF012
        "target_small": sim_utils.SphereCfg(
            radius=0.0001,
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(1.0, 0.0, 0.0)),
        ),
        "target_big": sim_utils.SphereCfg(
            radius=0.04,
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(1.0, 0.0, 0.0)),
        ),
    }

    waist_joints = ["waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint"]  # noqa: RUF012

    left_eef_deps = [  # noqa: RUF012
        "left_shoulder_pitch_joint",
        "left_shoulder_roll_joint",
        "left_shoulder_yaw_joint",
        "left_elbow_joint",
        "left_wrist_pitch_joint",
        "left_wrist_roll_joint",
        "left_wrist_yaw_joint",
    ]

    right_eef_deps = [  # noqa: RUF012
        "right_shoulder_pitch_joint",
        "right_shoulder_roll_joint",
        "right_shoulder_yaw_joint",
        "right_elbow_joint",
        "right_wrist_pitch_joint",
        "right_wrist_roll_joint",
        "right_wrist_yaw_joint",
    ]

    feet_body_names = ["left_ankle_roll_link", "right_ankle_roll_link"]  # noqa: RUF012
    cat_upper_body_poses: bool = False
    cat_upper_body_poses_prob: float = 0.5
    randomize_wrist_poses: bool = False
    randomize_wrist_prob: float = 0.3
    randomize_wrist_std: float = 0.1  # radians (~5.7 degrees)

    motion_lib_num_dof: int | None = None  # If None, assumes motion lib DOF matches robot DOF
    hand_default_positions: list[float] | None = (
        None  # Default positions for extra joints (e.g., hands)
    )
    hand_default_velocities: list[float] | None = (
        None  # Default velocities for extra joints (defaults to 0)
    )

def _get_body_indexes(command: TrackingCommand, body_names: list[str] | None) -> list[int]:
    """Return indices into command.cfg.body_names for the requested subset.

    Args:
        command: TrackingCommand instance whose cfg.body_names defines the full body list.
        body_names: Subset of body names to select. If None, return all indices.

    Returns:
        List of integer indices into ``command.cfg.body_names``.
    """
    return [
        idx
        for idx, body_name in enumerate(command.cfg.body_names)
        if body_names is None or body_name in body_names
    ]
