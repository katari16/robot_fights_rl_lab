"""Exact-quota reset sampling and collision-aware fallen initialization."""

from __future__ import annotations

from enum import IntEnum

from isaaclab.utils.math import quat_apply, quat_from_euler_xyz, quat_inv, quat_mul
import torch

from giga_brain_wbc.envs.recovery.collision import CollisionProxyModel
from giga_brain_wbc.envs.recovery.sampling import exact_ratio_cycle


class RecoveryResetMode(IntEnum):
    NOMINAL = 0
    SYNTHETIC = 1


class RecoveryResetSampler:
    """Sample fallen resets only from the caller-provided eligible environment set."""

    def __init__(
        self,
        cfg: dict,
        device: torch.device,
        full_body_names: list[str],
    ):
        self.cfg = cfg
        self.device = device
        self.synthetic_probability = float(cfg.get("synthetic_probability", 0.30))
        if not 0.0 <= self.synthetic_probability <= 1.0:
            raise ValueError("synthetic_probability must be between 0 and 1")
        self._mode_queue = torch.empty(0, dtype=torch.long, device=device)

        twist_cfg = cfg.get("local_z_twist", {})
        self.local_z_twist_enabled = bool(twist_cfg.get("enabled", True))
        self.local_z_twist_probability = float(twist_cfg.get("probability", 0.80))
        self.local_z_twist_max_angle_deg = float(
            twist_cfg.get("max_angle_deg", 45.0)
        )
        self.local_z_twist_scale_with_fall_sine = bool(
            twist_cfg.get("scale_with_fall_sine", True)
        )
        if not 0.0 <= self.local_z_twist_probability <= 1.0:
            raise ValueError("local_z_twist.probability must be between 0 and 1")
        if not 0.0 <= self.local_z_twist_max_angle_deg <= 180.0:
            raise ValueError("local_z_twist.max_angle_deg must be between 0 and 180")
        self._twist_queue = torch.empty(0, dtype=torch.bool, device=device)

        self.curriculum_step_boundaries = [
            int(value) for value in cfg.get("curriculum_step_boundaries", [])
        ]
        if self.curriculum_step_boundaries != sorted(self.curriculum_step_boundaries):
            raise ValueError("curriculum_step_boundaries must be sorted")
        self.tilt_ranges_deg = [
            (float(bounds[0]), float(bounds[1]))
            for bounds in cfg.get("tilt_ranges_deg", [[90.0, 90.0]])
        ]
        if len(self.tilt_ranges_deg) != len(self.curriculum_step_boundaries) + 1:
            raise ValueError(
                "tilt_ranges_deg must contain one range per curriculum stage"
            )
        for low, high in self.tilt_ranges_deg:
            if low < 0.0 or high < low or high > 180.0:
                raise ValueError(f"Invalid recovery tilt range: {low}..{high}")

        axis_map = {"x": 0, "y": 1}
        self.axis_options = [
            axis_map[name] for name in cfg.get("axes", ["x", "y"]) if name in axis_map
        ]
        if not self.axis_options:
            raise ValueError("Recovery reset axes must include world x or world y")

        proxy_asset = cfg.get("collision_proxy_asset")
        proxy_urdf = cfg.get("collision_proxy_urdf")
        if not proxy_asset or not proxy_urdf:
            raise ValueError(
                "Recovery reset requires collision_proxy_asset and collision_proxy_urdf"
            )
        self.collision_proxy = CollisionProxyModel(
            proxy_asset,
            proxy_urdf,
            full_body_names,
            device,
        )

        clearance = cfg.get("ground_clearance_range_m", [0.005, 0.015])
        self.ground_clearance_range = (float(clearance[0]), float(clearance[1]))
        if (
            self.ground_clearance_range[0] < 0.0
            or self.ground_clearance_range[1] < self.ground_clearance_range[0]
        ):
            raise ValueError("ground_clearance_range_m must be non-negative and sorted")

        angular_velocity = cfg.get("fall_axis_ang_vel_range_rad_s", [0.0, 0.5])
        self.fall_axis_ang_vel_range = (
            float(angular_velocity[0]),
            float(angular_velocity[1]),
        )
        if (
            self.fall_axis_ang_vel_range[0] < 0.0
            or self.fall_axis_ang_vel_range[1] < self.fall_axis_ang_vel_range[0]
        ):
            raise ValueError("fall_axis_ang_vel_range_rad_s must be non-negative and sorted")

    def _consume_queue(self, count: int, *, twist: bool = False) -> torch.Tensor:
        chunks = []
        queue_name = "_twist_queue" if twist else "_mode_queue"
        queue = getattr(self, queue_name)
        while count > 0:
            if len(queue) == 0:
                if twist:
                    queue = exact_ratio_cycle(
                        self.local_z_twist_probability,
                        False,
                        True,
                        dtype=torch.bool,
                        device=self.device,
                    )
                else:
                    queue = exact_ratio_cycle(
                        self.synthetic_probability,
                        RecoveryResetMode.NOMINAL,
                        RecoveryResetMode.SYNTHETIC,
                        dtype=torch.long,
                        device=self.device,
                    )
            take = min(count, len(queue))
            chunks.append(queue[:take])
            queue = queue[take:]
            count -= take
        setattr(self, queue_name, queue)
        if chunks:
            return torch.cat(chunks)
        return torch.empty(
            0,
            dtype=torch.bool if twist else torch.long,
            device=self.device,
        )

    def sample_modes(self, eligible_count: int) -> torch.Tensor:
        """Consume exact nominal/synthetic quotas for no-terrain envs only."""
        return self._consume_queue(int(eligible_count))

    def curriculum_stage(self, common_step_counter: int) -> int:
        return sum(
            common_step_counter >= boundary
            for boundary in self.curriculum_step_boundaries
        )

    def apply_synthetic_pose(
        self,
        env_ids: torch.Tensor,
        synthetic_mask: torch.Tensor,
        root_pos: torch.Tensor,
        root_ori: torch.Tensor,
        root_ang_vel: torch.Tensor,
        env_origins: torch.Tensor,
        common_step_counter: int,
        reference_body_pos_full: torch.Tensor,
        reference_body_quat_full: torch.Tensor,
    ) -> dict[str, torch.Tensor | int]:
        """Apply world-x/y fall, local-z twist, and proxy-ground placement."""
        synthetic_env_ids = env_ids[synthetic_mask]
        stage = self.curriculum_stage(common_step_counter)
        if len(synthetic_env_ids) == 0:
            return {"env_ids": synthetic_env_ids, "stage": stage}

        count = len(synthetic_env_ids)
        low_deg, high_deg = self.tilt_ranges_deg[stage]
        magnitudes_deg = low_deg + torch.rand(
            count, device=self.device
        ) * (high_deg - low_deg)
        signs = torch.where(
            torch.rand(count, device=self.device) < 0.5,
            -torch.ones(count, device=self.device),
            torch.ones(count, device=self.device),
        )
        angles = torch.deg2rad(magnitudes_deg * signs)
        axis_options = torch.tensor(
            self.axis_options, dtype=torch.long, device=self.device
        )
        axes = axis_options[
            torch.randint(len(axis_options), (count,), device=self.device)
        ]
        delta_rpy = torch.zeros(
            count, 3, dtype=root_ori.dtype, device=self.device
        )
        delta_rpy[torch.arange(count, device=self.device), axes] = angles.to(
            root_ori.dtype
        )
        fall_quat = quat_from_euler_xyz(
            delta_rpy[:, 0], delta_rpy[:, 1], delta_rpy[:, 2]
        )
        fallen_root_quat = quat_mul(fall_quat, root_ori[synthetic_env_ids])

        twist_active = self._consume_queue(count, twist=True)
        twist_bound_deg = torch.full(
            (count,),
            self.local_z_twist_max_angle_deg,
            dtype=root_ori.dtype,
            device=self.device,
        )
        if self.local_z_twist_scale_with_fall_sine:
            twist_bound_deg *= torch.sin(torch.deg2rad(magnitudes_deg)).to(
                root_ori.dtype
            )
        sampled_twist_deg = (
            2.0 * torch.rand(count, device=self.device, dtype=root_ori.dtype) - 1.0
        ) * twist_bound_deg
        twist_angle_deg = torch.where(
            twist_active if self.local_z_twist_enabled else torch.zeros_like(twist_active),
            sampled_twist_deg,
            torch.zeros_like(sampled_twist_deg),
        )
        zeros = torch.zeros_like(twist_angle_deg)
        twist_quat = quat_from_euler_xyz(
            zeros, zeros, torch.deg2rad(twist_angle_deg)
        )
        final_root_quat = quat_mul(fallen_root_quat, twist_quat)
        final_root_quat /= torch.linalg.vector_norm(
            final_root_quat, dim=-1, keepdim=True
        ).clamp_min(torch.finfo(final_root_quat.dtype).eps)

        if reference_body_pos_full.shape[0] != count:
            raise ValueError("Full reference transforms must cover synthetic envs only")
        reference_root_pos = reference_body_pos_full[:, 0]
        reference_root_quat = reference_body_quat_full[:, 0]
        total_delta = quat_mul(final_root_quat, quat_inv(reference_root_quat))
        body_pos_relative = quat_apply(
            total_delta[:, None, :].expand(-1, reference_body_pos_full.shape[1], -1),
            reference_body_pos_full - reference_root_pos[:, None, :],
        )
        body_quat_fallen = quat_mul(
            total_delta[:, None, :].expand(-1, reference_body_quat_full.shape[1], -1),
            reference_body_quat_full,
        )
        min_relative_z = self.collision_proxy.minimum_relative_height(
            body_pos_relative,
            body_quat_fallen,
        )
        clearance_low, clearance_high = self.ground_clearance_range
        clearance_high -= self.collision_proxy.maximum_support_margin_m
        if clearance_high < clearance_low:
            raise ValueError(
                "Collision-proxy support margin exceeds ground-clearance range"
            )
        sampled_clearance = clearance_low + torch.rand(
            count, device=self.device
        ) * (clearance_high - clearance_low)
        root_height = sampled_clearance - min_relative_z
        root_pos[synthetic_env_ids, 2] = (
            env_origins[synthetic_env_ids, 2] + root_height
        )
        root_ori[synthetic_env_ids] = final_root_quat

        low_velocity, high_velocity = self.fall_axis_ang_vel_range
        angular_velocity_delta = signs * (
            low_velocity
            + torch.rand(count, device=self.device)
            * (high_velocity - low_velocity)
        )
        root_ang_vel[synthetic_env_ids, axes] += angular_velocity_delta.to(
            root_ang_vel.dtype
        )
        return {
            "env_ids": synthetic_env_ids,
            "stage": stage,
            "axes": axes,
            "signs": signs,
            "magnitudes_deg": magnitudes_deg,
            "root_height": root_height,
            "ground_clearance": sampled_clearance,
            "fall_axis_ang_vel_delta": angular_velocity_delta,
            "local_z_twist_active": twist_active,
            "local_z_twist_angle_deg": twist_angle_deg,
            "local_z_twist_delta_max_deg": twist_bound_deg,
            "final_root_quat": final_root_quat,
        }
