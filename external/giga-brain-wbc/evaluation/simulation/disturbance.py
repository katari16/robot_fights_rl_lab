"""Tracking training disturbances for synchronous MuJoCo benchmarks."""

from __future__ import annotations
from dataclasses import asdict, dataclass

import mujoco
import numpy as np

DISTURBANCE_PROFILE_NAMES = ("tracking", "training", "short-motion")


@dataclass(frozen=True)
class DisturbanceConfig:
    seed: int = 0
    profile: str = "tracking_short_motion"
    velocity_push_enabled: bool = True
    initial_velocity_interval_s: tuple[float, float] = (2.0, 5.0)
    velocity_interval_s: tuple[float, float] = (2.0, 5.0)
    velocity_ranges: tuple[tuple[float, float], ...] = (
        (-0.5, 0.5),
        (-0.5, 0.5),
        (-0.2, 0.2),
        (-0.52, 0.52),
        (-0.52, 0.52),
        (-0.78, 0.78),
    )
    sample_wrench_on_reset: bool = True
    wrench_interval_s: tuple[float, float] = (0.0, 2.0)
    force_range_n: tuple[float, float] = (-5.0, 5.0)
    torque_range_nm: tuple[float, float] = (-0.3, 0.3)
    body_names: tuple[str, ...] = (
        "torso_link",
        "left_wrist_yaw_link",
        "right_wrist_yaw_link",
    )

    def as_dict(self) -> dict:
        return asdict(self)


def disturbance_config_for_profile(profile: str, seed: int = 0, *, terrain_motion: bool = False) -> DisturbanceConfig:
    terrain_velocity_ranges = (
        (-0.05, 0.05),
        (-0.05, 0.05),
        (-0.02, 0.02),
        (-0.052, 0.052),
        (-0.052, 0.052),
        (-0.078, 0.078),
    )
    if profile == "tracking":
        return DisturbanceConfig(
            seed=seed,
            velocity_push_enabled=not terrain_motion,
        )
    if profile == "training":
        return DisturbanceConfig(
            seed=seed,
            profile="tracking_training_timing",
            initial_velocity_interval_s=(4.0, 6.0),
            velocity_interval_s=(4.0, 6.0),
            velocity_ranges=(terrain_velocity_ranges if terrain_motion else DisturbanceConfig.velocity_ranges),
            sample_wrench_on_reset=False,
            wrench_interval_s=(2.0, 5.0),
        )
    if profile == "short-motion":
        return DisturbanceConfig(
            seed=seed,
            velocity_push_enabled=not terrain_motion,
        )
    raise ValueError(f"Unknown disturbance profile {profile!r}; " f"expected one of {DISTURBANCE_PROFILE_NAMES}")


class DisturbanceScheduler:
    def __init__(self, model: mujoco.MjModel, config: DisturbanceConfig) -> None:
        self.model = model
        self.config = config
        self.rng = np.random.default_rng(config.seed)
        self.body_ids = np.asarray(
            [self._required_body_id(name) for name in config.body_names],
            dtype=np.int32,
        )
        free_joint_ids = np.flatnonzero(model.jnt_type == mujoco.mjtJoint.mjJNT_FREE)
        if len(free_joint_ids) != 1:
            raise ValueError("Disturbance requires exactly one free root joint; " f"found {len(free_joint_ids)}")
        self.root_body_id = int(model.jnt_bodyid[free_joint_ids[0]])
        velocity_ranges = np.asarray(config.velocity_ranges, dtype=np.float64)
        if velocity_ranges.shape != (6, 2):
            raise ValueError("velocity_ranges must contain six (lower, upper) pairs")
        self.velocity_lower = velocity_ranges[:, 0]
        self.velocity_upper = velocity_ranges[:, 1]
        self.time_s = 0.0
        self.velocity_time_left_s = 0.0
        self.wrench_time_left_s = 0.0
        self.local_forces = np.zeros((len(self.body_ids), 3), dtype=np.float64)
        self.local_torques = np.zeros_like(self.local_forces)
        self.events: list[dict] = []

    def _required_body_id(self, name: str) -> int:
        body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, name)
        if body_id < 0:
            raise ValueError(f"Disturbance body is missing from MuJoCo model: {name}")
        return body_id

    def _sample_interval(self, interval: tuple[float, float]) -> float:
        return float(self.rng.uniform(interval[0], interval[1]))

    def reset(self, data: mujoco.MjData) -> None:
        self.rng = np.random.default_rng(self.config.seed)
        self.time_s = 0.0
        self.velocity_time_left_s = (
            self._sample_interval(self.config.initial_velocity_interval_s) if self.config.velocity_push_enabled else float("inf")
        )
        self.local_forces.fill(0.0)
        self.local_torques.fill(0.0)
        self.events.clear()
        data.xfrc_applied[:] = 0.0
        if self.config.sample_wrench_on_reset:
            self._resample_wrench()
        else:
            self.wrench_time_left_s = self._sample_interval(self.config.wrench_interval_s)

    def _resample_wrench(self) -> None:
        self.local_forces[:] = self.rng.uniform(
            self.config.force_range_n[0],
            self.config.force_range_n[1],
            self.local_forces.shape,
        )
        self.local_torques[:] = self.rng.uniform(
            self.config.torque_range_nm[0],
            self.config.torque_range_nm[1],
            self.local_torques.shape,
        )
        self.events.append(
            {
                "time_s": self.time_s,
                "type": "wrench_resample",
                "body_names": list(self.config.body_names),
                "forces_local_n": self.local_forces.tolist(),
                "torques_local_nm": self.local_torques.tolist(),
            }
        )
        self.wrench_time_left_s = self._sample_interval(self.config.wrench_interval_s)

    def apply_wrenches(self, data: mujoco.MjData) -> None:
        data.xfrc_applied[:] = 0.0
        for index, body_id in enumerate(self.body_ids):
            rotation_world_from_body = data.xmat[body_id].reshape(3, 3)
            data.xfrc_applied[body_id, :3] = rotation_world_from_body @ self.local_forces[index]
            data.xfrc_applied[body_id, 3:] = rotation_world_from_body @ self.local_torques[index]

    def advance_control_step(self, data: mujoco.MjData, dt: float) -> None:
        self.time_s += float(dt)
        self.velocity_time_left_s -= float(dt)
        self.wrench_time_left_s -= float(dt)
        if self.config.velocity_push_enabled and self.velocity_time_left_s < 1e-6:
            velocity_delta_world = self.rng.uniform(self.velocity_lower, self.velocity_upper)
            data.qvel[:3] += velocity_delta_world[:3]
            rotation_world_from_root = data.xmat[self.root_body_id].reshape(3, 3)
            data.qvel[3:6] += rotation_world_from_root.T @ velocity_delta_world[3:]
            self.events.append(
                {
                    "time_s": self.time_s,
                    "type": "velocity_push",
                    "delta_world": velocity_delta_world.tolist(),
                }
            )
            self.velocity_time_left_s = self._sample_interval(self.config.velocity_interval_s)
        if self.wrench_time_left_s < 1e-6:
            self._resample_wrench()

    def report(self) -> dict:
        return {
            "enabled": True,
            "config": self.config.as_dict(),
            "velocity_push_count": sum(event["type"] == "velocity_push" for event in self.events),
            "wrench_resample_count": sum(event["type"] == "wrench_resample" for event in self.events),
            "events": list(self.events),
        }
