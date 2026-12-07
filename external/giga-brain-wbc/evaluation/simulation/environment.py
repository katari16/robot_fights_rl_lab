"""Shared MuJoCo environment profiles for cross-policy benchmarks."""

from __future__ import annotations
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import mujoco
import numpy as np

from evaluation.simulation.disturbance import DisturbanceConfig, DisturbanceScheduler, disturbance_config_for_profile
from evaluation.simulation.fallen_initialization import (
    FALLEN_ROOT_HEIGHT_M,
    FallenInitialization,
    apply_fallen_initialization,
    validate_fallen_init_ratio,
)

ENVIRONMENT_PROFILE_NAMES = ("tracking", "nominal")
TRACKING_SIM_DT = 0.005


@dataclass(frozen=True)
class BenchmarkEnvironmentConfig:
    """Resolved dynamics settings applied to one benchmark motion."""

    seed: int = 0
    profile: str = "tracking_training_domain"
    sim_dt: float = TRACKING_SIM_DT
    terrain_motion: bool = False
    fallen_init_ratio: float = 0.0
    fallen_root_height_m: float = FALLEN_ROOT_HEIGHT_M
    integrator: str = "implicit"
    solver_iterations: int = 5
    solver_ls_iterations: int = 8
    contact_time_constant_s: float = 0.02
    joint_limit_time_constant_s: float = 0.01
    use_implicit_position_actuators: bool = True
    ground_friction: tuple[float, float, float] = (1.0, 0.005, 0.0001)
    randomize_robot_material: bool = True
    material_num_buckets: int = 64
    static_friction_range: tuple[float, float] = (0.3, 1.6)
    dynamic_friction_range: tuple[float, float] = (0.3, 1.2)
    restitution_range: tuple[float, float] = (0.0, 0.5)
    randomize_body_mass: bool = True
    mass_body_names: tuple[str, ...] = (
        "torso_link",
        "left_wrist_yaw_link",
        "right_wrist_yaw_link",
    )
    mass_scale_range: tuple[float, float] = (0.8, 2.5)
    randomize_torso_com: bool = True
    torso_body_name: str = "torso_link"
    torso_com_offset_ranges_m: tuple[tuple[float, float], ...] = (
        (-0.025, 0.025),
        (-0.05, 0.05),
        (-0.05, 0.05),
    )
    randomize_joint_default_offset: bool = True
    joint_default_offset_range_rad: tuple[float, float] = (-0.01, 0.01)
    disturbance: DisturbanceConfig | None = None

    def as_dict(self) -> dict:
        return asdict(self)


def environment_config_for_profile(
    profile: str = "tracking",
    seed: int = 0,
    *,
    terrain_motion: bool = False,
    disturbance_enabled: bool = True,
    fallen_init_ratio: float = 0.0,
) -> BenchmarkEnvironmentConfig:
    fallen_init_ratio = validate_fallen_init_ratio(fallen_init_ratio)
    if profile == "tracking":
        return BenchmarkEnvironmentConfig(
            seed=seed,
            terrain_motion=terrain_motion,
            fallen_init_ratio=fallen_init_ratio,
            disturbance=(disturbance_config_for_profile("tracking", seed=seed, terrain_motion=terrain_motion) if disturbance_enabled else None),
        )
    if profile == "nominal":
        return BenchmarkEnvironmentConfig(
            seed=seed,
            profile="nominal_tracking_timestep",
            terrain_motion=terrain_motion,
            fallen_init_ratio=fallen_init_ratio,
            integrator="implicitfast",
            randomize_robot_material=False,
            use_implicit_position_actuators=False,
            randomize_body_mass=False,
            randomize_torso_com=False,
            randomize_joint_default_offset=False,
            disturbance=None,
        )
    raise ValueError(f"Unknown environment profile {profile!r}; expected one of " f"{ENVIRONMENT_PROFILE_NAMES}")


def environment_batch_metadata(
    profile: str,
    base_seed: int,
    *,
    disturbance_enabled: bool = True,
    fallen_init_ratio: float = 0.0,
    terrain_motion: bool = False,
) -> dict:
    config = environment_config_for_profile(
        profile,
        disturbance_enabled=disturbance_enabled,
        fallen_init_ratio=fallen_init_ratio,
        terrain_motion=terrain_motion,
    ).as_dict()
    config.pop("seed")
    if config["disturbance"] is not None:
        config["disturbance"].pop("seed")
    return {
        "profile": config["profile"],
        "base_seed": int(base_seed),
        "config": config,
    }


def save_environment_report(output_dir: Path, report: dict) -> dict:
    output_dir.mkdir(parents=True, exist_ok=True)
    report_path = output_dir / "benchmark_environment.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    compact = {key: value for key, value in report.items() if key != "events"}
    compact["report_file"] = str(report_path)
    return compact


def _restitution_to_damping_ratio(restitution: float) -> float:
    """Approximate PhysX restitution with MuJoCo's positive solref format."""

    if restitution <= 1e-8:
        return 1.0
    log_e = np.log(np.clip(restitution, 1e-8, 1.0 - 1e-8))
    return float(-log_e / np.sqrt(np.pi**2 + log_e**2))


class BenchmarkEnvironment:
    """Apply deterministic Tracking-domain randomization to a MuJoCo model."""

    def __init__(self, model: mujoco.MjModel, config: BenchmarkEnvironmentConfig):
        self.model = model
        self.config = config
        self.rng = np.random.default_rng(config.seed)
        self.samples: dict = {}
        self.joint_default_offset = np.zeros(model.nu, dtype=np.float64)
        self._apply_fixed_physics()
        self._apply_randomization()
        self.disturbance = DisturbanceScheduler(model, config.disturbance) if config.disturbance is not None else None

    def initialize_qpos(
        self,
        reference_qpos: np.ndarray,
        reset_joint_positions: np.ndarray | None,
    ) -> tuple[np.ndarray, FallenInitialization]:
        """Apply the shared, deterministic benchmark initialization policy."""

        reference_qpos = np.asarray(reference_qpos, dtype=np.float64)
        if reset_joint_positions is None:
            if self.config.fallen_init_ratio > 0.0:
                raise ValueError("reset_joint_positions is required when fallen initialization " "is enabled")
            joint_qpos_indices = np.empty(0, dtype=np.int64)
            reset_joint_positions = np.empty(0, dtype=np.float64)
        else:
            reset_joint_positions = np.asarray(reset_joint_positions, dtype=np.float64)
            if reset_joint_positions.shape != (self.model.nu,):
                raise ValueError("Expected reset_joint_positions shape " f"{(self.model.nu,)}, got {reset_joint_positions.shape}")
            actuator_joint_ids = self.model.actuator_trnid[:, 0]
            joint_qpos_indices = self.model.jnt_qposadr[actuator_joint_ids]

        ground_height_m = float(reference_qpos[2] - self.model.qpos0[2]) if self.config.terrain_motion else 0.0
        initialized_qpos, initialization = apply_fallen_initialization(
            reference_qpos,
            joint_qpos_indices,
            reset_joint_positions,
            self.config.fallen_init_ratio,
            self.config.seed,
            root_height_m=self.config.fallen_root_height_m,
            ground_height_m=ground_height_m,
        )
        self.samples["fallen_initialization"] = initialization.as_dict()
        return initialized_qpos, initialization

    def _required_id(self, obj_type, name: str) -> int:
        object_id = mujoco.mj_name2id(self.model, obj_type, name)
        if object_id < 0:
            raise ValueError(f"MuJoCo model is missing required object {name!r}")
        return object_id

    def _apply_fixed_physics(self) -> None:
        config = self.config
        self.model.opt.timestep = config.sim_dt
        integrators = {
            "implicit": mujoco.mjtIntegrator.mjINT_IMPLICIT,
            "implicitfast": mujoco.mjtIntegrator.mjINT_IMPLICITFAST,
        }
        if config.integrator not in integrators:
            raise ValueError(f"Unsupported MuJoCo integrator {config.integrator!r}; " f"expected one of {tuple(integrators)}")
        self.model.opt.integrator = integrators[config.integrator]
        self.model.opt.iterations = config.solver_iterations
        self.model.opt.ls_iterations = config.solver_ls_iterations
        floor_id = self._required_id(mujoco.mjtObj.mjOBJ_GEOM, "floor")
        self.model.geom_friction[floor_id] = config.ground_friction
        positive_pair_solref = self.model.pair_solref[:, 0] > 0.0
        self.model.pair_solref[positive_pair_solref, 0] = np.maximum(
            self.model.pair_solref[positive_pair_solref, 0],
            config.contact_time_constant_s,
        )
        positive_joint_solref = self.model.jnt_solref[:, 0] > 0.0
        self.model.jnt_solref[positive_joint_solref, 0] = np.maximum(
            self.model.jnt_solref[positive_joint_solref, 0],
            config.joint_limit_time_constant_s,
        )
        self.samples["floor_geom_id"] = floor_id

    def configure_position_actuators(
        self,
        kps: np.ndarray,
        kds: np.ndarray,
        torque_limits: np.ndarray,
    ) -> None:
        expected_shape = (self.model.nu,)
        kps = np.asarray(kps, dtype=np.float64)
        kds = np.asarray(kds, dtype=np.float64)
        torque_limits = np.asarray(torque_limits, dtype=np.float64)
        for name, values in (
            ("kps", kps),
            ("kds", kds),
            ("torque_limits", torque_limits),
        ):
            if values.shape != expected_shape:
                raise ValueError(f"Expected {name} shape {expected_shape}, got {values.shape}")
        if not np.all(self.model.actuator_trntype == mujoco.mjtTrn.mjTRN_JOINT):
            raise ValueError("Benchmark position control requires joint actuators")

        self.model.actuator_gaintype[:] = mujoco.mjtGain.mjGAIN_FIXED
        self.model.actuator_biastype[:] = mujoco.mjtBias.mjBIAS_AFFINE
        self.model.actuator_gainprm[:] = 0.0
        self.model.actuator_biasprm[:] = 0.0
        self.model.actuator_gainprm[:, 0] = kps
        self.model.actuator_biasprm[:, 1] = -kps
        self.model.actuator_biasprm[:, 2] = -kds
        self.model.actuator_forcelimited[:] = True
        self.model.actuator_forcerange[:, 0] = -torque_limits
        self.model.actuator_forcerange[:, 1] = torque_limits
        self.samples["position_actuators"] = {
            "implementation": "mujoco_affine_position_pd",
            "parameter_source": "caller_policy",
            "kp": kps.tolist(),
            "kd": kds.tolist(),
            "torque_limits_nm": torque_limits.tolist(),
        }

    def _apply_randomization(self) -> None:
        config = self.config
        if config.randomize_robot_material:
            self._randomize_materials()
        if config.randomize_body_mass:
            mass_scales = {}
            for name in config.mass_body_names:
                body_id = self._required_id(mujoco.mjtObj.mjOBJ_BODY, name)
                scale = float(self.rng.uniform(*config.mass_scale_range))
                self.model.body_mass[body_id] *= scale
                self.model.body_inertia[body_id] *= scale
                mass_scales[name] = scale
            self.samples["body_mass_scales"] = mass_scales
        if config.randomize_torso_com:
            body_id = self._required_id(mujoco.mjtObj.mjOBJ_BODY, config.torso_body_name)
            ranges = np.asarray(config.torso_com_offset_ranges_m)
            offset = self.rng.uniform(ranges[:, 0], ranges[:, 1])
            self.model.body_ipos[body_id] += offset
            self.samples["torso_com_offset_m"] = offset.tolist()
        if config.randomize_joint_default_offset:
            self.joint_default_offset[:] = self.rng.uniform(
                *config.joint_default_offset_range_rad,
                self.model.nu,
            )
            self.samples["joint_default_offset_rad"] = self.joint_default_offset.tolist()
        mujoco.mj_setConst(self.model, mujoco.MjData(self.model))

    def _randomize_materials(self) -> None:
        config = self.config
        buckets = np.column_stack(
            (
                self.rng.uniform(*config.static_friction_range, config.material_num_buckets),
                self.rng.uniform(*config.dynamic_friction_range, config.material_num_buckets),
                self.rng.uniform(*config.restitution_range, config.material_num_buckets),
            )
        )
        robot_geom_ids = np.flatnonzero(self.model.geom_bodyid > 0)
        bucket_ids = self.rng.integers(0, config.material_num_buckets, size=len(robot_geom_ids))
        geom_material = {int(geom_id): buckets[int(bucket_id)] for geom_id, bucket_id in zip(robot_geom_ids, bucket_ids, strict=True)}
        floor_id = int(self.samples["floor_geom_id"])
        floor_material = np.asarray([1.0, 1.0, 0.0])
        for geom_id, (_, dynamic, restitution) in geom_material.items():
            self.model.geom_friction[geom_id, 0] = dynamic
            self.model.geom_solref[geom_id, 1] = _restitution_to_damping_ratio(restitution)
        for pair_id in range(self.model.npair):
            geom1 = int(self.model.pair_geom1[pair_id])
            geom2 = int(self.model.pair_geom2[pair_id])
            material1 = floor_material if geom1 == floor_id else geom_material.get(geom1)
            material2 = floor_material if geom2 == floor_id else geom_material.get(geom2)
            if material1 is None or material2 is None:
                continue
            combined_dynamic = float(material1[1] * material2[1])
            combined_restitution = float(material1[2] * material2[2])
            self.model.pair_friction[pair_id, :2] = combined_dynamic
            self.model.pair_solref[pair_id, 1] = _restitution_to_damping_ratio(combined_restitution)
        self.samples["robot_material_buckets"] = buckets.tolist()
        self.samples["robot_geom_bucket_ids"] = {
            str(int(geom_id)): int(bucket_id) for geom_id, bucket_id in zip(robot_geom_ids, bucket_ids, strict=True)
        }
        self.samples["material_mapping"] = {
            "mujoco_sliding_friction": "product of sampled dynamic coefficients",
            "mujoco_restitution": "damped-contact approximation via solref damping ratio",
            "static_friction": "sampled and reported; MuJoCo has one sliding coefficient",
        }

    def reset(self, data: mujoco.MjData) -> None:
        if self.disturbance is not None:
            self.disturbance.reset(data)

    def apply_wrenches(self, data: mujoco.MjData) -> None:
        if self.disturbance is not None:
            self.disturbance.apply_wrenches(data)

    def advance_control_step(self, data: mujoco.MjData, dt: float) -> None:
        if self.disturbance is not None:
            self.disturbance.advance_control_step(data, dt)

    def report(self) -> dict:
        disturbance_report = self.disturbance.report() if self.disturbance is not None else {"enabled": False, "events": []}
        return {
            "profile": self.config.profile,
            "config": self.config.as_dict(),
            "samples": self.samples,
            "disturbance": {key: value for key, value in disturbance_report.items() if key != "events"},
            "events": disturbance_report.get("events", []),
        }
