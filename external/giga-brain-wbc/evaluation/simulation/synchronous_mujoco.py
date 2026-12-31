"""Deterministic MuJoCo stepping for policy evaluation."""

from __future__ import annotations
from dataclasses import dataclass, replace
from pathlib import Path

import mujoco
import mujoco.viewer
import numpy as np

from evaluation.simulation.environment import (
    BenchmarkEnvironment,
    BenchmarkEnvironmentConfig,
    environment_config_for_profile,
)
from evaluation.simulation.fallen_initialization import FallenInitialization


@dataclass
class BenchmarkState:
    mj_data: mujoco.MjData


class SynchronousMujocoSim:
    """Apply one position target for an exact number of MuJoCo substeps."""

    def __init__(
        self,
        xml_path: str | Path,
        init_qpos: np.ndarray,
        kps: np.ndarray,
        kds: np.ndarray,
        torque_limit: np.ndarray,
        ctrl_dt: float = 0.02,
        sim_dt: float | None = None,
        headless: bool = True,
        model: mujoco.MjModel | None = None,
        environment_config: BenchmarkEnvironmentConfig | None = None,
        disturbance_config=None,
        reset_joint_positions: np.ndarray | None = None,
    ) -> None:
        if environment_config is None:
            environment_config = environment_config_for_profile("nominal")
        if disturbance_config is not None:
            environment_config = replace(environment_config, disturbance=disturbance_config)
        resolved_sim_dt = environment_config.sim_dt if sim_dt is None else sim_dt
        substeps = ctrl_dt / resolved_sim_dt
        if not np.isclose(substeps, round(substeps)):
            raise ValueError("ctrl_dt must be an integer multiple of sim_dt")

        self.ctrl_dt = float(ctrl_dt)
        self.sim_dt = float(resolved_sim_dt)
        self.num_sim_substeps = int(round(substeps))
        self.mj_model = mujoco.MjModel.from_xml_path(str(xml_path)) if model is None else model
        raw_init_qpos = np.asarray(init_qpos, dtype=np.float64).copy()
        self.kps = np.asarray(kps, dtype=np.float64)
        self.kds = np.asarray(kds, dtype=np.float64)
        self.torque_limit = np.asarray(torque_limit, dtype=np.float64)
        if raw_init_qpos.shape != (self.mj_model.nq,):
            raise ValueError(f"Expected init_qpos shape {(self.mj_model.nq,)}, " f"got {raw_init_qpos.shape}")
        self.environment = BenchmarkEnvironment(self.mj_model, environment_config)
        self.init_qpos = raw_init_qpos
        self.fallen_initialization: FallenInitialization
        self.configure_initial_state(raw_init_qpos, reset_joint_positions)
        expected_action_shape = (self.mj_model.nu,)
        for name, value in (
            ("kps", self.kps),
            ("kds", self.kds),
            ("torque_limit", self.torque_limit),
        ):
            if value.shape != expected_action_shape:
                raise ValueError(f"Expected {name} shape {expected_action_shape}, got {value.shape}")
        self.use_implicit_position_actuators = environment_config.use_implicit_position_actuators
        if self.use_implicit_position_actuators:
            self.environment.configure_position_actuators(self.kps, self.kds, self.torque_limit)
        self.headless = headless
        self.viewer = None

    def configure_initial_state(
        self,
        reference_qpos: np.ndarray,
        reset_joint_positions: np.ndarray | None,
    ) -> np.ndarray:
        reference_qpos = np.asarray(reference_qpos, dtype=np.float64)
        if reference_qpos.shape != (self.mj_model.nq,):
            raise ValueError(f"Expected reference_qpos shape {(self.mj_model.nq,)}, " f"got {reference_qpos.shape}")
        self.init_qpos, self.fallen_initialization = self.environment.initialize_qpos(
            reference_qpos,
            reset_joint_positions,
        )
        return self.init_qpos.copy()

    def init_state(self) -> BenchmarkState:
        data = mujoco.MjData(self.mj_model)
        if not self.headless:
            self.viewer = mujoco.viewer.launch_passive(self.mj_model, data)
        return BenchmarkState(mj_data=data)

    def reset(self, state: BenchmarkState, sim_ids=None) -> BenchmarkState:
        del sim_ids
        state.mj_data.qpos[:] = self.init_qpos
        state.mj_data.qvel[:] = 0.0
        state.mj_data.ctrl[:] = 0.0
        mujoco.mj_forward(self.mj_model, state.mj_data)
        self.environment.reset(state.mj_data)
        return state

    def step(self, state: BenchmarkState, action: np.ndarray) -> BenchmarkState:
        target = np.asarray(action, dtype=np.float64).reshape(-1)
        if target.shape != (self.mj_model.nu,):
            raise ValueError(f"Expected action shape {(self.mj_model.nu,)}, got {target.shape}")
        target_with_offset = target + self.environment.joint_default_offset
        for _ in range(self.num_sim_substeps):
            self.environment.apply_wrenches(state.mj_data)
            if self.use_implicit_position_actuators:
                state.mj_data.ctrl[:] = target_with_offset
            else:
                torque = self.kps * (target_with_offset - state.mj_data.qpos[7:])
                torque -= self.kds * state.mj_data.qvel[6:]
                state.mj_data.ctrl[:] = np.clip(torque, -self.torque_limit, self.torque_limit)
            mujoco.mj_step(self.mj_model, state.mj_data)
        self.environment.advance_control_step(state.mj_data, self.ctrl_dt)
        return state

    def disturbance_report(self) -> dict:
        return self.environment.report()["disturbance"]

    def environment_report(self) -> dict:
        return self.environment.report()

    def view(self, state: BenchmarkState, sim_id: int = 0) -> None:
        del state, sim_id
        if self.viewer is None:
            raise RuntimeError("Viewer is unavailable in headless mode")
        self.viewer.sync()

    def close(self) -> None:
        if self.viewer is not None and self.viewer.is_running():
            self.viewer.close()
        self.viewer = None
