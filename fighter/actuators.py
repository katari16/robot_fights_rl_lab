# SPDX-License-Identifier: Apache-2.0
# Adapted motor equations/delay semantics from NVIDIA WBC-AGILE and Isaac Lab.
# Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES.
# Torque envelope: Copyright (c) 2022-2025, The Isaac Lab Project Developers,
# BSD-3-Clause; see licenses/IsaacLab-BSD-3-Clause.txt.
# Local NumPy implementation and mode-15 integration: robot_fights_rl_lab.
"""AGILE delayed DC motor model, evaluated at every physical substep.

Sources and exact adaptations are recorded in docs/g1_physics.md. This is a
simulation profile, not a hardware-identified actuator calibration.
"""

import numpy as np
from evaluation.run import EXPECTED_DOF_NAMES, KPS, KDS, TORQUE_LIMITS

from fighter.model import speed_limits

REVISION = "862d135a1b292ecc4161f9fc103561105e99f25d"


def torque_bounds(velocity, limit, speed, saturation):
    # AGILE inherits this four-quadrant envelope from Isaac Lab DCMotor.
    # Beyond no-load speed, braking torque remains available and can be forced.
    corner = speed * (1 + limit / saturation)
    velocity = np.clip(velocity, -corner, corner)
    lower = np.maximum(saturation * (-1 - velocity / speed), -limit)
    upper = np.minimum(saturation * (1 - velocity / speed), limit)
    return lower, upper


class AgileMotors:
    def __init__(self, model):
        self.qids = model.jnt_qposadr[model.actuator_trnid[:, 0]]
        self.vids = model.jnt_dofadr[model.actuator_trnid[:, 0]]
        self.kp, self.kd = np.tile(KPS, 2), np.tile(KDS, 2)
        self.effort = np.minimum(
            np.tile(TORQUE_LIMITS, 2),
            model.jnt_actfrcrange[model.actuator_trnid[:, 0], 1],
        )
        self.speed = np.tile(speed_limits(), 2)
        groups = []
        for name in EXPECTED_DOF_NAMES:
            groups.append(
                1
                if "ankle" in name
                else 2
                if "waist" in name
                else 3
                if any(s in name for s in ("shoulder", "elbow", "wrist"))
                else 0
            )
        self.groups = np.r_[groups, np.asarray(groups) + 4]
        self.saturation = np.tile(np.asarray([180, 80, 120, 40])[groups], 2)
        self.buffer = np.zeros((5, model.nu))
        self.delay = np.zeros(model.nu, dtype=int)
        self.cursor = 0
        self.initialized = False

    def reset(self, seed=0, delay=None):
        # AGILE G1_29DOF_DELAYED_DC_MOTOR samples per robot/actuator group,
        # holds that latency through the episode, and uses no arm delay.
        values = np.random.default_rng(seed).integers(0, 5, size=8)
        values[[3, 7]] = 0
        if delay is not None:
            if not isinstance(delay, int) or not 0 <= delay <= 4:
                raise ValueError("Motor delay must be 0..4 physics steps")
            values[:] = delay
            values[[3, 7]] = 0
        self.delay[:] = values[self.groups]
        self.buffer[:] = 0
        self.cursor, self.initialized = 0, False

    def compute(self, targets, qpos, qvel):
        # Isaac Lab's empty delay buffer repeats the first received target;
        # it must not apply a spurious all-zero pose on reset.
        if not self.initialized:
            self.buffer[:] = targets
            self.initialized = True
        self.buffer[self.cursor] = targets
        delayed = self.buffer[(self.cursor - self.delay) % 5, np.arange(len(targets))]
        self.cursor = (self.cursor + 1) % 5
        velocity = qvel[self.vids]
        requested = self.kp * (delayed - qpos[self.qids]) - self.kd * velocity
        lower, upper = torque_bounds(velocity, self.effort, self.speed, self.saturation)
        return np.clip(requested, lower, upper)


def configure(spec):
    # Remove implicit position gains to avoid applying PD twice. The released
    # GigaBrain gains are used once by AgileMotors at the current measured state.
    import mujoco

    for actuator in spec.actuators:
        actuator.gaintype = mujoco.mjtGain.mjGAIN_FIXED
        actuator.biastype = mujoco.mjtBias.mjBIAS_NONE
        actuator.gainprm[:] = 0
        actuator.gainprm[0] = 1
        actuator.biasprm[:] = 0
        actuator.ctrllimited = False
