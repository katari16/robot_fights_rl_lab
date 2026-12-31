"""Two matched G1s responding to separate moving loads in CPU MuJoCo."""

from dataclasses import dataclass

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from fighter.controller import Controller, Policy
from fighter.model import build_spec, speed_limits
from fighter.skill_eval import SKILLS, completed
from fighter.world import World

# Rail travel is world +Y. Orientation selects the direction in the pelvis frame.
YAW = {"front": -np.pi / 2, "back": np.pi / 2, "left": np.pi, "right": 0.0}
LANES = (-0.88, 0.88)
TICKS = 290
SHAPE = (2, 3, 3)
ZERO = np.zeros(SHAPE)
# Roll and pitch at the hips, ankles and waist. Same axes on both legs.
DOFS = np.array([[1, 5, 13], [0, 4, 14]])
MAX_RAD = np.array([0.085, 0.065, 0.095])


class BalanceController(Controller):
    """Bounded joint target corrections using only body orientation and gyro history."""

    def __init__(self, policy, library):
        self.weights = ZERO
        super().__init__(policy, library)

    def reset(self):
        super().reset()
        self.correction = np.zeros((2, 3))
        self.lean = np.zeros(2)

    def feedback(self, qpos, qvel):
        w, x, y, z = qpos[3:7]
        tilt = 2 * np.array([y * z + w * x, w * y - x * z])
        self.lean += 0.12 * (tilt - self.lean)
        signal = np.column_stack((tilt / 0.24, qvel[3:5] / 1.8, self.lean / 0.24))
        target = np.tanh(np.einsum("ijk,ik->ij", self.weights, signal)) * MAX_RAD
        self.correction += 0.4 * (target - self.correction)
        change = np.zeros(29)
        change[DOFS] = self.correction
        change[DOFS[:, :2] + 6] = self.correction[:, :2]
        return change

    def step(self, qpos, qvel, qacc):
        base = super().step(qpos, qvel, qacc)
        return base + self.feedback(qpos, qvel)


@dataclass(frozen=True)
class Case:
    seed: int
    skill: str
    direction: str
    mass: float
    speed: float
    gap: float
    height: float
    offset: float
    friction: float
    mode: str
    stiffness: float
    damping: float


def scenario(seed, skill, direction, *, mode="moving"):
    rng = np.random.default_rng(seed)
    if mode == "resistance":
        if skill not in SKILLS[2:] or direction != "front":
            raise ValueError("Resistance requires a forward limb movement")
        # A spring returns the pad to rest. No scripted force or position updates.
        kick = skill == "right_kick"
        gap = rng.uniform(0.55, 0.63) if kick else rng.uniform(0.48, 0.55)
        height = rng.uniform(0.43, 0.50) if kick else rng.uniform(1.0, 1.09)
        speed = 0.0
        mass = rng.uniform(3, 10)
        stiffness = rng.uniform(120, 450)
        damping = rng.uniform(0.5, 1.5) * np.sqrt(mass * stiffness)
    elif mode in ("moving", "clean"):
        # Vary contact across preparation, extension and recovery.
        speed = rng.uniform(0.8, 2.25) if mode == "moving" else 0.0
        gap = 0.36 + speed * rng.uniform(0.45, 3.40) if speed else 4.0
        mass, height = rng.uniform(12, 38), rng.uniform(0.83, 1.08)
        stiffness = damping = 0.0
    else:
        raise ValueError("Unknown load mode")
    return Case(
        seed,
        skill,
        direction,
        float(mass),
        float(speed),
        float(gap),
        float(height),
        float(rng.uniform(-0.07, 0.07)),
        float(rng.uniform(0.35, 0.95)),
        mode,
        float(stiffness),
        float(damping),
    )


def scene():
    spec = build_spec("boxing_agile").copy()
    for i, x in enumerate(LANES):
        body = spec.worldbody.add_body(name=f"load{i}", pos=[x, -1.4, 0.93])
        body.add_joint(
            name=f"rail{i}",
            type=mujoco.mjtJoint.mjJNT_SLIDE,
            axis=[0, 1, 0],
            stiffness=100,
            damping=10,
        )
        body.add_geom(
            name=f"pad{i}",
            type=mujoco.mjtGeom.mjGEOM_BOX,
            size=[0.65, 0.09, 0.13],
            mass=20,
            condim=3,
            priority=1,
            solref=[0.032, 1.0],
            contype=16,
            conaffinity=2 << i,
            rgba=[0.31, 0.45, 0.52, 1],
        )
    return spec


class BalanceWorld(World):
    def __init__(self):
        shared = Policy()
        super().__init__(
            robot_model="boxing_agile",
            robot_contacts=False,
            scene=scene(),
            controller_factory=lambda library, _: BalanceController(shared, library),
        )
        m = self.model
        self.pads = np.array([m.geom(f"pad{i}").id for i in range(2)])
        self.loads = m.geom_bodyid[self.pads]
        self.rails = m.body_jntadr[self.loads]
        self.rail_dofs = m.jnt_dofadr[self.rails]
        self.inertia_per_kg = m.body_inertia[self.loads] / m.body_mass[self.loads, None]
        self.limbs = np.array(
            [
                [
                    m.body(f"g1_{i}/{link}_link").id
                    for link in (
                        "left_wrist_yaw",
                        "right_wrist_yaw",
                        "right_ankle_roll",
                    )
                ]
                for i in range(2)
            ]
        )
        self.joints = m.actuator_trnid[:, 0].reshape(2, 29)
        self.limits = m.jnt_range[self.joints]
        if (m.nq, m.nv, m.nu) != (74, 72, 58) or not np.isclose(m.opt.timestep, 0.005):
            raise ValueError("Unexpected G1 or rail dimensions")
        self.pad_ids = {int(g): i for i, g in enumerate(self.pads)}
        self.speeds = speed_limits()

    def begin(self, case, pair):
        m, d = self.model, self.data
        m.body_mass[self.loads] = case.mass
        m.body_inertia[self.loads] = self.inertia_per_kg * case.mass
        m.body_pos[self.loads, 0] = np.asarray(LANES) + case.offset
        m.body_pos[self.loads, 1] = -case.gap
        m.body_pos[self.loads, 2] = case.height
        m.jnt_stiffness[self.rails] = case.stiffness
        m.dof_damping[self.rail_dofs] = case.damping
        m.geom_friction[self.pads, 0] = case.friction
        mujoco.mj_setConst(m, d)
        self.reset(
            LANES[1] - LANES[0],
            YAW[case.direction],
            parallel=True,
            actuator_seed=case.seed,
        )
        self.motors.delay[29:] = self.motors.delay[:29]
        d.qvel[70:] = case.speed
        mujoco.mj_forward(m, d)
        self.clear_contacts()
        for i, weights in enumerate(pair):
            if weights.shape != SHAPE or not np.isfinite(weights).all():
                raise ValueError("Invalid balance parameters")
            self.controllers[i].weights = weights
            if not self.command(i, case.skill):
                raise ValueError("Failed to start movement")

    def clear_contacts(self):
        self.impulse = np.zeros(2)
        self.first = np.full(2, -1)
        self.touch_steps = np.zeros(2, dtype=int)
        self.link_ticks = [{}, {}]
        self.link_impulses = [{}, {}]

    def _contacts(self):
        # Integrate the measured pad contact at every 5 ms substep.
        hit = np.zeros(2, dtype=bool)
        for k, contact in enumerate(self.data.contact):
            for idx, geom in enumerate(contact.geom):
                side = self.pad_ids.get(int(geom))
                if side is None:
                    continue
                force = np.empty(6)
                mujoco.mj_contactForce(self.model, self.data, k, force)
                if force[0] > 0.1:
                    name = self.geom_names[contact.geom[1 - idx]]
                    if not name.startswith(f"g1_{side}/"):
                        raise RuntimeError("Unexpected pad collision outside its lane")
                    link = name.split("/", 1)[1]
                    self.link_ticks[side].setdefault(link, self.steps)
                    impulse = force[0] * self.model.opt.timestep
                    self.impulse[side] += impulse
                    samples = self.link_impulses[side]
                    samples[link] = samples.get(link, 0.0) + impulse
                    hit[side] = True
                    if self.first[side] < 0:
                        self.first[side] = self.steps
        self.touch_steps += hit

    def trial(self, case, pair, record=None):
        self.begin(case, pair)
        ref = self.clips[case.skill]["joint_pos"]
        return self.rollout(case, (ref, ref), record)

    def rollout(self, case, references, record=None):
        start = self.data.time
        data = np.empty((TICKS, 2, 11))
        limbs = np.empty((TICKS, 2, 3, 3))
        for t in range(TICKS):
            q = self.step()
            if record is not None:
                record.append(q)
            q = q[:72].reshape(2, 36)
            v = self.data.qvel[:70].reshape(2, 35)
            rotation = Rotation.from_quat(q[:, [4, 5, 6, 3]]).as_matrix()
            limbs[t] = (self.data.xpos[self.limbs] - q[:, None, :3]) @ rotation
            limbs[t, :, :, 2] = self.data.xpos[self.limbs, 2]
            tilt = np.arccos(np.clip(rotation[:, 2, 2], -1, 1))
            delta = q[:, 7:] - np.stack(
                [ref[min(t, len(ref) - 1)] for ref in references]
            )
            torque = np.abs(np.asarray(self.substep_torque)) / self.effort_limits
            data[t] = np.stack(
                [
                    tilt,
                    q[:, 2],
                    np.mean(delta**2, axis=1),
                    np.linalg.norm(v[:, 3:5], axis=1),
                    np.linalg.norm(v[:, :2], axis=1),
                    (torque.reshape(4, 2, 29) >= 0.95).mean(axis=(0, 2)),
                    (np.abs(v[:, 6:]) / self.speeds).max(axis=1),
                    np.linalg.norm(
                        q[:, :2] - np.column_stack((LANES, [0.0, 0.0])), axis=1
                    ),
                    np.mean(
                        [
                            getattr(c, "correction", ZERO[:, :, 0]) ** 2
                            for c in self.controllers
                        ],
                        axis=(1, 2),
                    ),
                    np.maximum(
                        self.limits[:, :, 0] - q[:, 7:], q[:, 7:] - self.limits[:, :, 1]
                    ).max(axis=1),
                    np.abs(q[:, 0] - LANES),
                ],
                axis=1,
            )
        if (
            not np.isfinite(data).all()
            or abs(self.data.time - start - TICKS / 50) > 0.001
        ):
            raise FloatingPointError("Invalid trial or solver reset")
        return [
            measure(
                data[:, i],
                completed(case.skill, limbs[25 : len(ref), i]),
                self.impulse[i],
                self.touch_steps[i],
                self.first[i],
                case,
                self.link_ticks[i],
                len(ref),
            )
            for i, ref in enumerate(references)
        ]


def measure(samples, reached, impulse, contacts, first, case, links, duration):
    tilt, z, error, omega, speed, sat, ratio, drift, correction, limit, lateral = (
        samples.T
    )
    upright = (z > 0.55) & (np.cos(tilt) > 0.70)
    settled = upright & (tilt < np.deg2rad(12)) & (z > 0.68) & (speed < 0.35)
    contact = bool(impulse > 0.1)
    valid = contact == (case.mode != "clean")
    if case.mode == "resistance":
        limb = {
            "left_punch": "left_hand",
            "right_punch": "right_hand",
            "right_kick": "right_foot",
        }[case.skill]
        valid = valid and any(
            name.startswith(limb) and 0 < tick < duration
            for name, tick in links.items()
        )
    recovered = bool(settled[-25:].all())
    rmse = float(np.sqrt(error.mean()))
    passed = bool(
        valid
        and reached
        and upright.all()
        and recovered
        and rmse < 0.40
        and ratio.max() <= 1.0
        and sat.mean() < 0.05
        and lateral.max() < 0.75
        and limit.max() < 0.05
        and drift[-1] < 0.90
    )
    # No score for producing force or for moving the load. Preserve the reference.
    cost = (
        6 * float(not upright.all())
        + 6 * (1 - upright.mean())
        + 2 * float(not reached)
        + 2 * float(not recovered)
        + 10 * float(not valid)
        + 3 * tilt.max()
        + 4 * tilt.mean()
        + 2 * rmse
        + 0.5 * omega.mean()
        + 0.8 * drift[-1]
        + 2 * max(0.0, drift[-1] - 0.90)
        + 2 * max(0.0, lateral.max() - 0.75)
        + 8 * sat.mean()
        + 2 * max(0.0, ratio.max() - 1)
        + 10 * max(0.0, limit.max() - 0.03)
        + 15 * correction.mean()
    )
    return {
        "passed": passed,
        "contact": contact,
        "valid": valid,
        "first_link_ticks": dict(links),
        "upright": bool(upright.all()),
        "reached": bool(reached),
        "settled": recovered,
        "tilt_deg": float(np.rad2deg(tilt.max())),
        "rmse": rmse,
        "drift_m": float(drift[-1]),
        "speed_ratio": float(ratio.max()),
        "saturation": float(sat.mean()),
        "limit_excess_rad": float(max(0.0, limit.max())),
        "first_tick": int(first),
        "contact_s": float(contacts * 0.005),
        "impulse_ns": float(impulse),
        "cost": float(cost),
    }
