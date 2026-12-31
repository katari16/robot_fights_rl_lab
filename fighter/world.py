"""Two independent recurrent trackers sharing one contact simulation."""

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from fighter.controller import Controller, Policy
from fighter.model import build_spec, library, nominal


class World:
    def __init__(
        self,
        clips=None,
        policy=None,
        robot_model="benchmark",
        *,
        backend="mujoco",
        device="cuda:0",
        robot_contacts=True,
        controller_factory=None,
        scene=None,
    ):
        self.robot_model = robot_model
        self.spec = (build_spec(robot_model) if scene is None else scene).copy()
        self.model = self.spec.compile()
        self.motors = None
        if robot_model == "boxing_agile":
            from fighter.actuators import AgileMotors

            self.motors = AgileMotors(self.model)
        self.backend = backend
        self.robot_contacts = robot_contacts
        if not robot_contacts:
            # Diagnostic ablation only: retain floor, ring and explicit self pairs.
            for i in range(self.model.ngeom):
                if self.model.geom_contype[i] in (2, 4):
                    self.model.geom_conaffinity[i] = 8
        from fighter.physics import make_physics

        self.physics = make_physics(self.model, backend, device)
        self.data = self.physics.data
        self.clips = clips or library()
        if controller_factory is None:
            shared = policy or Policy()
            self.controllers = [Controller(shared, self.clips) for _ in range(2)]
        else:
            self.controllers = [controller_factory(self.clips, i) for i in range(2)]
        self.torso = [self.model.body(f"g1_{i}/torso_link").id for i in range(2)]
        self.effort_limits = np.minimum(
            self.model.actuator_forcerange[:, 1],
            self.model.jnt_actfrcrange[self.model.actuator_trnid[:, 0], 1],
        )
        self.controlled_dofs = self.model.jnt_dofadr[self.model.actuator_trnid[:, 0]]
        self.geom_names = [self.model.geom(i).name for i in range(self.model.ngeom)]
        self.reset()

    def reset(
        self,
        separation=2.1,
        yaw=0.0,
        *,
        actuator_seed=0,
        motor_delay=None,
        parallel=False,
    ):
        if not 0.5 <= separation <= 3:
            raise ValueError("Separation must be between 0.5 and 3 m")
        mujoco.mj_resetData(self.model, self.data)
        if self.motors is not None:
            self.motors.reset(actuator_seed, motor_delay)
        for i, controller in enumerate(self.controllers):
            self.data.qpos[36 * i : 36 * i + 36] = nominal()
            self.data.qpos[36 * i] = (-0.5 if i == 0 else 0.5) * separation
            self.data.qpos[36 * i + 3 : 36 * i + 7] = Rotation.from_euler(
                "z", yaw if parallel else yaw + i * np.pi
            ).as_quat()[[3, 0, 1, 2]]
            controller.reset()
            controller.start("hold", self.data.qpos[36 * i : 36 * i + 36])
        self.physics.reset_from_host()
        self.score = np.zeros(2, dtype=int)
        self.scored = [False, False]
        self.events = []
        self.steps = 0
        self.peak_contact_force = 0.0
        self.peak_effort_ratio = 0.0
        self.contacts = []
        self.last_contact = None
        self.contact_impulse_ns = 0.0

    def ready(self, i):
        return not self.controllers[i].busy and self.upright(i)

    def upright(self, i):
        offset = 36 * i
        up = Rotation.from_quat(self.data.qpos[offset + np.array([4, 5, 6, 3])]).apply(
            [0, 0, 1]
        )
        return bool(self.data.qpos[offset + 2] > 0.55 and up[2] > 0.7)

    def command(self, i, skill):
        if not self.ready(i):
            return False
        accepted = self.controllers[i].start(
            skill, self.data.qpos[36 * i : 36 * i + 36]
        )
        if accepted:
            self.scored[i] = False
        return accepted

    def _contacts(self):
        force = np.zeros(6)
        for index, contact in enumerate(self.data.contact):
            names = [self.geom_names[g] for g in contact.geom]
            if not (
                any(n.startswith("g1_0/") for n in names)
                and any(n.startswith("g1_1/") for n in names)
            ):
                continue
            mujoco.mj_contactForce(self.model, self.data, index, force)
            normal_force = abs(float(force[0]))
            if normal_force > 0.1:
                sample = {
                    "time": float(self.data.time),
                    "normal_force_n": normal_force,
                    "penetration_m": max(0.0, -float(contact.dist)),
                    "position": contact.pos.tolist(),
                    "normal": contact.frame[:3].tolist(),
                    "geoms": names,
                }
                if getattr(self, "measure_transfer", False):
                    # The MuJoCo contact frame has basis vectors in its rows.
                    # The wrench is exerted on geom 1 by geom 0.
                    sample["force_on_second_n"] = (
                        force[:3] @ contact.frame.reshape(3, 3)
                    ).tolist()
                self.contacts.append(sample)
                self.last_contact = sample
                self.contact_impulse_ns += normal_force * self.model.opt.timestep
            self.peak_contact_force = max(self.peak_contact_force, normal_force)
            if normal_force < 10:
                continue
            for i, controller in enumerate(self.controllers):
                if (
                    self.scored[i]
                    or not controller.busy
                    or not any(k in controller.skill for k in ("punch", "kick"))
                ):
                    continue
                side = controller.skill.split("_")[0]
                # The referee treats the foot and shin as legal kick surfaces.
                # In a close exchange the shin can meet the torso before the foot.
                limbs = ("hand",) if "punch" in controller.skill else ("foot", "shin")
                own = any(
                    n.startswith(f"g1_{i}/{side}_{limb}")
                    for n in names
                    for limb in limbs
                )
                target = any(
                    n.startswith(
                        (f"g1_{1 - i}/torso_collision", f"g1_{1 - i}/pelvis_collision")
                    )
                    or self.robot_model in ("boxing_cad", "boxing_agile")
                    and n.startswith(
                        (
                            f"g1_{1 - i}/head_link_collision_cad",
                            f"g1_{1 - i}/logo_link_collision_cad",
                        )
                    )
                    for n in names
                )
                if own and target:
                    self.score[i] += 1
                    self.scored[i] = True
                    self.events.append(
                        {
                            "time": float(self.data.time),
                            "player": i,
                            "skill": controller.skill,
                            "normal_force_n": normal_force,
                            "geoms": names,
                        }
                    )

    def step(self, push=None):
        for i, controller in enumerate(self.controllers):
            self.data.ctrl[29 * i : 29 * i + 29] = controller.step(
                self.data.qpos[36 * i : 36 * i + 36],
                self.data.qvel[35 * i : 35 * i + 35],
                self.data.qacc[35 * i : 35 * i + 35],
            )
        self.data.xfrc_applied[:] = 0
        if push is not None:
            for i, vector in enumerate(push):
                self.data.xfrc_applied[self.torso[i], :3] = vector
        self.contacts = []
        targets = self.data.ctrl.copy()
        self.last_targets = targets.copy()
        self.substep_torque = []
        if self.motors is None:
            self.physics.set_control()
        for _ in range(4):
            if self.motors is not None:
                self.data.ctrl[:] = self.motors.compute(
                    targets, self.data.qpos, self.data.qvel
                )
                self.physics.set_control()
            self.physics.step()
            self.substep_torque.append(
                self.data.qfrc_actuator[self.controlled_dofs].copy()
            )
            self._contacts()
            self.peak_effort_ratio = max(
                self.peak_effort_ratio,
                float(
                    np.max(
                        np.abs(self.data.qfrc_actuator[self.controlled_dofs])
                        / self.effort_limits
                    )
                ),
            )
        self.steps += 1
        if not np.isfinite(self.data.qpos).all():
            raise FloatingPointError("Nonfinite simulation state")
        return self.data.qpos.copy()
