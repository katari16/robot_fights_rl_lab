"""Two G1s per Warp world, one shared stream for physics, motors and tracking."""

from contextlib import contextmanager

import mujoco
import mujoco_warp as mw
import numpy as np
import torch
import warp as wp

from fighter.actuators import AgileMotors
from fighter.model import build_spec, nominal
from fighter.specialists.impact import LIMBS, TARGETS

from . import CLIPS
from .native import Kernels
from .tracker import Tracker, heading, rotation


@contextmanager
def gpu():
    wp.config.quiet = True
    wp.init()
    stream = wp.Stream("cuda:0")
    with (
        wp.ScopedDevice("cuda:0"),
        wp.ScopedStream(stream),
        torch.cuda.stream(wp.stream_to_torch(stream)),
        torch.inference_mode(),
    ):
        yield


def role(name):
    for side, sign in enumerate((1, -1)):
        prefix = f"g1_{side}/"
        if name.startswith(prefix):
            part = name[len(prefix) :]
            if part.startswith(TARGETS):
                return sign
            for key, parts in LIMBS.items():
                if part.startswith(parts):
                    return sign * CLIPS.index(key)
    return 0


class Arena:
    def __init__(
        self,
        n,
        hz=500,
        punches=(),
        *,
        range_step=False,
        boxing=False,
        mirror_right=False,
        fitted=False,
        repertoire=None,
        diagnostics=False,
    ):
        if hz not in (200, 500):
            raise ValueError("Use 200 or 500 Hz")
        self.substeps = hz // 50
        self.n = n
        self.model = model = build_spec("boxing_agile").compile()
        model.opt.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
        model.opt.ccd_iterations = 100
        if (model.nq, model.nv, model.nu, model.opt.timestep, model.opt.cone) != (
            72,
            70,
            58,
            0.005,
            1,
        ):
            raise ValueError("Require the two mode 15 G1s with 5 ms elliptic contacts")
        model.opt.timestep = 1.0 / hz
        self.motor = AgileMotors(model)
        if not np.array_equal(
            self.motor.qids, np.arange(72).reshape(2, 36)[:, 7:].flatten()
        ) or not np.array_equal(
            self.motor.vids, np.arange(70).reshape(2, 35)[:, 6:].flatten()
        ):
            raise ValueError("Motor order changed")
        self.range_step = range_step
        self.tracker = Tracker(2 * n, "cuda", range_step=range_step)
        self.k = Kernels()
        self.m = mw.put_model(model)
        self.d = d = mw.make_data(model, nworld=n, nconmax=192, njmax=768)
        self.q = wp.to_torch(d.qpos).view(-1, 36)
        self.v = wp.to_torch(d.qvel).view(-1, 35)
        self.ctrl = wp.to_torch(d.ctrl)
        self.geom = wp.to_torch(d.geom_xpos)
        self.codes = torch.tensor(
            [role(model.geom(i).name) for i in range(model.ngeom)],
            device="cuda",
            dtype=torch.int32,
        )
        self.landmarks = torch.tensor(
            [
                [
                    model.geom(f"g1_{side}/{part}").id
                    for part in (
                        "left_hand_collision",
                        "right_hand_collision",
                        "right_foot_collision_cad",
                    )
                ]
                for side in range(2)
            ],
            device="cuda",
        )
        self.params = torch.tensor(
            np.stack(
                [
                    getattr(self.motor, x)[:29]
                    for x in ("kp", "kd", "effort", "speed", "saturation")
                ]
            ),
            device="cuda",
            dtype=torch.float32,
        )
        self.delay = torch.zeros((n, 58), device="cuda", dtype=torch.int32)
        self.tick = torch.zeros(1, device="cuda", dtype=torch.int32)
        self.bounds = torch.tensor(
            model.jnt_range[model.actuator_trnid[:29, 0]],
            device="cuda",
            dtype=torch.float32,
        )
        self.safety = torch.zeros(2 * n, 5, device="cuda")
        self.joint_events = (
            torch.zeros(2 * n, 2, 20, device="cuda") if diagnostics else None
        )
        self.history = torch.zeros((2 * self.substeps, 2 * n, 29), device="cuda")
        self.targets = torch.empty_like(self.history[0])
        self.active = torch.zeros(2 * n, device="cuda", dtype=torch.bool)
        self.samples = torch.zeros(2 * n, 4, device="cuda")
        self.lane = torch.zeros(2 * n, 13, device="cuda")
        self.eye = torch.eye(len(CLIPS), device="cuda")
        self.sides = torch.arange(2 * n, device="cuda") ^ 1
        self.done = torch.zeros(n, device="cuda", dtype=torch.bool)
        self.lost = torch.zeros(2 * n, device="cuda", dtype=torch.bool)
        self.score = torch.zeros(2 * n, 3, device="cuda")
        c = d.contact
        self.contact_args = [
            wp.to_torch(x)
            for x in (
                d.nacon,
                c.worldid,
                c.geom,
                c.dim,
                c.efc_address,
                c.frame,
                d.efc.force,
            )
        ]
        self.nefc = wp.to_torch(d.nefc)
        self.punches = []
        self.punch_hashes = []
        if punches:
            from .punches import Punch, contract

            if hz != 500:
                raise ValueError("Adapters require the validated 500 Hz setup")
            self.punches = [Punch(self, p) for p in punches]
            if len({p.skill for p in self.punches}) != len(self.punches):
                raise ValueError("Duplicate specialist for a single skill")
            self.punch_hashes = contract(punches)
        self.boxing = boxing
        if (mirror_right and fitted) or ((mirror_right or fitted) and not boxing):
            raise ValueError("Choose only one boxing reference variant")
        if boxing:
            from .boxing import prepare

            prepare(
                self.tracker, self.punches, mirror_right=mirror_right, fitted=fitted
            )
            if fitted:
                from .boxing import FIT

                self.punch_hashes.extend(contract([FIT]))
        # Legacy checkpoints use skill index 4 for both right shin and foot.
        self.contact_role = self.tracker.skill
        self.knee_body = model.body("g1_0/right_knee_link").id
        self.knee_stride = model.body("g1_1/right_knee_link").id - self.knee_body
        self.contact_pos = wp.to_torch(d.contact.pos)
        self.body_pos = wp.to_torch(d.xpos)
        self.repertoire = repertoire
        if repertoire is not None:
            if not (boxing and fitted and range_step):
                raise ValueError("Full actions require the fitted stance and footwork")
            repertoire.install(self)
        self.reset(np.full(n, 0.7), np.arange(n))
        for _ in range(3):
            self._control()
            self._physics()
        torch.cuda.synchronize()
        self.controller = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.controller, stream=torch.cuda.current_stream()):
            self._control()
        with wp.ScopedCapture() as capture:
            self._physics()
        self.physics = capture.graph

    def reset(self, gaps, seeds, yaw=0.0):
        if len(gaps) != self.n or len(seeds) != self.n:
            raise ValueError("One start per world")
        mw.reset_data(self.m, self.d)
        pos = np.tile(nominal(), (self.n, 2, 1))
        pos[:, :, 0] = np.asarray(gaps)[:, None] * np.array([-0.5, 0.5])
        angle = np.broadcast_to(yaw, (self.n,))[:, None] + np.array([0, np.pi])
        pos[:, :, 3] = np.cos(angle * 0.5)
        pos[:, :, 4:6] = 0
        pos[:, :, 6] = np.sin(angle * 0.5)
        self.q.copy_(torch.as_tensor(pos.reshape(-1, 36)))
        if self.boxing:
            self.q[:, 22:] = self.tracker.initial_guard
        delays = np.empty((self.n, 58), np.int32)
        for i, seed in enumerate(seeds):
            self.motor.reset(int(seed))
            delays[i] = self.motor.delay
        self.delay.copy_(torch.from_numpy((delays * self.substeps + 3) // 4))
        self.history.zero_()
        self.active.zero_()
        self.samples.zero_()
        self.tick.zero_()
        self.safety.zero_()
        if self.joint_events is not None:
            self.joint_events.zero_()
            self.joint_events[:, :, 1] = -1
        self.lane.zero_()
        self.lane[:, 3] = -1.0
        self.lane[:, 11:] = 1.0
        self.lost.zero_()
        self.done.zero_()
        self.score.zero_()
        self.tracker.reset()
        self.tracker.start(self.q, self.tracker.skill, torch.ones_like(self.active))
        mw.forward(self.m, self.d)
        self.previous = self.geom[:, self.landmarks].clone()

    def _control(self):
        self.targets.copy_(self.tracker.step(self.q, self.v))
        self.active.copy_(self.tracker.busy())
        if self.repertoire is not None:
            self.repertoire.contact(self)
        for punch in self.punches:
            punch.apply(self)
        if self.repertoire is not None and self.repertoire.travel:
            self.repertoire.guide(self)

    def _physics(self):
        d = self.d
        self.k.launch(
            "motors",
            58 * self.n,
            self.q,
            self.v,
            self.targets,
            self.delay,
            self.params,
            self.history,
            self.tick,
            self.ctrl,
            58 * self.n,
            len(self.history),
        )
        mw.step(self.m, d)
        self.samples.zero_()
        self.k.launch(
            "contacts",
            d.naconmax,
            *self.contact_args,
            self.codes,
            self.contact_role,
            self.contact_pos,
            self.body_pos,
            self.knee_body,
            self.knee_stride,
            self.model.nbody,
            self.samples,
            d.naconmax,
            self.contact_args[4].size(1),
            d.njmax,
        )
        self.k.launch(
            "measure",
            2 * self.n,
            self.q,
            self.v,
            self.samples,
            self.active,
            self.lane,
            self.contact_args[0],
            self.nefc,
            self.ctrl,
            self.params,
            self.tick,
            d.naconmax,
            d.njmax,
            2 * self.n,
            self.substeps,
            self.bounds,
            self.safety,
        )

        if self.joint_events is not None:
            self.k.launch(
                "joint_events",
                2 * self.n,
                self.q,
                self.v,
                self.targets,
                self.history,
                self.delay,
                self.ctrl,
                self.params,
                self.bounds,
                self.tick,
                self.tracker.skill,
                self.tracker.frame,
                self.active,
                self.samples,
                self.nefc,
                self.joint_events,
                2 * self.n,
                len(self.history),
            )

    def joint_report(self):
        """Return first and worst events per robot, including settling events."""
        if self.joint_events is None:
            return []
        keys = (
            "excess_rad",
            "joint_index",
            "physics_tick",
            "direction",
            "angle_rad",
            "lower_rad",
            "upper_rad",
            "target_rad",
            "delayed_target_rad",
            "velocity_rad_s",
            "torque_nm",
            "effort_ratio",
            "skill_index",
            "clip_frame",
            "active",
            "outgoing_force_x",
            "outgoing_force_y",
            "outgoing_force_z",
            "outgoing_contact",
            "world_constraint_count",
        )
        result = []
        for agent, records in enumerate(self.joint_events.cpu().tolist()):
            for kind, values in zip(("first", "worst"), records, strict=True):
                if values[1] < 0:
                    continue
                row = dict(zip(keys, values, strict=True))
                joint = int(
                    self.model.actuator_trnid[29 * (agent % 2) + int(values[1]), 0]
                )
                row.update(
                    world=agent // 2,
                    seat=agent % 2,
                    event=kind,
                    joint_name=self.model.joint(joint).name,
                )
                result.append(row)
        return result

    def step(self, frames):
        for _ in range(frames):
            self.controller.replay()
            for _ in range(self.substeps):
                wp.capture_launch(self.physics)

    def upright(self):
        return (self.q[:, 2] > 0.55) & (1 - 2 * self.q[:, 4:6].square().sum(1) > 0.7)

    def ready(self):
        return self.upright() & ~self.tracker.busy() & ~self.done.repeat_interleave(2)

    def command(self, actions):
        accept = self.ready()
        self.lane[:, 3].masked_fill_(accept, -1.0)
        self.lane[:, 6].masked_fill_(accept, 0.0)
        self.tracker.start(self.q, actions, accept)
        return accept

    def diagnostic_score(self, final):
        """Freeze results on the first loss. Credit only legal, measured contacts."""
        live = ~self.done.repeat_interleave(2)
        loss = (
            (self.lane[:, 10] >= 75)
            | (self.q[:, 0].abs() > 2.2)
            | (self.q[:, 1].abs() > 1.5)
        )
        self.lost.logical_or_(live & loss)
        self.score.copy_(
            torch.where(live[:, None], self.lane[:, [0, 1, 7]], self.score)
        )
        self.done.logical_or_(loss.view(-1, 2).any(1) | final)
        diff = self.score - self.score[self.sides]
        result = torch.where(
            self.lost.view(-1, 2).any(1).repeat_interleave(2),
            self.lost[self.sides].float() - self.lost.float(),
            diff[:, 0].sign(),
        )
        reward = (
            diff[:, 0] + 0.5 * diff[:, 2] + 5 * result * self.done.repeat_interleave(2)
        )
        return reward, result

    def check(self):
        status = torch.stack(
            (
                self.lane[:, 9].max(),
                self.lane[:, 8].max(),
                (~torch.isfinite(self.lane)).any().float(),
                self.tick[0].float(),
            )
        )
        invalid, effort, bad, tick = status.tolist()
        if invalid or bad or effort > 1.00001:
            raise FloatingPointError(
                f"Invalid physics, constraint overflow or torque violation {status}"
            )
        return {"max_effort_ratio": effort, "physics_ticks": int(tick)}

    def diagnostic_state(self, remaining):
        """Prototype state for offline diagnostics. Match.observe owns the policy contract."""
        q, v, tr = self.q, self.v, self.tracker
        axes = heading(q[:, 3:7])
        rot = rotation(q[:, 3:7])
        tips = self.geom[:, self.landmarks].reshape(2 * self.n, 3, 3)
        tips = tips - q[:, None, :3]
        phase = (tr.frame / tr.length[tr.skill]).clamp_max(1)
        ready = self.ready()

        def local(a):
            return (a[:, None, :] @ axes).squeeze(1)

        def block(i):
            pos = local(q[i, :3] - q[:, :3])
            return torch.cat(
                (
                    pos[:, :2],
                    q[i, 2:3],
                    local(rot[i, :, 0])[:, :2],
                    rot[i, 2, :2],
                    local(v[i, :3]),
                    v[i, 3:6] * 0.2,
                    (tips[i] @ axes).flatten(1),
                    self.eye[tr.skill[i]],
                    phase[i, None],
                    ready[i, None],
                    self.score[i, :1] * 0.25,
                ),
                1,
            )

        gap = (q[:, :2] - q[self.sides, :2]).norm(dim=1, keepdim=True)
        return torch.cat(
            (
                block(slice(None)),
                block(self.sides),
                gap,
                torch.full_like(gap, remaining),
            ),
            1,
        )
