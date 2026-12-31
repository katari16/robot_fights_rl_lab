"""Short window of legal contact on a second, actively controlled boxing G1."""

import argparse
import multiprocessing
from dataclasses import dataclass, field

import numpy as np

from fighter.env import SkillDecisionEnv
from fighter.league.arena import ACTIONS, contract
from fighter.model import speed_limits
from fighter.specialists import SKILLS, STORE
from fighter.specialists.controller import Handoff
from fighter.specialists.train import atomic_json, reference
from fighter.world import World

WINDOW_S = 0.100
OBJECTIVE = "opponent_impulse_v1"
TARGETS = (
    "torso_collision",
    "pelvis_collision",
    "logo_link_collision_cad",
    "head_link_collision_cad",
)
LIMBS = {
    "left_punch": ("left_hand",),
    "right_punch": ("right_hand",),
    "right_kick": ("right_shin", "right_foot"),
}


@dataclass
class Strike:
    skill: str
    start: float
    first: float | None = None
    axis: np.ndarray | None = None
    impulse: np.ndarray = field(default_factory=lambda: np.zeros(3))
    peak: float = 0.0
    seconds: float = 0.0

    def observe(self, side, now, dt, contacts, qpos, scored):
        if not scored or (
            self.first is not None and now - self.first >= WINDOW_S - 1e-9
        ):
            return
        net = np.zeros(3)
        active = False
        for c in contacts:
            a, b = c["geoms"]
            reverse = a.startswith(f"g1_{1 - side}/")
            own, target = (b, a) if reverse else (a, b)
            if not (
                own.startswith(tuple(f"g1_{side}/" + n for n in LIMBS[self.skill]))
                and target.startswith(tuple(f"g1_{1 - side}/" + n for n in TARGETS))
            ):
                continue
            active = True
            net += (-1 if reverse else 1) * np.asarray(c["force_on_second_n"])
        if not active:
            return
        if self.first is None:
            self.first = now
            delta = (qpos[36:38] - qpos[:2]) * (1 if side == 0 else -1)
            self.axis = delta / max(1e-9, np.linalg.norm(delta))
        self.peak = max(self.peak, float(np.linalg.norm(net)))
        self.impulse += net * dt
        self.seconds += dt

    @property
    def forward(self):
        return 0.0 if self.axis is None else float(self.impulse[:2] @ self.axis)

    def report(self):
        return {
            "skill": self.skill,
            "start_s": self.start,
            "first_s": self.first,
            "contact_ms": self.seconds * 1000,
            "peak_n": self.peak,
            "forward_ns": self.forward,
            "impulse_ns": self.impulse.tolist(),
        }


class ImpactWorld(World):
    measure_transfer = True

    def __init__(self):
        super().__init__(robot_model="boxing_agile", robot_contacts=True)

    def reset(self, *args, **kwargs):
        super().reset(*args, **kwargs)
        self.strikes = [[], []]
        self.active_contact = [None, None]

    def command(self, i, skill):
        if not super().command(i, skill):
            return False
        self.active_contact[i] = None
        if skill in SKILLS:
            hit = Strike(skill, float(self.data.time))
            self.strikes[i].append(hit)
            self.active_contact[i] = hit
        return True

    def _contacts(self):
        start = len(self.contacts)
        super()._contacts()
        if start == len(self.contacts):
            return
        for i, hit in enumerate(self.active_contact):
            if hit is not None:
                hit.observe(
                    i,
                    float(self.data.time),
                    self.model.opt.timestep,
                    self.contacts[start:],
                    self.data.qpos,
                    self.scored[i],
                )

    def margin(self, side):
        # Limit the contribution per action and subtract the opponent's return.
        return sum(
            sign * float(np.tanh(max(hit.forward, 0) / 5))
            for sign, player in ((1, side), (-1, 1 - side))
            for hit in self.strikes[player]
        )


class ImpactEnv(SkillDecisionEnv):
    def __init__(self):
        super().__init__(world=ImpactWorld(), episode_seconds=15, skills=ACTIONS)
        self.snapshot_deterministic = True

    def step(self, action):
        before = self.world.margin(self.agent_side)
        obs, _, done, truncated, info = super().step(action)
        reward = self.world.margin(self.agent_side) - before
        # The referee and the score stay unchanged for cross-policy evaluation.
        if done:
            reward += info["outcome"]
            if info["falls"][self.agent_side] or info["ring_out"][self.agent_side]:
                reward -= 5
        return obs, reward, done, truncated, info

    def transfer_record(self):
        return {
            key: [s.report() for s in self.world.strikes[side]]
            for key, side in (
                ("delivered", self.agent_side),
                ("received", 1 - self.agent_side),
            )
        }


def cases(final=False):
    first = 1_760_000_000 if final else 1_750_000_000
    return [
        (first + 100 * repeat + 2 * j + k, gap, stance, side)
        for repeat in range(2 if final else 1)
        for j, gap in enumerate((0.55, 0.60, 0.65))
        for k, stance in enumerate(("hold", "guard"))
        for side in range(2)
    ]


def trial(world, skill, case, *, actor=None, tempo=1.0, trace=None, clip=None):
    """Compare on identical GigaBrain defenders, placements, seeds and start sides."""
    from fighter.controller import Controller

    seed, gap, stance, side = case
    other = 1 - side
    policy = world.controllers[0].policy
    world.controllers = [Controller(policy, world.clips) for _ in range(2)]
    if actor is not None:
        if actor.skill != skill or tempo != 1.0 or clip is not None:
            raise ValueError("Invalid actor for this trial")
        world.controllers[side] = Handoff(
            policy,
            world.clips,
            actor,
            lambda: world.data.xmat[world.torso[side]].reshape(3, 3),
        )
    elif tempo != 1.0 or clip is not None:
        q = reference(skill, tempo)[0] if clip is None else clip
        clips = dict(world.clips)
        clips[skill] = {
            "joint_pos": q[:, 7:],
            "body_pos": q[:, :3],
            "body_quat": q[:, 3:7],
        }
        world.controllers[side] = Controller(policy, clips)
    world.reset(gap, actuator_seed=seed)
    for _ in range(50):
        world.step()
    if (
        world.contact_impulse_ns
        or not world.command(side, skill)
        or not world.command(other, stance)
    ):
        raise ValueError("Invalid start")
    limits = world.model.jnt_range[world.model.actuator_trnid[:, 0]].reshape(2, 29, 2)[
        side
    ]
    velocity = speed_limits()
    data = np.empty((290, 7))
    start = world.data.time
    for tick in range(len(data)):
        q = world.step().reshape(2, 36)
        if trace is not None:
            hit = world.strikes[side][0]
            trace.append(
                (
                    q.ravel(),
                    world.score.copy(),
                    [c.skill for c in world.controllers],
                    f"Peak {hit.peak:.0f} N      Forward impulse {hit.forward:.2f} N·s      Contact {hit.seconds * 1000:.0f} ms",
                )
            )
        v = world.data.qvel.reshape(2, 35)[side]
        up = 1 - 2 * (q[side, 4] ** 2 + q[side, 5] ** 2)
        torque = (
            np.abs(np.asarray(world.substep_torque)) / world.effort_limits
        ).reshape(4, 2, 29)
        data[tick] = (
            q[side, 2],
            up,
            np.linalg.norm(v[:2]),
            (torque[:, side] >= 0.95).mean(),
            np.max(abs(v[6:]) / velocity),
            np.maximum(limits[:, 0] - q[side, 7:], q[side, 7:] - limits[:, 1]).max(),
            world.upright(other),
        )
    if (
        abs(world.data.time - start - len(data) / 50) > 1e-6
        or not np.isfinite(data).all()
    ):
        raise FloatingPointError("Invalid solver state")
    z, up, speed, sat, ratio, excess, defender_up = data.T
    ctrl = world.controllers[side]
    returned = not ctrl.busy and (actor is None or ctrl.returned)
    stable = bool(
        returned
        and (z > 0.55).all()
        and (up > 0.70).all()
        and ((z > 0.68) & (up > np.cos(np.deg2rad(12))) & (speed < 0.35))[-25:].all()
        and ratio.max() <= 1.0
        and sat.mean() < 0.05
        and excess.max() < 0.05
    )
    hit = world.strikes[side][0]
    return {
        "seed": seed,
        "gap_m": gap,
        "stance": stance,
        "side": side,
        "stable": stable,
        "defender_upright": bool(defender_up.all()),
        "speed_ratio": float(ratio.max()),
        "saturation": float(sat.mean()),
        "limit_excess_rad": max(0.0, float(excess.max())),
        **hit.report(),
    }


def summarize(rows):
    return {
        "trials": len(rows),
        "stable": sum(r["stable"] for r in rows),
        "hits": sum(r["first_s"] is not None for r in rows),
        "mean_forward_ns": float(np.mean([r["forward_ns"] for r in rows])),
        "mean_peak_n": float(np.mean([r["peak_n"] for r in rows])),
        "defender_falls": sum(not r["defender_upright"] for r in rows),
    }


def opponent_panel(skill, actor, final=False):
    world = ImpactWorld()
    rows = [trial(world, skill, case, actor=actor) for case in cases(final)]
    return {"summary": summarize(rows), "matches": rows}


_world = None


def _measure(task):
    skill, tempo, case = task
    return trial(_world, skill, case, tempo=tempo)


def benchmark(workers):
    global _world
    _world = ImpactWorld()
    report = {"objective": OBJECTIVE, "league": contract(), "skills": {}}
    with multiprocessing.get_context("fork").Pool(workers) as pool:
        for skill in SKILLS:
            results = {}
            for tempo in (1.0, 1.3, 1.5):
                rows = pool.map(
                    _measure, [(skill, tempo, c) for c in cases()], chunksize=1
                )
                results[f"{tempo:.2f}"] = {"summary": summarize(rows), "matches": rows}
                print(skill, tempo, summarize(rows), flush=True)
            report["skills"][skill] = results
    STORE.mkdir(exist_ok=True, parents=True)
    atomic_json(STORE / "opponent.json", report)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workers", type=int, default=8)
    benchmark(**vars(p.parse_args()))
