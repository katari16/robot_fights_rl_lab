"""Evaluate short approaches in a separate G1 arena without modifying league skills."""

import argparse
import hashlib
import json
import multiprocessing
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from fighter.env import SkillDecisionEnv
from fighter.league.arena import ACTIONS, STORE, bout, exported, make_arena
from fighter.league.benchmark import OPPONENTS, paired
from fighter.league.rollouts import aggregate, anchors
from fighter.league.train import write_json
from fighter.model import nominal, speed_limits
from fighter.prepare import resample
from fighter.qualify import trial

WALK = (
    Path(__file__).resolve().parents[2]
    / "external/ProtoMotions/data/g1-kimodo-generated/output_walk.csv"
)
_env = None
SEGMENT = (13, 32, 0.32)
PARENT = "paired/step_000413"
STEP = len(ACTIONS)


def qualified():
    """Require the full motor delay and recovery push grid for this step."""
    data = json.loads((STORE / "footwork_push.json").read_text())
    if data.get("step_sha256") != step_digest():
        raise ValueError("The step changed since qualification")
    rows = [r for r in data["trials"] if tuple(r["segment"]) == SEGMENT]
    required = {(seed, push) for seed in (11, 33, 55, 77) for push in (0, 40, 80)}
    if (
        len(rows) != len(required)
        or {(r["seed"], r["push_n"]) for r in rows} != required
        or not all(r["simulation_pass"] for r in rows)
    ):
        raise ValueError("Incomplete or failed step qualification")
    return rows


def step_digest():
    return hashlib.sha256(reference(*SEGMENT).tobytes()).hexdigest()


class ApproachEnv(SkillDecisionEnv):
    """Keep the original input dimensions for the two frozen selectors."""

    two_sided = False

    def observe(self, side):
        return super().observe(side)[:-1]

    def masks_for(self, side):
        mask = super().masks_for(side)
        if side != self.agent_side and not self.two_sided:
            mask[STEP] = False
        return mask


def arena(world=None, episode_seconds=30):
    base = (
        make_arena() if world is None else SkillDecisionEnv(world=world, skills=ACTIONS)
    )
    if base.world.robot_model != "boxing_agile" or base.world.backend != "mujoco":
        raise ValueError("The step trial requires boxing_agile in MuJoCo")
    if set(base.world.clips) != set(ACTIONS):
        raise ValueError("Use the five standard skills before installing footwork")
    install(base, reference(*SEGMENT))
    env = ApproachEnv(
        world=base.world,
        skills=(*ACTIONS, "step_forward"),
        episode_seconds=episode_seconds,
    )
    env.observation_space = base.observation_space
    env.snapshot_deterministic = True
    return env


def decision(plan, x, scores, index):
    """Original pilot rule, also a frozen sparring partner for the timing learner.

    It can start a countdown after a naturally selected hold. Use DelayedStep
    for an explicit commitment at the first opportunity only.
    """
    if index == 1 and x[178] and x[183] >= 0.75:
        if plan == "step":
            return STEP
        if plan.startswith("wait"):
            return 0
    if plan.startswith("wait") and index > 1 and x[103] and x[183] >= 0.75:
        delay = int(plan[4:])
        if index <= delay:
            return 0
        if index == delay + 1:
            return STEP
    return int(scores.argmax())


class DelayedStep:
    def __init__(self, ticks):
        self.ticks = ticks
        self.pending = False

    def __call__(self, x, scores, index):
        if index == 1:
            self.pending = bool(x[178] and x[183] >= 0.75)
        if self.pending and x[183] >= 0.75:
            if index <= self.ticks:
                return 0
            self.pending = False
            return STEP
        self.pending = False
        return int(scores.argmax())


def matchup(task):
    name, weights, rival, opponent, seed, side = task
    rows, result = bout(
        _env,
        weights,
        rival,
        opponent,
        seed,
        side,
        decide=DelayedStep(int(name[5:])) if name != "base" else None,
    )
    result["ranges"] = [round(float(x[183]), 4) for x, *_ in rows]
    return result


PANELS = {
    "compare": (
        range(362001, 362017),
        ("base", "timed0", "timed2", "timed5", "timed8"),
    ),
    "confirm": (range(362101, 362165), ("base", "timed8")),
    "panel": (range(362201, 362217), ("base", "timed8")),
    "replication": (range(362301, 362365), ("base", "timed8")),
}


def compare(label, workers):
    global _env
    qualified()
    _env = arena()
    parent = exported(STORE / (PARENT + ".npz"))
    seeds, plans = PANELS[label]
    groups = {name: [] for name in plans}
    with multiprocessing.get_context("fork").Pool(workers) as pool:
        rivals = anchors() if label == "panel" else {PARENT: parent}
        for rival in OPPONENTS if label == "panel" else (PARENT,):
            if (STORE / "STOP").exists():
                return
            tasks = [
                (name, parent, rival, rivals[rival], seed, side)
                for name in plans
                for seed in seeds
                for side in range(2)
            ]
            results = pool.map_async(matchup, tasks, chunksize=1).get(timeout=1200)
            n = len(seeds) * 2
            for i, name in enumerate(plans):
                groups[name].extend(results[i * n : (i + 1) * n])
    for name, group in groups.items():
        print(name, aggregate(group), sum(STEP in m["actions"] for m in group))
    write_json(STORE / f"step_{label}.json", groups)


def summarize():
    checks = qualified()
    result = {
        "selector": PARENT,
        "segment": list(SEGMENT),
        "recovery_checks": len(checks),
        "mean_travel_m": float(
            np.mean([d[0] for r in checks for d in r["displacement"]])
        ),
        "peak_speed_ratio": max(r["peak_speed_ratio"] for r in checks),
    }
    for name, (seeds, plans) in PANELS.items():
        groups = json.loads((STORE / f"step_{name}.json").read_text())
        rivals = OPPONENTS if name == "panel" else (PARENT,)
        expected = {
            (seed, side, rival)
            for seed in seeds
            for side in range(2)
            for rival in rivals
        }
        panel = {}
        for plan in plans:
            rows = groups[plan]
            if (
                len(rows) != len(expected)
                or {(r["seed"], r["side"], r["rival"]) for r in rows} != expected
            ):
                raise ValueError(f"Incomplete {name} panel for {plan}")
            panel[plan] = {
                **aggregate(rows),
                "steps": sum(STEP in r["actions"] for r in rows),
                "ring_outs": sum(r["ring_out"] for r in rows),
                "vs_base": paired(rows, groups["base"]),
                "by_opponent": {
                    rival: aggregate([r for r in rows if r["rival"] == rival])
                    for rival in rivals
                },
            }
        result[name] = panel
    write_json(STORE / "footwork.json", result)
    for name in ("confirm", "panel", "replication"):
        print(name, result[name]["timed8"]["vs_base"])


def reference(start, frames, distance):
    """Taper a 30 Hz Kimodo stride into and out of the G1 nominal posture."""
    q = np.loadtxt(WALK, delimiter=",")[start : start + frames + 1].copy()
    if (
        start < 0
        or frames < 1
        or q.shape != (frames + 1, 36)
        or not np.isfinite(q).all()
        or not np.isfinite(distance)
        or distance <= 0
    ):
        raise ValueError("Invalid walk segment")
    pose = nominal()
    q = resample(q, 30)
    xy = q[:, :2] - q[0, :2]
    direction = np.arctan2(xy[-1, 1], xy[-1, 0])
    align = Rotation.from_euler("z", -direction)
    length = np.linalg.norm(xy[-1])
    if length <= 1e-6:
        raise ValueError("Walk segment has no net displacement")
    stride = align.apply(np.c_[xy, np.zeros(len(xy))])
    angles = (align * Rotation.from_quat(q[:, [4, 5, 6, 3]])).as_rotvec()
    ramp = np.clip(np.minimum(np.arange(len(q)), np.arange(len(q))[::-1]) / 14, 0, 1)
    ramp = ramp * ramp * (3 - 2 * ramp)
    scale = np.sqrt(distance / length)
    result = np.tile(pose, (len(q), 1))
    result[:, 0] = stride[:, 0] * distance / length
    result[:, 1] = stride[:, 1] * ramp * scale
    result[:, 2] += (q[:, 2] - pose[2]) * ramp * scale
    result[:, 3:7] = Rotation.from_rotvec(angles * (ramp * scale)[:, None]).as_quat()[
        :, [3, 0, 1, 2]
    ]
    result[:, 7:] += (q[:, 7:] - pose[7:]) * (ramp * scale)[:, None]
    return np.vstack([np.tile(pose, (10, 1)), result, np.tile(result[-1], (35, 1))])


def install(env, q):
    env.world.clips["step_forward"] = {
        "joint_pos": q[:, 7:],
        "body_pos": q[:, :3],
        "body_quat": q[:, 3:7],
    }


def check(task):
    start, frames, distance, seed, push = task
    q = reference(start, frames, distance)
    install(_env, q)
    row = trial(_env.world, "step_forward", seed, push)
    delta = _env.world.data.qpos.reshape(2, 36)[:, :2].copy()
    delta[:, 0] += [1.05, -1.05]
    delta[1] *= -1
    row.update(
        segment=[start, frames, distance],
        displacement=delta.tolist(),
        reference_speed_ratio=float(
            np.max(np.abs(np.gradient(q[:, 7:], 0.02, axis=0)) / speed_limits())
        ),
    )
    return row


def screen(pushes=False):
    global _env
    if (STORE / "STOP").exists():
        return
    _env = make_arena()
    tasks = [
        (s, n, d, 0, 0.0)
        for s in (5, 13, 21, 29)
        for n in (16, 32, 48)
        for d in (0.20, 0.32)
    ]
    if pushes:
        tasks = [
            (s, 32, d, seed, push)
            for s, d in ((5, 0.32), (13, 0.20), (5, 0.20), (13, 0.32))
            for seed in (11, 33, 55, 77)
            for push in (0, 40, 80)
        ]
    with multiprocessing.get_context("fork").Pool(18) as pool:
        rows = pool.map_async(check, tasks, chunksize=1).get(timeout=600)
    write_json(
        STORE / ("footwork_push.json" if pushes else "footwork_screen.json"),
        {"trials": rows, "step_sha256": step_digest()},
    )
    for r in rows:
        print(
            r["segment"],
            r["simulation_pass"],
            np.round(r["displacement"], 3).tolist(),
            round(r["peak_speed_ratio"], 3),
            round(r["joint_rmse_rad"], 3),
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["screen", "pushes", *PANELS, "summarize"])
    parser.add_argument("--workers", type=int, default=24)
    args = parser.parse_args()
    STORE.mkdir(exist_ok=True, parents=True)
    if (STORE / "STOP").exists():
        raise SystemExit
    if args.command in PANELS:
        compare(args.command, args.workers)
    elif args.command == "summarize":
        summarize()
    else:
        screen(args.command == "pushes")
