"""Search retargeted boxing G1 motions under frozen GigaBrain control in simulation."""

import argparse
import hashlib
import json
from pathlib import Path

import mujoco as mj
import numpy as np

from fighter.model import build_spec, speed_limits
from fighter.specialists.train import atomic_json, reference

from . import STORE
from .arena import Arena, gpu
from .repertoire import Repertoire
from .skill_search import COLUMNS, compare, summarize
from .strike_trials import BASE

SKILLS = ("left_punch", "right_punch", "right_kick")
METRICS = (
    *COLUMNS,
    "peak_forward_mps",
    "contact_forward_mps",
    "contact_mps",
    "contact_s",
)


class VelocityArena(Arena):
    def _physics(self):
        if not hasattr(self, "velocity"):
            self.velocity = self.q.new_zeros(2 * self.n, 4)
            self.last_xyz = self.q.new_zeros(2 * self.n, 3, 3)
        super()._physics()
        self.k.launch(
            "velocity",
            2 * self.n,
            self.geom,
            self.landmarks,
            self.contact_role,
            self.lane,
            self.q,
            self.tick,
            self.last_xyz,
            self.velocity,
            self.model.ngeom,
            2 * self.n,
            50 * self.substeps,
        )


def reshape(skill, source, x):
    """Change load, extension and follow through. Keep every joint inside its rate bound."""
    if (
        skill not in SKILLS
        or np.ndim(x) != 1
        or len(x) not in (12, 16, 18)
        or not np.isfinite(x).all()
        or np.max(np.abs(x)) > 1
    ):
        raise ValueError("Invalid strike or motion parameters")
    prep, drive, reset, load, turn, reach, height, angle, lean, guard, support, hold = (
        x[:12]
    )
    q = source.astype(float).copy()
    f = np.arange(len(q))

    def pulse(t, width):
        return np.maximum(0, 1 - ((f - t) / width) ** 2) ** 2

    if skill == "right_kick":
        chamber = pulse(22, 9)
        extend = pulse(32, 13)
        shift = pulse(33, 30)
        q[:, 13] += 0.22 * load * chamber + 0.19 * height * extend
        q[:, 16] += 0.23 * load * chamber - 0.31 * reach * extend
        q[:, 14] += 0.10 * angle * extend
        q[:, 15] += 0.20 * turn * extend
        q[:, 21] += 0.17 * lean * shift
        q[:, 20] += 0.12 * support * shift
        q[:, 19] += 0.22 * guard * shift
        q[:, 17] += 0.32 * hold * extend
        if len(x) == 18:
            # Adjust support during lift and retraction separately. Counter-roll
            # hip and ankle, then re-anchor the stance foot after resampling.
            lift, tuck, early_shift, late_shift, flex, twist_back = x[12:]
            q[:, 13] -= 0.25 * lift * pulse(24, 10)
            q[:, 16] += 0.38 * tuck * pulse(26, 9)
            roll = 0.054 * early_shift * pulse(24, 15) + 0.09 * late_shift * pulse(
                50, 20
            )
            q[:, 8] += roll
            q[:, 12] -= roll
            q[:, [7, 10, 11]] += (
                0.068 * flex * pulse(45, 28)[:, None] * np.array([-1, 2, -1])
            )
            q[:, 20] += 0.19 * twist_back * pulse(48, 17)
        if len(x) == 16:
            # Lift with a flexed knee. Delay extension independently of the hip
            # so the foot can clear the other leg before the forward drive.
            bend, delay, abduction, balance = x[12:]
            lift = pulse(24, 10)
            q[:, 13] -= (0.15 + 0.13 * bend) * lift
            q[:, 16] += (0.13 + 0.12 * bend) * lift
            tuck = pulse(27, 8)
            q[:, 16] += (0.41 + 0.38 * delay) * tuck
            q[:, 14] -= 0.16 * abduction * lift
            q[:, 15] += 0.23 * abduction * pulse(28, 11)
            q[:, 21] -= (0.09 + 0.08 * balance) * lift
            q[:, 22] -= (0.48 + 0.38 * balance) * shift
            q[:, 25] -= 0.34 * shift
        dt = np.select(
            [f < 17, f < 32, f < 45],
            [0.92 + 0.20 * prep, 0.68 + 0.29 * drive, 0.50 + 0.38 * reset],
            default=0.88 + 0.12 * reset,
        )
    else:
        left = skill == "left_punch"
        sign = 1 if left else -1
        arm, other = (22, 29) if left else (29, 22)
        peak = 18 if left else 15
        early = pulse(peak - 8, peak - 8)
        impact = pulse(peak, 9)
        twist = pulse(peak - 2, 12)
        q[:, arm] += (0.32 + 0.32 * load) * early + 0.29 * height * impact
        q[:, arm + 1] += sign * (0.32 * angle * impact + 0.19 * support * early)
        q[:, arm + 2] += sign * 0.30 * hold * impact
        q[:, arm + 3] += 0.36 * reach * impact
        q[:, 19] += sign * ((0.22 + 0.21 * load) * early - 0.31 * turn * twist)
        q[:, 21] += 0.18 * lean * twist
        q[:, other] -= (0.26 + 0.24 * guard) * twist
        q[:, other + 3] -= (0.26 + 0.24 * guard) * twist
        if len(x) == 18:
            draw, cover, bend, flare, torque, rotate = x[12:]
            windup = pulse(peak - 7, 7)
            cover_phase = pulse(peak - 1, peak - 2)
            q[:, arm] += 0.37 * draw * windup
            q[:, arm + 3] -= 0.15 * draw * windup
            q[:, other] -= 0.57 * cover * cover_phase
            q[:, other + 3] -= 0.40 * bend * cover_phase
            q[:, other + 1] -= sign * 0.33 * flare * cover_phase
            q[:, 19] += sign * (0.34 * torque * windup - 0.26 * rotate * impact)
        if len(x) == 16:
            wind, snap, rotate, recover = x[12:]
            draw = pulse(peak - 7, 7)
            q[:, arm] += (0.35 + 0.32 * wind) * draw
            q[:, arm + 3] -= (0.20 + 0.14 * snap) * draw
            q[:, 19] += sign * (0.28 + 0.28 * rotate) * draw
            q[:, 21] -= 0.11 * draw
            q[:, arm + 1] += sign * 0.29 * recover * draw
            q[:, arm + 2] -= sign * (0.21 + 0.2 * snap) * draw
        dt = np.select(
            [f < peak - 7, f < peak + 1],
            [0.87 + 0.25 * prep, 0.65 + 0.29 * drive],
            default=0.83 + 0.16 * reset,
        )
    minimum = (abs(np.diff(q[:, 7:], axis=0)) * 50 / (0.97 * speed_limits())).max(
        axis=1
    )
    times = np.r_[0, np.maximum(dt[:-1], minimum).cumsum()]
    ticks = np.linspace(0, times[-1], 1 + int(np.ceil(times[-1])))
    out = np.stack([np.interp(ticks, times, col) for col in q.T], axis=1)
    out[:, 3:7] /= np.linalg.norm(out[:, 3:7], axis=1, keepdims=True)
    return out.astype(np.float32)


class Screen:
    def __init__(self):
        self.model = build_spec("boxing_agile").compile()
        self.data = mj.MjData(self.model)
        self.data.qpos[36] = 2.0
        self.own = np.array(
            [
                self.model.geom(i).name.startswith("g1_0/")
                for i in range(self.model.ngeom)
            ]
        )

    def pose(self, skill, source, x):
        q = reshape(skill, source, x)
        if len(x) == 18 and skill == "right_kick":
            foot = self.data.body("g1_0/left_ankle_roll_link")
            for t, row in enumerate(q):
                self.data.qpos[:36] = row
                mj.mj_kinematics(self.model, self.data)
                if t == 0:
                    anchor = foot.xpos.copy()
                row[:3] += anchor - foot.xpos
        return q

    def accepts(self, q):
        m, d = self.model, self.data
        lo, hi = m.jnt_range[1:30].T
        if (
            q.ndim != 2
            or q.shape[1] != 36
            or len(q) < 12
            or not np.allclose(q[0], q[-1], atol=1e-6)
            or not np.allclose(np.linalg.norm(q[:, 3:7], axis=1), 1)
            or not np.isfinite(q).all()
            or (q[:, 7:] < lo).any()
            or (q[:, 7:] > hi).any()
            or (abs(np.diff(q[:, 7:], axis=0)) * 50 > speed_limits()).any()
        ):
            return False
        foot = d.body("g1_0/left_ankle_roll_link")
        for t, row in enumerate(q):
            d.qpos[:36] = row
            mj.mj_fwdPosition(m, d)
            if t == 0:
                anchor = foot.xpos.copy()
            if np.linalg.norm(foot.xpos - anchor) > 0.002:
                return False
            for contact in d.contact:
                if contact.dist < -0.001:
                    own = self.own[contact.geom]
                    if own.all() or (own.any() and contact.dist < -0.005):
                        return False
        return True


def batch(screen, skill, parents, count, rng, scale, size=12):
    source, _ = reference(skill, 1, True)
    accepted = list(parents)
    motions = [source, *(screen.pose(skill, source, x) for x in parents)]
    for _ in range(100 * count + 1):
        if len(accepted) == count:
            return np.array(accepted), motions
        if not parents or rng.random() < 0.12:
            x = rng.uniform(-1, 1, size)
        else:
            x = (
                parents[rng.integers(len(parents))] + scale * rng.normal(size=size)
            ).clip(-1, 1)
        q = screen.pose(skill, source, x)
        if screen.accepts(q):
            accepted.append(x)
            motions.append(q)
    raise RuntimeError(f"No valid batch for {skill}, accepted {len(accepted)}")


def clean(rows):
    return (
        (rows[..., 4] > 0)
        & (rows[..., 5] <= 1)
        & (rows[..., 6] < 0.02)
        & (rows[..., 7] < 0.05)
    )


def rank(rows):
    good = clean(rows)
    hit = rows[..., 0] * good
    return (
        hit * (1.1 * rows[..., 10].clip(0, 5) + 0.24 * rows[..., 2].clip(0, 15) + 1)
        - 0.5 * rows[..., 1]
        - 0.08 * rows[..., 3].clip(0, 12)
        - 6 * (~good)
    ).mean(axis=-1)


def stats(rows):
    metrics = summarize(rows[:, :9])
    hit = rows[:, 0] > 0
    metrics.update(peak_mps=float(rows[:, 9].mean()), score=float(rank(rows)))
    for k, name in enumerate(METRICS[10:], 10):
        metrics[name] = float(rows[hit, k].mean()) if hit.any() else None
    return metrics


def merit(rows):
    # Penalize counterhits and failed physics checks more during refinement.
    return (
        rank(rows)
        - 1.5 * rows[..., 1].mean(axis=-1)
        - 5 * (~clean(rows)).mean(axis=-1)
        + 0.16 * (clean(rows) * rows[..., 2].clip(0, 14)).mean(axis=-1)
    )


def trial(output, population, params, seed, trials, save):
    from .strike_trials import evaluate

    labels = ["existing", "fitted", *[f"x{i}" for i in range(len(params[0]))]]
    names = []
    library = {}
    for skill, pool in zip(SKILLS, population, strict=True):
        base = BASE.get(skill, skill)
        names.append(base)
        for label, q in zip(labels[1:], pool, strict=True):
            name = base + "@" + label
            names.append(name)
            library[name] = q
    lib = Repertoire(library, revised=True)
    print("Running", len(names) * trials, "worlds", output.name, flush=True)
    rows, trace, starts, status = evaluate(
        lib,
        SKILLS,
        labels,
        names,
        trials,
        seed,
        arena_type=VelocityArena,
        record_trace=save,
    )
    output.mkdir(parents=True, exist_ok=True)
    path = output / "trials.npz"
    np.savez(
        path,
        rows=rows,
        trace=trace,
        skills=SKILLS,
        labels=labels,
        params=params,
        columns=METRICS,
        **{k: np.stack([c[k] for c in starts]) for k in starts[0]},
    )
    summary = {}
    ordered = []
    for i, skill in enumerate(SKILLS):
        data = rows[i]
        objective = merit if len(params[i][0]) == 18 else rank
        order = np.argsort(-objective(data[2:]))
        ordered.append(order)
        summary[skill] = {
            label: stats(group) for label, group in zip(labels, data, strict=True)
        }
        if save and len(labels) == 3:
            summary[skill]["comparison"] = compare(data[:, :, :9], seed + i)
        print(skill, "hits / passed / contact m/s / peak m/s / impulse / counters")
        for j in [0, 1, *(order[:3] + 2)]:
            s = summary[skill][labels[j]]
            print(
                labels[j],
                s["hits"],
                s["passed"],
                round(s["contact_forward_mps"] or 0, 2),
                round(s["peak_mps"], 2),
                round(s["forward_ns"], 2),
                s["received"],
                round(float(objective(data[j])), 2),
                flush=True,
            )
    atomic_json(
        output / "summary.json",
        {
            "seed": seed,
            "trials": trials,
            "physics": status,
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "motion_sha256": lib.digest,
            "reference": {skill: reference(skill, 1, True)[1] for skill in SKILLS},
            "selection": "merit" if len(params[0][0]) == 18 else "rank",
            "results": summary,
        },
    )
    return ordered


def search(output, seed, count, trials, rounds, confirm, extended=False, refine=None):
    if min(count, trials, rounds, confirm) < 1 or trials % 2 or confirm % 2:
        raise ValueError("Positive counts and paired trial sizes required")
    screen = Screen()
    parents = [[] for _ in SKILLS]
    if refine:
        report = json.loads((refine / "summary.json").read_text())
        archive_path = refine / "trials.npz"
        if hashlib.sha256(archive_path.read_bytes()).hexdigest() != report["sha256"]:
            raise ValueError("Unmatched parent archive")
        with np.load(archive_path, allow_pickle=False) as archive:
            initial = archive["params"]
            if (
                extended
                or initial.shape != (3, 1, 12)
                or archive["skills"].tolist() != list(SKILLS)
            ):
                raise ValueError("Refine a confirmed first search")
            for i, skill in enumerate(SKILLS):
                x = np.r_[initial[i, 0], np.zeros(6)]
                if not screen.accepts(
                    screen.pose(skill, reference(skill, 1, True)[0], x)
                ):
                    raise ValueError("Invalid parent")
                parents[i] = [x]
    for g in range(rounds + 1):
        if (STORE / "STOP").exists() or (output / "STOP").exists():
            raise InterruptedError("Stopped by user")
        save = g == rounds
        rng = np.random.default_rng(seed + 10 * g)
        populations = []
        params = []
        for i, skill in enumerate(SKILLS):
            x, pool = batch(
                screen,
                skill,
                parents[i][:1] if save else parents[i],
                1 if save else count,
                rng,
                0.5 * 0.72**g,
                18 if refine else (16 if extended else 12),
            )
            params.append(x)
            populations.append(pool)
        folder = output / ("confirm" if save else f"round_{g:02}")
        order = trial(
            folder,
            populations,
            params,
            seed + 10 * g + 1,
            confirm if save else trials,
            save,
        )
        parents = [
            list(x[o[: max(1, count // 5)]]) for x, o in zip(params, order, strict=True)
        ]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--extended",
        action="store_true",
        help="Search the extra knee chamber and arm windup parameters",
    )
    parser.add_argument(
        "--refine",
        type=Path,
        help="Use a first search confirmation to refine support and guard",
    )
    parser.add_argument("--seed", type=int, default=91471)
    parser.add_argument("--count", type=int, default=22)
    parser.add_argument("--rounds", type=int, default=4)
    parser.add_argument("--trials", type=int, default=12)
    parser.add_argument("--confirm", type=int, default=120)
    with gpu():
        search(**vars(parser.parse_args()))
