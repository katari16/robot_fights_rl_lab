"""Matched MuJoCo Warp evaluations of retargeted strikes. No hardware commands."""

import argparse
import hashlib
from pathlib import Path

import numpy as np
import torch
import warp as wp

from fighter.specialists import STORE, STRIKES
from fighter.specialists.train import atomic_json, reference

from .arena import Arena, gpu
from .boxing import PUNCHES
from .repertoire import Combat, Repertoire
from .skill_search import COLUMNS, RIVALS, cases, compare, summarize
from .specialist import Specialist

# The existing right leg command is a side kick. Keep its semantics and label
# the newly fitted kick separately in the report.
BASE = {"right_kick": "right_side_kick"}


def candidate(skill):
    return BASE.get(skill, skill) + "@fit"


class StrikeLibrary(Repertoire):
    """Add candidates without replacing any registered action or recurrent state."""

    def __init__(self, weights):
        self.weights = weights
        self.sources = {}
        poses = {}
        for skill in STRIKES:
            q, sha = reference(skill, 1, True)
            poses[candidate(skill)] = q
            self.sources[skill] = sha
        super().__init__(poses, revised=True)

    def install(self, a):
        super().install(a)
        self.actors = {}
        if not self.weights:
            return
        self.travel = True
        self.authority = a.q.new_zeros(2 * a.n, 1)
        self.torsos = wp.to_torch(a.d.xmat)
        self.ids = torch.tensor(
            [a.model.body(f"g1_{i}/torso_link").id for i in range(2)], device=a.q.device
        )
        for skill, path in self.weights.items():
            actor = Specialist(path, 2 * a.n, a.q.device)
            idx = self.names.index(candidate(skill))
            if (
                actor.name != skill
                or actor.frames != self.lens[idx]
                or actor.reference_sha != self.sources[skill]
            ):
                raise ValueError(f"Unmatched actor for {skill}")
            self.actors[skill] = (idx, actor)

    def guide(self, a):
        torso = self.torsos[:, self.ids].reshape(-1, 3, 3)
        tr = a.tracker
        for idx, actor in self.actors.values():
            active = (tr.skill == idx) & (tr.frame > 0) & (tr.frame <= actor.frames)
            t = (tr.frame - 1).clamp(0, actor.frames - 1)
            correction = actor.step(a.q, a.v, torso, t, active & (t == 0))
            w = (torch.minimum(t, actor.frames - 1 - t) / 6.0).clamp(0, 1)
            blend = self.authority * (w * w * (3 - 2 * w))[:, None]
            proposed = actor.assist(a.targets, correction, blend)
            a.targets.copy_(torch.where(active[:, None], proposed, a.targets))


def evaluate(
    lib,
    skills,
    labels,
    names,
    trials,
    seed,
    *,
    strength=None,
    arena_type=Arena,
    record_trace=True,
):
    """Run each skill and variant against exactly the same paired opponents."""
    n = len(skills) * len(labels) * trials
    a = arena_type(
        n, punches=PUNCHES, range_step=True, boxing=True, fitted=True, repertoire=lib
    )
    m = Combat(a)
    starts = [cases(skill, trials, seed + i) for i, skill in enumerate(skills)]
    arrays = {
        k: np.concatenate([np.tile(c[k], len(labels)) for c in starts])
        for k in starts[0]
    }
    m.start(arrays["gap"], arrays["delays"], arrays["yaw"])

    def tensor(x):
        return torch.as_tensor(x, device=m.device)

    own = tensor(2 * np.arange(n) + arrays["side"])
    rival = own ^ 1
    chosen = tensor(np.repeat([m.names.index(x) for x in names], trials))
    counter = tensor(np.array([m.names.index(x) for x in RIVALS])[arrays["rival"]])
    delay = tensor(arrays["offset"])
    if strength is not None:
        lib.authority[own, 0] = tensor(strength).float()
    a.safety.zero_()
    velocity = getattr(a, "velocity", None)
    if velocity is not None:
        velocity.zero_()
        start_s = a.tick.item() / (50 * a.substeps)
    stable = torch.ones_like(m.errors)
    steps = (
        max(
            max(lib.lens[m.names.index(x)] for x in names),
            max(lib.lens[m.names.index(x)] for x in RIVALS) + int(delay.max()),
        )
        + 65
    )
    trace = a.q.new_empty(steps + 1 if record_trace else 0, n, 80)

    def record(t):
        if not record_trace:
            return
        trace[t, :, :72] = a.q.view(n, 72)
        trace[t, :, 72:78] = a.score.view(n, 6)
        trace[t, :, 78:] = a.lane[:, 2].reshape(n, 2)

    record(0)
    cmd = torch.zeros_like(m.ids)
    for t in range(steps):
        cmd.zero_()
        if t == 0:
            cmd[own] = chosen
        cmd[rival] = torch.where(delay == t, counter, 0)
        m.execute(cmd, cmd != 0)
        record(t + 1)
        if t >= steps - 25:
            stable &= (
                (a.q[:, 2] > 0.68)
                & ((1 - 2 * a.q[:, 4:6].square().sum(1)) > 0.9781476)
                & (a.v[:, :2].norm(dim=1) < 0.35)
            )
    status = a.check()
    stable &= (
        (a.lane[:, 11] > 0.55) & (a.lane[:, 12] > 0.7) & ~a.lost & ~a.tracker.busy()
    )
    worst = torch.maximum(a.safety[own], a.safety[rival])
    data = torch.stack(
        (
            a.score[own, 0],
            a.score[rival, 0],
            a.score[own, 1],
            a.score[rival, 1],
            stable[own] & stable[rival],
            worst[:, 1],
            worst[:, 2],
            worst[:, 3] / (steps * a.substeps * 29),
            a.lane[own, 2],
        ),
        dim=1,
    )
    if velocity is not None:
        v = velocity[own]
        v[:, 3] = (v[:, 3] - start_s).clamp_min(0)
        data = torch.cat((data, v), 1)
    rows = data.cpu().numpy().reshape(len(skills), len(labels), trials, -1)
    traces = (
        trace.cpu().numpy().reshape(len(trace), len(skills), len(labels), trials, 80)
    )
    if not np.isfinite(rows).all() or not np.isfinite(traces).all():
        raise FloatingPointError("Invalid trial")
    return rows, traces, starts, status


def run(output, trials, seed, levels):
    if (
        not levels
        or levels[0] != 0
        or not all(0 < x <= 1 for x in levels[1:])
        or len(set(levels)) != len(levels)
    ):
        raise ValueError(
            "First candidate is tracking only. Residual blend must be in [0,1]"
        )
    weights = {}
    if any(levels):
        # The trainers publish actor.npz by atomic rename. Freeze one generation
        # per strike so a concurrent save cannot change the measured digest.
        snapshots = output / "actors"
        snapshots.mkdir(parents=True, exist_ok=True)
        for skill in STRIKES:
            path = STORE / ("retargeted_v2_impact_" + skill) / "actor.npz"
            weights[skill] = snapshots / (skill + ".npz")
            if not weights[skill].exists():
                temp = weights[skill].with_suffix(".tmp")
                temp.write_bytes(path.read_bytes())
                temp.replace(weights[skill])
    lib = StrikeLibrary(weights)
    labels = ["guard", "existing", "fitted", *[f"residual_{v:g}" for v in levels[1:]]]
    names = [
        name
        for skill in STRIKES
        for name in ("hold", BASE.get(skill, skill), *[candidate(skill)] * len(levels))
    ]
    strength = (
        np.tile(np.repeat([0.0, 0.0, *levels], trials), len(STRIKES))
        if weights
        else None
    )
    rows, traces, starts, status = evaluate(
        lib, STRIKES, labels, names, trials, seed, strength=strength
    )
    output.mkdir(exist_ok=True, parents=True)
    results = {}
    for i, skill in enumerate(STRIKES):
        results[skill] = {}
        for j, label in enumerate(labels):
            group = summarize(rows[i, j])
            results[skill][label] = group
            print(
                skill,
                label,
                "passed",
                group["passed"],
                "hits",
                group["hits"],
                "mean impulse",
                round(group["forward_ns"], 3),
                "peak",
                round(group["peak_n"], 1),
                "recovered",
                group["recovered"],
                "flags",
                group["flags"],
            )
    checks = {}
    for i, skill in enumerate(STRIKES):
        checks[skill] = {}
        for j in range(2, len(labels)):
            # Exclude idle. Require a residual to beat both the current
            # controller and the identical fitted trajectory without assistance.
            selection = [1, 2] if j == 2 else [1, 2, j]
            review = compare(rows[i, selection], seed + i)
            checks[skill][labels[j]] = {k: review[k] for k in ("changes", "eligible")}
    path = output / "trials.npz"
    np.savez(
        path,
        rows=rows,
        trace=traces,
        skills=STRIKES,
        labels=labels,
        columns=COLUMNS,
        **{k: np.stack([c[k] for c in starts]) for k in starts[0]},
    )
    atomic_json(
        output / "summary.json",
        {
            "seed": seed,
            "trials": trials,
            "physics": status,
            "reference": lib.sources,
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "existing": BASE,
            "checks": checks,
            "actors": {
                k: {"iteration": v.iteration, "sha256": v.digest, "parity": v.parity}
                for k, (_, v) in lib.actors.items()
            },
            "results": results,
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--trials", type=int, default=48)
    parser.add_argument("--seed", type=int, default=74629)
    parser.add_argument("--levels", type=float, nargs="+", default=[0.0])
    with gpu():
        run(**vars(parser.parse_args()))
