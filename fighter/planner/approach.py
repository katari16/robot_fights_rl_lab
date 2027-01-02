"""Measure whether a forward step helps a punch against a guarding G1."""

import argparse
from pathlib import Path

import numpy as np
import torch

from fighter.specialists.train import atomic_json

from . import CLIPS, STORE
from .arena import Arena, gpu
from .footwork import adjust_step

DATA = Path(__file__).resolve().parents[2] / "docs/experiments/fighter/native5"


def screen(repeats, fraction=1.0, seed=1791800000, video=None):
    starts = [
        (seed + 100 * i + j, gap, side)
        for i in range(repeats)
        for j, gap in enumerate((0.65, 0.75, 0.85, 0.95))
        for side in range(2)
    ]
    cases = [
        (seed, gap, side, move, hand)
        for move in ("hold", "step_forward")
        for hand in ("right_punch", "left_punch")
        for seed, gap, side in starts
    ]
    seeds, gaps, sides, moves, hands = zip(*cases, strict=True)
    a = Arena(
        len(cases),
        punches=[DATA / (name + ".json") for name in ("left_punch", "right_punch")],
    )
    if fraction != 1.0:
        adjust_step(a.tracker, fraction)
    own = torch.arange(a.n, device="cuda") * 2 + torch.tensor(sides, device="cuda")
    opp = own ^ 1
    actions = torch.zeros(2 * a.n, device="cuda", dtype=torch.long)

    def launch(keys, defender):
        actions[own] = torch.tensor([CLIPS.index(k) for k in keys], device="cuda")
        actions[opp] = CLIPS.index(defender)
        return a.command(actions)

    def separation():
        return (a.q[own, :2] - a.q[opp, :2]).norm(dim=1)

    a.reset(gaps, seeds)
    a.step(50)
    if not launch(moves, "hold").all():
        raise ValueError("Unstable start")
    a.safety.zero_()
    entry = int(a.tracker.length[CLIPS.index("step_forward")])
    trace = []
    example = [
        cases.index((seed, 0.65, 0, move, "right_punch"))
        for move in ("hold", "step_forward")
    ]
    selected = torch.tensor(example, device="cuda")

    def record():
        rows = a.q.view(a.n, 72)[selected]
        counts = a.lane.view(a.n, 2, 13)[selected]
        active = a.tracker.skill.view(a.n, 2)[selected]
        trace.append(torch.cat((rows, counts[:, 0, :3], counts[:, 1, :1], active), 1))

    for _ in range(entry):
        a.step(1)
        if video:
            record()
    distance = separation()
    accepted = launch(hands, "guard")
    started = accepted[own] & accepted[opp]
    length = a.tracker.length[a.tracker.skill[own]]
    # Explicitly switch to nominal at the end of each skill, keeping the
    # unmodified controller state and motor history across transitions.
    nominal = torch.zeros_like(actions)
    settled = torch.ones_like(started)
    restored = torch.zeros_like(started)
    last = int(length.max())
    for i in range(last + 50):
        if i % 50 == 0 and (STORE / "STOP").exists():
            raise InterruptedError("Stopped by user")
        ready = a.ready()
        switch = torch.zeros_like(ready)
        switch[own] = (length == i) & ready[own]
        a.tracker.start(a.q, nominal, switch)
        restored |= switch[own]
        a.step(1)
        if video:
            record()
        if i >= last + 25:
            settled &= (
                (a.q[own, 2] > 0.68)
                & (1 - 2 * a.q[own, 4:6].square().sum(1) > 0.9781476)
                & (a.v[own, :2].norm(dim=1) < 0.35)
            )
    safety = a.check()
    lane, stats = a.lane[own], a.safety[own]
    saturation = stats[:, 3] / ((entry + last + 50) * a.substeps * 29)
    passed = (
        started
        & restored
        & settled
        & (lane[:, 11] > 0.55)
        & (lane[:, 12] > 0.7)
        & (stats[:, 1] <= 1)
        & (stats[:, 2] < 0.02)
        & (saturation < 0.05)
    )
    values = {
        "range_m": distance,
        "started": started,
        "hit": lane[:, 0],
        "peak_n": lane[:, 2],
        "forward_ns": lane[:, 1],
        "contact_s": stats[:, 4],
        "speed_ratio": stats[:, 1],
        "limit_rad": stats[:, 2],
        "saturation": saturation,
        "min_up": lane[:, 12],
        "min_height": lane[:, 11],
        "restored": restored,
        "settled": settled,
        "passed": passed,
    }
    rows = torch.stack(list(values.values()), 1).cpu().numpy()
    trials = [
        dict(
            seed=seed,
            gap_m=gap,
            side=side,
            entry=move,
            hand=hand,
            **dict(zip(values, row.tolist(), strict=True)),
        )
        for (seed, gap, side, move, hand), row in zip(cases, rows, strict=True)
    ]
    summary = []
    for gap, move, hand in sorted({(x[1], x[3], x[4]) for x in cases}):
        matches = [
            t
            for t in trials
            if (t["gap_m"], t["entry"], t["hand"]) == (gap, move, hand)
        ]
        row = {"gap_m": gap, "entry": move, "hand": hand, "n": len(matches)}
        for key in ("started", "hit", "restored", "settled", "passed"):
            row[key] = int(sum(t[key] for t in matches))
        for key in ("range_m", "forward_ns", "peak_n"):
            row[key] = float(np.mean([t[key] for t in matches]))
        summary.append(row)
        print(
            gap,
            move,
            hand,
            row["hit"],
            row["passed"],
            round(row["range_m"], 3),
            round(row["forward_ns"], 3),
        )
    if video:
        from fighter.league.replay import render

        samples = torch.stack(trace).cpu().numpy()
        expected = [
            [trials[i][k] for k in ("hit", "forward_ns", "peak_n")] for i in example
        ]
        np.testing.assert_array_equal(samples[-1, :, 72:75], expected)
        clips = [
            [
                (
                    x[:72],
                    x[[72, 75]].astype(int),
                    [CLIPS[int(k)] for k in x[76:]],
                    f"Peak {x[74]:.0f} N     Forward impulse {x[73]:.2f} N·s",
                )
                for x in scene
            ]
            for scene in samples.transpose(1, 0, 2)
        ]
        render(
            a.model,
            clips,
            [
                "Right punch   /   Stationary",
                f"Right punch   /   Step at {fraction:.0%}",
            ],
            "guard",
            seed,
            video,
            poster_frame=94,
            panel="Approach at 0.65 m",
        )
    return dict(
        step_fraction=fraction,
        punch_adapters=a.punch_hashes,
        entry_frames=entry,
        **safety,
        groups=summary,
        trials=trials,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeats", type=int, default=8)
    parser.add_argument("--fraction", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=1791800000)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--video", type=Path)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("Choose at least one seed per start")
    if args.out is None:
        if args.fraction != 1 or args.seed != 1791800000 or args.repeats != 8:
            parser.error("Choose --out for a separate experiment")
        args.out = STORE / "approach.json"
    with gpu():
        atomic_json(
            args.out, screen(args.repeats, args.fraction, args.seed, args.video)
        )
