"""Paired SuperMimic contact trials with the frozen GigaBrain planner motions."""

import argparse
import time
from pathlib import Path

import numpy as np
import torch
import warp as wp

from fighter.specialists import SKILLS
from fighter.specialists.train import atomic_json

from . import CLIPS, STORE
from .arena import Arena, gpu
from .specialist import Specialist


def starts(repeats, seed):
    return [
        (seed + 100 * r + 2 * g + k, gap, stance, side)
        for r in range(repeats)
        for g, gap in enumerate((0.55, 0.60, 0.65))
        for k, stance in enumerate(("hold", "guard"))
        for side in range(2)
    ]


def compare(arena, actor, cases, gains, record=False, adapter=None):
    """One skill and one opponent per world. Replay every case for every gain."""
    tr = arena.tracker
    n = arena.n
    skill = CLIPS.index(actor.name)
    trials = cases * len(gains)
    if n != len(trials) or not cases or len(gains) < 1:
        raise ValueError("Require one physical world for every condition")
    if any(not 0 <= gain <= 1 for gain in gains):
        raise ValueError("Invalid SuperMimic gain")
    seeds, gaps, stance, side = zip(*trials, strict=True)
    ids = torch.arange(n, device="cuda")
    own = 2 * ids + torch.tensor(side, device="cuda")
    opp = own ^ 1
    worlds = torch.tensor(
        [arena.model.body(f"g1_{i}/torso_link").id for i in range(2)], device="cuda"
    )
    torso_ids = worlds[own % 2]
    xmat = wp.to_torch(arena.d.xmat)
    strength = arena.q.new_tensor(gains).repeat_interleave(len(cases))[:, None]
    length = int(tr.length[skill].item())
    # Match the phase of each trained actor to the retimed league reference.
    frames = torch.linspace(0, actor.frames - 1, length, device="cuda").round().long()
    arena.reset(gaps, seeds)
    arena.step(50)
    actions = torch.zeros(2 * n, dtype=torch.long, device="cuda")
    actions[own] = skill
    actions[opp] = torch.tensor([CLIPS.index(k) for k in stance], device="cuda")
    if not arena.command(actions).all().item():
        raise ValueError("Invalid stance")
    arena.safety.zero_()
    stable = []
    tracking = []
    traces = []
    begin = time.monotonic()
    for tick in range(length + 50):
        if tick % 50 == 0 and (STORE / "STOP").exists():
            raise InterruptedError("Stopped by user")
        arena.controller.replay()
        if tick < length:
            frame = frames[tick].expand(n)
            if adapter is not None:
                frame = adapter.frame(tick, frame)
            start = torch.full((n,), tick == 0, device="cuda")
            correction = actor.step(
                arena.q[own], arena.v[own], xmat[ids, torso_ids], frame, start
            )
            if adapter is not None:
                correction = adapter.apply(tick, correction)
            w = min(1.0, (tick + 1) / 10, (length - tick - 1) / 10)
            window = w * w * (3 - 2 * w)
            arena.targets[own] = actor.assist(
                arena.targets[own], correction, strength * window
            )
        for _ in range(arena.substeps):
            wp.capture_launch(arena.physics)
        q = arena.q[own]
        ref = tr.joints[tr.offset[skill] + min(tick, length - 1)]
        tracking.append((q[:, 7:][:, tr.to_policy] - ref).square().mean(1))
        if tick >= length + 25:
            stable.append(
                (q[:, 2] > 0.68)
                & ((1 - 2 * q[:, 4:6].square().sum(1)) > 0.9781476)
                & (arena.v[own, :2].norm(dim=1) < 0.35)
            )
        if record:
            traces.append(
                torch.cat(
                    (arena.q.view(n, 72), arena.lane[own, :3], arena.lane[opp, :1]), 1
                ).clone()
            )
    arena.check()
    settle = torch.stack(stable).all(0)
    error = torch.stack(tracking).mean(0).sqrt()
    stats = arena.safety[own]
    lane = arena.lane[own]
    sat = stats[:, 3] / ((length + 50) * arena.substeps * 29)
    passed = (
        settle
        & (lane[:, 11] > 0.55)
        & (lane[:, 12] > 0.7)
        & (stats[:, 1] <= 1)
        & (stats[:, 2] < 0.02)
        & (sat < 0.05)
    )
    data = (
        torch.stack(
            (
                lane[:, 0],
                lane[:, 2],
                lane[:, 1],
                stats[:, 4],
                error,
                stats[:, 1],
                stats[:, 2],
                sat,
                lane[:, 11],
                lane[:, 12],
                settle,
                passed,
                arena.upright()[opp],
            ),
            1,
        )
        .cpu()
        .numpy()
    )
    if not np.isfinite(data).all() or bool((data[:, 0] > 1).any()):
        raise ValueError("Invalid scoring or tracking")
    if record:
        traces = torch.stack(traces).cpu().numpy()
        np.testing.assert_array_equal(traces[-1, :, 72], data[:, 0])
    rows = []
    for i, (seed, gap, guard, slot) in enumerate(trials):
        row = {"seed": seed, "gap_m": gap, "stance": guard, "side": slot}
        for k, x in zip(
            (
                "hit",
                "peak_n",
                "forward_ns",
                "contact_s",
                "rmse_rad",
                "speed_ratio",
                "limit_rad",
                "saturation",
                "min_height",
                "min_up",
                "settled",
                "passed",
                "opponent_upright",
            ),
            data[i],
            strict=True,
        ):
            row[k] = float(x)
        rows.append(row)
    summary = []
    for i, gain in enumerate(gains):
        subset = data[i * len(cases) : (i + 1) * len(cases)]
        summary.append(
            {
                "gain": gain,
                "n": len(subset),
                "hits": int(subset[:, 0].sum()),
                "passed": int(subset[:, 11].sum()),
                "mean_peak_n": float(subset[:, 1].mean()),
                "mean_forward_ns": float(subset[:, 2].mean()),
                "mean_rmse_rad": float(subset[:, 4].mean()),
                "max_speed_ratio": float(subset[:, 5].max()),
                "max_limit_rad": float(subset[:, 6].max()),
                "settled": int(subset[:, 10].sum()),
                "trials": rows[i * len(cases) : (i + 1) * len(cases)],
            }
        )
    return {
        "skill": actor.name,
        "mirror": actor.mirror,
        "iteration": actor.iteration,
        "sha256": actor.digest,
        "actor_max_error": actor.parity,
        "seconds": time.monotonic() - begin,
        "frames": length,
        "groups": summary,
    }, traces


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--actors", type=Path, default=STORE / "actors")
    parser.add_argument("--out", type=Path, default=STORE / "transfer")
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--seed", type=int, default=1734000000)
    parser.add_argument("--record", action="store_true")
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    cases = starts(args.repeats, args.seed)
    gains = [0.0, 0.35, 0.7, 1.0]
    with gpu():
        arena = Arena(len(cases) * len(gains))
        for name in SKILLS:
            actor = Specialist(args.actors / (name + ".npz"), arena.n, "cuda")
            if actor.name != name:
                raise ValueError("Wrong checkpoint")
            report, traces = compare(arena, actor, cases, gains, args.record)
            if args.record:
                np.savez_compressed(args.out / (name + ".npz"), samples=traces)
            atomic_json(args.out / (name + ".json"), report)
            print(
                name,
                [
                    (
                        x["gain"],
                        x["passed"],
                        x["hits"],
                        round(x["mean_peak_n"], 1),
                        round(x["mean_forward_ns"], 3),
                    )
                    for x in report["groups"]
                ],
                flush=True,
            )


if __name__ == "__main__":
    main()
