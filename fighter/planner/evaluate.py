"""Frozen, paired development windows. No sampling or training on development seeds."""

import argparse
import hashlib
from pathlib import Path

import numpy as np
import torch

from fighter.specialists.train import atomic_json

from . import ACTIONS, CLIPS, STORE
from .arena import Arena, gpu
from .puffer5 import REVISION, Trainer
from .task import ATTACKS, TICKS, Match
from .train import permitted

CONTROLS = ("greedy", "kick", "left", "right")
RIVALS = ("approach", "kick", "left", "right")


def panel(n, seed=961037):
    if n % 32:
        raise ValueError("Panel requires a multiple of 32 arenas")
    group = np.arange(n) // 4
    rng = np.random.default_rng(seed)
    size = n // 32
    gaps = rng.uniform(0.55, 1.05, size)
    # Each group shares the same geometry, slot and AGILE delay draw.
    angles = rng.uniform(-0.15, 0.15, size)
    motor = rng.integers(10**6, 10**7, size)
    return (
        gaps[group // 8],
        motor[group // 8],
        angles[group // 8],
        group % 2,
        (group // 2) % 4,
    )


def weights(t, path):
    with np.load(path, allow_pickle=False) as data:
        if (
            str(data["revision"]) != REVISION
            or tuple(data["actions"]) != t.actions_registry
        ):
            raise ValueError("Incompatible checkpoint")
        state = t.state()
        state["weights"] = data["weights"]
        if not np.isfinite(state["weights"].view(np.float32)).all():
            raise ValueError("Invalid weights")
        t.restore(state, 0)


def summary(results):
    x = results[:, 0]
    points = results[:, 1] - results[:, 2]
    attempts = results[:, 6].sum()
    return {
        "n": len(x),
        "wins": int((x > 0).sum()),
        "losses": int((x < 0).sum()),
        "draws": int((x == 0).sum()),
        "mean_score_diff": float(points.mean()),
        "mean_points": float(results[:, 1].mean()),
        "mean_against": float(results[:, 2].mean()),
        "delivered_ns": float(results[:, 3].mean()),
        "received_ns": float(results[:, 4].mean()),
        "losses_by_fall_or_exit": int(results[:, 5].sum()),
        "attempts": int(attempts),
        "hits_per_attempt": float(results[:, 1].sum() / max(attempts, 1)),
        "mean_distance": float(results[:, 7].mean()),
        "movement_fraction": float(results[:, 8].mean()),
    }


def paired(rows):
    x = rows.reshape(-1, 4, rows.shape[-1])
    out = {}
    for i, label in enumerate(CONTROLS[1:], 1):
        diff = (x[:, 0, 0] - x[:, i, 0]) * 0.5
        margins = (x[:, 0, 1] - x[:, 0, 2]) - (x[:, i, 1] - x[:, i, 2])
        # Each seed supplies two sides and all four rivals. Resample whole seeds.
        clusters = diff.reshape(-1, 8).mean(1)
        idx = np.random.default_rng(5501).integers(
            len(clusters), size=(4000, len(clusters))
        )
        ci = np.quantile(clusters[idx].mean(1), [0.025, 0.975])
        out[label] = {
            "match_score_delta": float(diff.mean()),
            "points_delta": float(margins.mean()),
            "seed_clusters": len(clusters),
            "interval95": ci.tolist() if len(clusters) > 1 else None,
        }
    return out


def evaluate(t, a, checkpoint, ticks, output):
    n = a.n
    weights(t, checkpoint)
    m = Match(a, permitted())
    starts = panel(n)
    gaps, seeds, yaw, side, rival = starts
    m.start(gaps, seeds, yaw)

    def tensor(x):
        return torch.as_tensor(x, device=a.q.device)

    index = torch.arange(n, device=a.q.device)
    own = index * 2 + tensor(side)
    opp = own ^ 1
    control = index % 4
    rivals = tensor(rival)
    picks = tensor([0, *ATTACKS])
    assert tuple(ACTIONS[x] for x in ATTACKS) == (
        "right_front_kick",
        "left_jab",
        "right_jab",
    )
    commands = torch.zeros(ticks, n, device=a.q.device, dtype=torch.long)
    metrics = torch.zeros(n, 3, device=a.q.device)
    recording = []
    for step in range(ticks):
        obs, mask, script = m.observe()
        if t.row == t.horizon:
            t.row = 0
        _, logits = t.forward(
            t.row, obs[own], m.reward[own], m.terminal[own], mask[own].byte()
        )
        choose = torch.where(control == 0, logits.argmax(1), picks[control])
        other = torch.where(rivals == 0, script[opp], picks[rivals])
        script[own] = torch.where(mask[own, choose], choose, 0)
        script[opp] = torch.where(mask[opp, other], other, 0)
        live = ~a.done
        commands[step] = script[own]
        metrics[:, 0] += live
        metrics[:, 1] += live * (a.q[own, :2] - a.q[opp, :2]).norm(dim=1)
        m.advance(script, mask)
        metrics[:, 2] += live * (a.tracker.skill[own] >= 5) * a.tracker.busy()[own]
        recording.append(
            torch.cat((a.q[:2].flatten(), a.score[:2, 0], a.tracker.skill[:2])).clone()
        )
    a.check()
    if m.errors.any().item():
        raise RuntimeError("Bad observations or action")
    result = torch.where(
        a.lost.view(-1, 2).any(1),
        a.lost[opp].float() - a.lost[own].float(),
        (a.score[own, 0] - a.score[opp, 0]).sign(),
    )
    attempts = ((commands == 18) | (commands == 21) | (commands == 24)).sum(0)
    rows = (
        torch.stack(
            (
                result,
                a.score[own, 0],
                a.score[opp, 0],
                a.score[own, 1],
                a.score[opp, 1],
                a.lost[own],
                attempts,
                metrics[:, 1] / metrics[:, 0],
                metrics[:, 2] / metrics[:, 0],
            ),
            1,
        )
        .cpu()
        .numpy()
    )
    counts = commands[:, ::4].flatten().bincount(minlength=len(ACTIONS)).cpu().numpy()
    distribution = counts[1:] / max(1, counts[1:].sum())
    report = {
        "checkpoint": checkpoint.name,
        "sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
        "panel": "development_v1",
        "punch_adapters": a.punch_hashes,
        "ticks": ticks,
        "actions": counts.tolist(),
        "entropy": float(-np.dot(distribution, np.log(distribution.clip(1e-12)))),
        "controls": {k: summary(rows[i::4]) for i, k in enumerate(CONTROLS)},
        "by_rival": {
            k: summary(rows[::4][rival[::4] == i]) for i, k in enumerate(RIVALS)
        },
        "paired": paired(rows),
    }
    if a.range_step:
        report["footwork"] = "range_step_v1"
    output.mkdir(exist_ok=True, parents=True)
    label = output / checkpoint.stem
    np.savez(
        label.with_suffix(".npz"),
        rows=rows,
        gaps=gaps,
        seeds=seeds,
        yaw=yaw,
        side=side,
        rival=rival,
        actions=commands.cpu().numpy().astype(np.uint8),
    )
    arr = torch.stack(recording).cpu().numpy()
    if not np.array_equal(arr[-1, 72:74], rows[0, 1:3]):
        raise ValueError("Replay score mismatch")
    np.savez(
        output / (checkpoint.stem + "_replay.npz"),
        qpos=arr[:, :72],
        score=arr[:, 72:74].astype(int),
        active=np.array(CLIPS)[arr[:, 74:].astype(int)],
        fps=[50.0],
        robot_model="boxing_agile",
        label=f"Development opening / {checkpoint.stem}",
    )
    atomic_json(label.with_suffix(".json"), report)
    print(checkpoint.name, report["controls"], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoints", nargs="+", type=Path)
    parser.add_argument("--range-step", action="store_true")
    parser.add_argument("--punch", type=Path, action="append", default=[])
    parser.add_argument("--worlds", type=int, default=512)
    parser.add_argument("--ticks", type=int, default=512)
    parser.add_argument("--out", type=Path, default=STORE / "dev")
    args = parser.parse_args()
    if args.ticks < 1 or args.ticks > TICKS:
        raise ValueError("Invalid duration")
    with gpu():
        t = Trainer(args.worlds)
        a = Arena(args.worlds, punches=args.punch, range_step=args.range_step)
        for file in args.checkpoints:
            if (STORE / "STOP").exists():
                break
            evaluate(t, a, file, args.ticks, args.out)


if __name__ == "__main__":
    main()
