"""Physical admission for the independent G1 command set. Both seats, no pose playback."""

import argparse
import hashlib

import numpy as np
import torch

from fighter.specialists.train import atomic_json

from . import STORE
from .arena import gpu
from .repertoire import COMMANDS, DIRECTIONS, LIMB, PLANS, VERSION, Combat, arena


def grid(ids, repeats):
    trial = np.arange(len(ids) * repeats)
    action = np.repeat(ids, repeats)
    side = trial % 2
    slot = (trial % repeats) // 2
    gap = np.select(
        [
            action == 19,
            action == 27,
            (action >= 16) & (action < 19),
            (action >= 20) & (action < 32),
        ],
        [
            0.335 + 0.012 * (slot % 4),
            0.91 + 0.035 * (slot % 4),
            np.where(
                action == 18, 0.54 + 0.035 * (slot % 4), 0.515 + 0.019 * (slot % 4)
            ),
            0.49 + 0.025 * (slot % 4),
        ],
        default=1.5,
    )
    return action, side, gap, 529100 + trial % repeats


def heading(q):
    w, x, y, z = q[:, 3:7].unbind(1)
    return torch.atan2(2 * (w * z + x * y), 1 - 2 * (z * z + y * y))


def qualify(ids, repeats, out, *, candidates=None, travel=False, revised=False):
    if repeats < 2 or repeats % 2 or not ids or not all(0 <= i < 33 for i in ids):
        raise ValueError("Both seats required")
    action, side, gaps, seeds = grid(ids, repeats)
    a = arena(len(action), candidates, travel=travel, revised=revised)
    m = Combat(a)
    m.start(gaps, seeds)
    own = torch.as_tensor(2 * np.arange(len(action)) + side, device=m.device)
    cmd = torch.zeros_like(m.ids)
    cmd[own] = torch.as_tensor(action, device=m.device)
    initial = a.q.clone()
    duration = np.array(
        [sum(a.repertoire.lens[m.names.index(k)] for k in PLANS[i]) for i in action]
    )
    steps = int(duration.max()) + 65
    a.safety.zero_()
    stable = []
    records = []
    for tick in range(steps):
        if tick % 40 == 0 and (STORE / "STOP").exists():
            raise InterruptedError("Stopped by user")
        _, mask, _ = m.observe()
        if tick == 0:
            legal = mask[own, cmd[own]]
            print("masked", action[~legal.cpu().numpy()].tolist(), flush=True)
            cmd[own[~legal]] = 0
        m.advance(cmd, mask)
        cmd.zero_()
        if tick >= steps - 25:
            stable.append(
                (a.q[:, 2] > 0.68)
                & ((1 - 2 * a.q[:, 4:6].square().sum(1)) > 0.9781476)
                & (a.v[:, :2].norm(dim=1) < 0.35)
            )
        records.append(
            torch.cat(
                (
                    a.q.view(a.n, 72),
                    a.score.view(a.n, 6),
                    m.started.view(a.n, 2),
                    a.tracker.skill.view(a.n, 2),
                    a.lane[:, 2].view(a.n, 2),
                ),
                1,
            )
        )
    status = a.check()
    if m.errors.any() or m.queue.any():
        raise ValueError("Invalid command or unfinished sequence")
    tr = torch.stack(records).cpu().numpy()
    ok = (
        torch.stack(stable).all(0)
        & (a.lane[:, 11] > 0.55)
        & (a.lane[:, 12] > 0.7)
        & (a.safety[:, 1] <= 1)
        & (a.safety[:, 2] < 0.02)
        & (a.safety[:, 3] < steps * 10 * 29 * 0.05)
        & ~a.lost
    )
    xy = (a.q[own, :2] - initial[own, :2]) * (1 - 2 * (own % 2))[:, None]
    yaw = heading(a.q[own]) - heading(initial[own])
    displacement = torch.cat([xy, torch.atan2(yaw.sin(), yaw.cos())[:, None]], 1)
    groups = {}
    for i in ids:
        index = np.flatnonzero(action == i)
        actors = own[index]
        direction = a.q.new_tensor(DIRECTIONS[i] if i < 16 else (0, 0, 0))
        motion = displacement[index]
        starts = tr[:, index, 78 + side[index]]
        expected = np.zeros_like(starts)
        offset = 0
        component_hits = []
        points = tr[:, index, 72 + 3 * side[index]]
        for k in PLANS[i]:
            clip = m.names.index(k)
            expected[offset] = clip
            end = offset + a.repertoire.lens[clip]
            if k in LIMB:
                component_hits.append(int((points[end - 1] - points[offset]).sum()))
            offset = end
        complete = (starts == expected).all(0)
        valid = (
            ok[actors]
            & ok[actors ^ 1]
            & legal[index]
            & torch.as_tensor(complete, device=m.device)
        )
        valid &= ((direction == 0) | (motion * direction > 0.04)).all(1)
        hits = int(a.score[actors, 0].sum())
        point_attempts = sum(k in LIMB for k in PLANS[i])
        passed = int(valid.sum())
        group = {
            "id": i,
            "n": repeats,
            "passed": passed,
            "accepted": passed == repeats and (not point_attempts or hits > 0),
            "frames": int(duration[index[0]]),
            "attempts": repeats * point_attempts,
            "clean": hits,
            "component_hits": component_hits,
            "touches": int(a.lane[actors, 0].sum()),
            "impulse_ns": float(a.score[actors, 1].mean()),
            "mean_peak_n": float(a.lane[actors, 2].mean()),
            "speed_ratio": float(a.safety[actors, 1].max()),
            "limit_rad": float(a.safety[actors, 2].max()),
            "min_up": float(a.lane[actors, 12].min()),
            "defender_pass": int(ok[actors ^ 1].sum()),
            "xy_yaw": motion.mean(0).tolist(),
            "waist_range_rad": float(
                np.ptp(tr[:, index, 19 + 36 * side[index]], axis=0).mean()
            ),
        }
        groups[COMMANDS[i]] = group
        print(
            i,
            COMMANDS[i],
            passed,
            hits,
            round(group["impulse_ns"], 2),
            round(group["limit_rad"], 3),
            np.round(group["xy_yaw"], 2),
            flush=True,
        )
    out.parent.mkdir(exist_ok=True, parents=True)
    np.savez_compressed(
        out.with_suffix(".npz"),
        trace=tr,
        action=action,
        side=side,
        gaps=gaps,
        seeds=seeds,
    )
    atomic_json(
        out,
        {
            "schema": VERSION,
            **({"revised": True} if revised else {}),
            **({"target_margin": True} if travel else {}),
            "hz": 500,
            "trace_sha256": hashlib.sha256(
                out.with_suffix(".npz").read_bytes()
            ).hexdigest(),
            "motion_sha256": a.repertoire.digest,
            "adapters": a.punch_hashes,
            "groups": groups,
            **status,
        },
    )
    print("admitted", [r["id"] for r in groups.values() if r["accepted"]])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ids", type=int, nargs="+", default=list(range(33)))
    p.add_argument("--repeats", type=int, default=16)
    p.add_argument("--out", type=str)
    options = p.add_mutually_exclusive_group()
    options.add_argument("--target-margin", action="store_true")
    options.add_argument("--revised", action="store_true")
    args = p.parse_args()
    with gpu():
        name = args.out or (
            "uppercut_margin"
            if args.target_margin
            else "combat_revised"
            if args.revised
            else "combat_check"
        )
        qualify(
            args.ids,
            args.repeats,
            STORE / (name + ".json"),
            travel=args.target_margin,
            revised=args.revised,
        )
