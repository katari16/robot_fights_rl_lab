"""Physical admission trials for guard to punch to guard, including the second hand."""

import argparse

import numpy as np
import torch

from fighter.specialists.train import atomic_json

from . import STORE
from .arena import Arena, gpu
from .boxing import COMBO, FITTED, MIRRORED, PUNCHES, VERSION, Boxing


def validate(out, mirror_right=False, fitted=False):
    n = 144
    a = Arena(
        n,
        punches=PUNCHES,
        range_step=True,
        boxing=True,
        mirror_right=mirror_right,
        fitted=fitted,
    )
    m = Boxing(a)
    case = np.arange(n)
    seeds = 7218000 + case // 6
    gaps = np.array([0.52, 0.565, 0.61])[case // 6 % 3]
    side = case % 2
    own = torch.as_tensor(2 * case + side, device="cuda")
    moves = torch.tensor([21, 24, COMBO], device="cuda")[
        torch.as_tensor(case // 2 % 3, device="cuda")
    ]
    m.start(gaps, seeds)
    print(
        "settle",
        a.check(),
        float(a.safety[:, 2].max()),
        float(a.safety[:, 1].max()),
        float(a.lane[:, 12].min()),
    )
    a.safety.zero_()
    stable = []
    attempts = torch.zeros((2, 2 * n), device="cuda")
    hits = torch.zeros_like(attempts)
    effort = torch.zeros_like(attempts)
    for t in range(165):
        obs, mask, _ = m.observe()
        actions = torch.zeros(2 * n, dtype=torch.long, device="cuda")
        if t == 0:
            print(
                "ranges",
                obs[own, 208].amin().item() * 2,
                obs[own, 208].amax().item() * 2,
                "rel",
                obs[own, :][:3, 206:209].tolist(),
                "valid",
                mask[own, moves].sum().item(),
            )
            actions[own] = moves
            if not mask[own, moves].all():
                raise RuntimeError("Start out of range")
        last = a.lane[:, 1].clone()
        m.advance(actions, mask)
        for hand, cmd in enumerate((21, 24)):
            attempts[hand] += m.started == cmd
            current = a.tracker.skill == (hand + 2)
            hits[hand] += m.delta * current
            effort[hand] += (a.lane[:, 1] - last) * current
        if t >= 140:
            stable.append(
                (a.q[:, 2] > 0.68)
                & ((1 - 2 * a.q[:, 4:6].square().sum(1)) > 0.9781476)
                & (a.v[:, :2].norm(dim=1) < 0.35)
            )
    safety = a.check()
    if m.errors.any() or m.pending.any():
        raise ValueError("Invalid command or unfinished combination")
    settled = torch.stack(stable).all(0)
    passed = (
        settled
        & (a.lane[:, 11] > 0.55)
        & (a.lane[:, 12] > 0.7)
        & (a.safety[:, 1] <= 1)
        & (a.safety[:, 2] < 0.02)
        & (a.safety[:, 3] < 165 * 10 * 29 * 0.05)
    )
    groups = {}
    for name, cmd in [("left", 21), ("right", 24), ("double", COMBO)]:
        idx = own[moves == cmd]
        groups[name] = {
            "n": len(idx),
            "passed": int(passed[idx].sum()),
            "settled": int(settled[idx].sum()),
            "attempts": attempts[:, idx].sum(1).tolist(),
            "hits": hits[:, idx].sum(1).tolist(),
            "impulse_ns": effort[:, idx].mean(1).tolist(),
            "mean_peak_n": float(a.lane[idx, 2].mean()),
            "max_speed_ratio": float(a.safety[idx, 1].max()),
            "max_limit_rad": float(a.safety[idx, 2].max()),
            "min_height": float(a.lane[idx, 11].min()),
            "min_up": float(a.lane[idx, 12].min()),
            "max_saturation": float(a.safety[idx, 3].max() / (165 * 10 * 29)),
            "defender_passed": int(passed[idx ^ 1].sum()),
        }
        print(name, groups[name])
    atomic_json(
        out,
        dict(
            version=FITTED if fitted else MIRRORED if mirror_right else VERSION,
            adapters=a.punch_hashes,
            groups=groups,
            **safety,
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--mirror-right", action="store_true")
    group.add_argument("--fitted", action="store_true")
    args = parser.parse_args()
    with gpu():
        name = "boxing_mirror.json" if args.mirror_right else "boxing_check.json"
        if args.fitted:
            name = "boxing_fitted.json"
        validate(STORE / name, args.mirror_right, args.fitted)
