"""Matched uppercuts under an incoming strike, independent of the planner reward."""

import argparse

import numpy as np
import torch

from fighter.specialists.mirror import reflect
from fighter.specialists.train import atomic_json

from . import STORE
from .arena import gpu
from .repertoire import Combat, arena, clips, compact_uppercut, pack


def variants():
    raw = clips()
    base = pack(raw["hold"])[0].copy()
    base[22:] = pack(raw["guard"])[55, 22:]
    base[[22, 29]] = 0.02
    base[[23, 30]] = 0.25, -0.25
    base[[25, 32]] = -0.15
    options = {}
    for i, (roll, pitch, elbow, wrist, frames) in enumerate(
        (
            (0.24, 0, 0.0, 0, 42),
            (-0.17, 0, 0.0, 0, 42),
            (0.1, 0.18, -0.21, 0, 42),
            (0.22, -0.13, -0.25, -0.35, 39),
            (0.25, -0.18, 0.12, -0.22, 38),
            (0.06, -0.22, -0.12, -0.48, 38),
            (0.12, -0.04, -0.29, -0.48, 43),
            (0.06, 0.0, -0.35, -0.38, 38),
            (0.0, -0.04, -0.1, -0.28, 34),
            (0.12, -0.04, -0.17, -0.2, 32),
            (0.1, 0.12, -0.21, -0.29, 36),
        )
    ):
        q = compact_uppercut(base, (roll, pitch, elbow, wrist, frames))
        options[f"left_uppercut@{i}"] = q
        options[f"right_uppercut@{i}"] = reflect(q)
    return options


def panel(mode):
    test = mode != "margin"
    motions = variants() if test else {}
    names = (
        ["base", *(str(i) for i in range(len(motions) // 2))]
        if test
        else ["base", "margin"]
    )
    if mode.startswith("confirm"):
        names = ["base", mode.removeprefix("confirm_")]
    groups = 6 if mode == "search" else 32
    a = arena(groups * 16 * len(names), motions, travel=not test)
    m = Combat(a)
    case = np.arange(a.n)
    block = case // len(names)
    label = case % len(names)
    guided = label == 1
    if not test:
        a.repertoire.guidance_enabled.copy_(
            torch.as_tensor(guided.repeat(2), device=m.device)
        )
    rng = np.random.default_rng(
        77403 if not test else (98412 if mode == "search" else 81733)
    )
    u = block // 16
    gap = rng.uniform(0.49, 0.6, groups)[u]
    yaw = rng.uniform(-0.1, 0.1, groups)[u]
    seeds = rng.integers(10**6, 10**7, groups)[u]
    m.start(gap, seeds, yaw)
    side = block % 2
    own = torch.as_tensor(2 * case + side, device=m.device)
    other = own ^ 1
    hand = block // 2 % 2
    rival = block // 4 % 4
    rivals = ["left_punch", "right_punch", "left_hook", "right_hook"]
    clip = torch.zeros_like(m.ids)
    idx = np.array(
        [
            m.names.index(
                "left_uppercut" if k in ("base", "margin") else "left_uppercut@" + k
            )
            for k in names
        ]
    )
    clip[own] = torch.as_tensor(idx[label] + hand, device=m.device)
    clip[other] = torch.as_tensor(
        np.array([m.names.index(k) for k in rivals])[rival], device=m.device
    )
    a.safety.zero_()
    stable = torch.ones_like(m.errors)
    wrist = 20 + 7 * torch.as_tensor(hand, device=m.device)
    angle_err = torch.zeros(a.n, device=m.device)
    for tick in range(115):
        if tick % 40 == 0 and (STORE / "STOP").exists():
            raise InterruptedError()
        m.execute(clip, clip != 0)
        clip.zero_()
        q = a.q[own, 7 + wrist]
        angle_err = torch.maximum(
            angle_err, torch.maximum(q - a.bounds[wrist, 1], a.bounds[wrist, 0] - q)
        )
        if tick >= 90:
            stable &= (
                (a.q[:, 2] > 0.68)
                & (1 - 2 * a.q[:, 4:6].square().sum(1) > 0.9781476)
                & (a.v[:, :2].norm(dim=1) < 0.35)
            )
    a.check()
    v = (
        torch.stack(
            (
                a.score[own, 0],
                a.score[own, 1],
                a.safety[own, 2],
                angle_err,
                stable[own] & stable[other] & ~a.lost[own] & ~a.lost[other],
                a.safety[own, 1],
            ),
            1,
        )
        .cpu()
        .numpy()
    )
    result = {"motion_sha256": a.repertoire.digest, "opponents": rivals, "groups": {}}
    for index, key in enumerate(names):
        mask = label == index
        hit, impulse, limit, wr, recover, speed = v[mask].T
        result["groups"][key] = {
            "n": len(hit),
            "clean": int(hit.sum()),
            "mean_ns": float(impulse.mean()),
            "joint_flags": int((limit >= 0.02).sum()),
            "wrist_flags_50hz": int((wr >= 0.02).sum()),
            "stable_both": int(recover.sum()),
            "max_speed_ratio": float(speed.max()),
            "worst_rad": float(limit.max()),
        }
    print(result, flush=True)
    stem = "uppercut_duel" if not test else "uppercut_" + mode
    atomic_json(STORE / (stem + ".json"), result)
    np.savez_compressed(
        STORE / (stem + ".npz"),
        metrics=v,
        side=side,
        **({"variant": label} if test else {"guided": guided}),
        gap=gap,
        yaw=yaw,
        seeds=seeds,
        hand=hand,
        rival=rival,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--mode",
        choices=["margin", "search", *(f"confirm_{i}" for i in range(11))],
        default="margin",
    )
    with gpu():
        panel(p.parse_args().mode)
