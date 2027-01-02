"""Matched physical search over independent reference motions. No motor changes."""

import argparse

import numpy as np
import torch

from fighter.specialists.mirror import reflect
from fighter.specialists.train import atomic_json

from . import STORE
from .arena import gpu
from .repertoire import Combat, arena, clips, leg, pack, smooth, swing


def candidates(mode, count, seed, refine=False):
    rng = np.random.default_rng(seed)
    raw = clips()
    base = pack(raw["hold"])[0].copy()
    guard = pack(raw["guard"])[55, 22:].copy()
    guard[[0, 7]] = 0.02
    guard[[1, 8]] = (0.25, -0.25)
    guard[[3, 10]] = -0.15
    base[22:] = guard
    motions = {}
    params = {}
    if mode == "plant":
        from .repertoire import references, supported_kick

        original = references(guard)["left_side_kick"]
        for i in range(count):
            values = rng.uniform(
                [-0.12, -0.15, -0.14, -0.12, -0.09, 0.92],
                [0.12, 0.15, 0.14, 0.12, 0.09, 1.08],
            ).round(4)
            q = supported_kick(original, values)
            name = f"left_side_kick@{i}"
            motions[name] = q
            params[name] = values.tolist()
        params["left_side_kick"] = []
    elif mode == "entry":
        from .repertoire import HOOKS, rush

        values = HOOKS["left_hook"]
        hook = swing(base, values[:-1], frames=values[-1])
        for offset in range(14, 42, 3):
            for frames in (76, 86, 96):
                if offset + len(hook) > frames:
                    continue
                name = f"rush@{offset}_{frames}"
                params[name] = [offset, frames]
                motions[name] = rush(pack(raw["step_forward"]), hook, offset, frames)
    elif mode == "side":
        source = pack(raw["right_kick"])
        for i in range(count):
            values = (
                rng.uniform(
                    [0.22, 0.34, -0.18, -0.34, -0.2, 1.08],
                    [0.39, 0.62, -0.06, -0.13, 0.07, 1.32],
                )
                .round(3)
                .tolist()
            )
            values.append(int(rng.integers(13, 25)))
            q = leg(source, "side", values)
            fade = smooth(np.minimum(np.arange(len(q)), np.arange(len(q))[::-1]) / 12)
            q[:, 22:] = guard + fade[:, None] * (q[:, 22:] - guard)
            name = f"left_side_kick@{i}"
            motions[name] = reflect(q)
            params[name] = values
    elif mode in ("hooks", "right"):
        for i in range(count):
            values = (
                rng.uniform(
                    [0.22, 0.47, 0.54, 0.12, -1.62, -0.54, 0.56, 0.035],
                    [0.59, 0.94, 1.4, 0.70, -0.82, 0.38, 1.18, 0.23],
                )
                .round(3)
                .tolist()
            )
            frames = int(rng.integers(30, 40))
            for k in (
                ("right_hook",) if mode == "right" else ("left_hook", "right_hook")
            ):
                if refine:
                    if k == "left_hook":
                        values = (
                            rng.uniform(
                                [0.28, 0.75, 1.05, 0.08, -1.57, -0.25, 0.62, 0.03],
                                [0.61, 1.12, 1.43, 0.57, -1.09, 0.25, 1.08, 0.22],
                            )
                            .round(3)
                            .tolist()
                        )
                    else:
                        values = (
                            rng.uniform(
                                [0.2, 0.56, 0.45, 0.16, -1.61, -0.94, 0.5, 0.04],
                                [0.64, 1.08, 1.23, 0.86, -0.83, -0.23, 1.04, 0.28],
                            )
                            .round(3)
                            .tolist()
                        )
                    frames = int(rng.integers(30, 40))
                q = swing(base, values, frames=frames)
                ref = q if k == "left_hook" else reflect(q)
                name = f"{k}@{i}"
                motions[name] = ref
                params[name] = [*values, frames]
        params.update(left_punch=[], right_punch=[])
    else:
        source = pack(raw["right_kick"])
        for i in range(count):
            for kind, lo, hi in (
                (
                    "front",
                    [-0.21, -0.39, -0.29, -0.48, -0.31, 1.07],
                    [0.28, 0.25, 0.04, -0.05, 0.14, 1.48],
                ),
                (
                    "side",
                    [0.24, 0.32, -0.22, -0.42, -0.3, 1.06],
                    [0.47, 0.67, 0.0, 0.08, 0.08, 1.4],
                ),
                (
                    "knee",
                    [-0.09, -0.22, -2.07, 2.04, -0.1, 1.04],
                    [0.15, 0.13, -1.84, 2.43, 0.2, 1.38],
                ),
            ):
                if refine:
                    lo, hi = {
                        "front": (
                            [-0.21, -0.19, -0.24, -0.42, -0.22, 1.19],
                            [0.04, 0.16, -0.05, -0.08, 0.04, 1.46],
                        ),
                        "side": (
                            [0.24, 0.32, -0.24, -0.39, -0.23, 1.19],
                            [0.42, 0.68, -0.08, -0.14, -0.07, 1.43],
                        ),
                        "knee": (
                            [-0.05, -0.19, -2.14, 2, -0.05, 1.15],
                            [0.14, 0.18, -1.89, 2.38, 0.13, 1.43],
                        ),
                    }[kind]
                if mode == "support":
                    lo, hi = {
                        "front": (
                            [-0.23, -0.19, -0.22, -0.41, -0.26, 1.22],
                            [-0.08, 0.04, -0.07, -0.12, -0.03, 1.42],
                        ),
                        "side": (
                            [0.20, 0.31, -0.2, -0.37, -0.24, 1.02],
                            [0.37, 0.67, -0.05, -0.10, 0.05, 1.38],
                        ),
                        "knee": (
                            [0.04, -0.12, -2.085, 2.01, -0.11, 1.02],
                            [0.14, 0.18, -1.89, 2.34, 0.1, 1.31],
                        ),
                    }[kind]
                values = rng.uniform(lo, hi).round(3).tolist()
                if mode == "support":
                    values.append(int(rng.integers(10, 26)))
                q = leg(source, kind, values)
                fade = smooth(
                    np.minimum(np.arange(len(q)), np.arange(len(q))[::-1]) / 12
                )
                q[:, 22:] = guard + fade[:, None] * (q[:, 22:] - guard)
                for k, ref in (("right", q), ("left", reflect(q))):
                    if (
                        (refine and k == "right" and kind == "side")
                        or (k == "left" and kind == "knee")
                        or (k == "right" and kind == "front")
                    ):
                        continue
                    name = f"{k}_{kind}" + ("_kick" if kind != "knee" else "") + f"@{i}"
                    motions[name] = ref
                    params[name] = values
    return motions, params


def evaluate(mode, names, trials, seed, motions=None, independent=False):
    if trials % 2 or trials < 2:
        raise ValueError("Both seats required")
    n = trials * len(names)
    a = arena(n, motions)
    m = Combat(a)
    k = np.arange(n) % trials
    x = k // 2 % 4
    gap = (
        0.49 + 0.025 * x
        if mode in ("hooks", "right")
        else np.where(
            np.repeat([name.startswith("right_knee") for name in names], trials),
            0.335 + 0.012 * x,
            0.54 + 0.035 * x,
        )
    )
    yaw = (
        np.zeros(n)
        if mode in ("legs", "support") or trials <= 8
        else np.where(k < 8, 0, np.where(k % 4 < 2, 0.055, -0.055))
    )
    if mode in ("entry", "side", "plant"):
        from .combat_check import grid

        gap = grid([27 if mode == "entry" else 16] * len(names), trials)[2]
        yaw = np.zeros(n)
    if independent:
        rng = np.random.default_rng(seed)
        gap = rng.uniform(0.49, 0.62, trials // 2)[k // 2]
        yaw = rng.uniform(-0.12, 0.12, trials // 2)[k // 2]
    m.start(gap, seed + k, yaw)
    own = torch.as_tensor(2 * np.arange(n) + k % 2, device=m.device)
    choice = torch.zeros_like(m.ids)
    choice[own] = torch.as_tensor(
        np.repeat([m.names.index(name) for name in names], trials), device=m.device
    )
    steps = max(a.repertoire.lens[m.names.index(name)] for name in names) + 65
    a.safety.zero_()
    stable = torch.ones_like(m.errors)
    waist = []
    for tick in range(steps):
        if tick % 40 == 0 and (STORE / "STOP").exists():
            raise InterruptedError()
        m.execute(choice, choice != 0)
        choice.zero_()
        waist.append(a.q[own, 19])
        if tick >= steps - 25:
            stable &= (
                (a.q[:, 2] > 0.68)
                & ((1 - 2 * a.q[:, 4:6].square().sum(1)) > 0.9781476)
                & (a.v[:, :2].norm(dim=1) < 0.35)
            )
    a.check()
    ok = (
        stable
        & (a.lane[:, 11] > 0.55)
        & (a.lane[:, 12] > 0.7)
        & (a.safety[:, 1] <= 1)
        & (a.safety[:, 2] < 0.02)
        & (a.safety[:, 3] < steps * 10 * 29 * 0.05)
        & ~a.lost
    )
    w = torch.stack(waist)
    results = torch.stack(
        (
            a.score[own, 0],
            a.score[own, 1],
            a.lane[own, 2],
            w.amax(0) - w.amin(0),
            ok[own] & ok[own ^ 1],
            a.safety[own, 2],
            a.safety[own, 1],
        ),
        1,
    )
    return results.cpu().numpy().reshape(len(names), trials, -1)


def compare(trials, seed):
    names = ["left_punch", "left_hook", "right_punch", "right_hook"]
    results = evaluate("hooks", names, trials, seed, independent=True)
    rng = np.random.default_rng(5914)
    draws = rng.integers(0, trials // 2, size=(10000, trials // 2))
    report = {"seed": seed, "trials_per_motion": trials, "groups": {}}
    for name, r in zip(names, results, strict=True):
        report["groups"][name] = {
            "hits": int(r[:, 0].sum()),
            "impulse_ns": float(r[:, 1].mean()),
            "mean_peak_n": float(r[:, 2].mean()),
            "waist_rad": float(r[:, 3].mean()),
            "passed": int(r[:, 4].sum()),
            "speed_ratio": float(r[:, 6].max()),
            "limit_rad": float(r[:, 5].max()),
        }
    for j, key in ((0, "left"), (2, "right"), (None, "both")):
        d = results[1::2, :, 1] - results[::2, :, 1]
        delta = (d.mean(0) if j is None else d[j // 2]).reshape(-1, 2).mean(1)
        report[key] = {
            "delta_ns": float(delta.mean()),
            "interval95": np.quantile(delta[draws].mean(1), [0.025, 0.975]).tolist(),
        }
    atomic_json(STORE / "paired_hooks.json", report)
    np.savez_compressed(STORE / "paired_hooks.npz", names=names, results=results)
    print(report)


def search(args):
    if args.mode == "compare":
        return compare(args.trials, args.seed)
    motions, params = candidates(args.mode, args.count, args.seed, args.refine)
    names = list(params)
    results = evaluate(
        args.mode, names, args.trials, 529100, motions, independent=args.mode == "right"
    )
    rows = []
    for name, r in zip(names, results, strict=True):
        hits, impulse, peak, waist, ok, limit, speed = r.T
        rows.append(
            {
                "name": name,
                "parameters": params[name],
                "passed": int(ok.sum()),
                "n": len(r),
                "hits": int(hits.sum()),
                "impulse": float(impulse.mean()),
                "peak": float(peak.mean()),
                "waist": float(waist.mean()),
                "limit": float(limit.max()),
                "speed": float(speed.max()),
                "values": impulse.tolist(),
            }
        )
    atomic_json(STORE / (args.out + ".json"), rows)
    for k in sorted({name.split("@")[0] for name in names}):
        rows_k = [r for r in rows if r["name"].split("@")[0] == k]
        top = sorted(
            rows_k,
            key=lambda r: (r["passed"], r["impulse"] + 0.15 * r["hits"]),
            reverse=True,
        )
        for r in top[:4]:
            print(
                r["name"],
                r["passed"],
                r["hits"],
                *[round(r[k], 3) for k in ("impulse", "waist", "limit")],
                r["parameters"],
                flush=True,
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--mode",
        choices=(
            "plant",
            "entry",
            "side",
            "legs",
            "support",
            "hooks",
            "right",
            "compare",
        ),
        required=True,
    )
    p.add_argument("--count", type=int, default=16)
    p.add_argument("--trials", type=int, default=8)
    p.add_argument("--seed", type=int, default=917)
    p.add_argument("--refine", action="store_true")
    p.add_argument("--out", default="motion_search")
    with gpu():
        search(p.parse_args())
