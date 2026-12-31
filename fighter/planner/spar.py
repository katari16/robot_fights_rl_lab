"""Frozen shared-policy bouts and paired development comparisons in boxing rules."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from fighter.specialists.train import atomic_json

from . import ACTIONS, CLIPS, STORE
from .arena import gpu
from .boxing import CLEAN, COMBO, FITTED, TOUCH, VERSION, Boxing, checked_arena
from .evaluate import weights
from .puffer5 import Trainer

# 17 worlds per seed and seat. The first pair are same-checkpoint matches.
LINES = (("sample", "sample"), ("greedy", "greedy")) + tuple(
    (name, rival)
    for name in ("sample", "greedy", "left", "right", "double")
    for rival in ("left", "right", "double")
)
FIXED = {"left": 21, "right": 24, "double": COMBO}
TICKS = 600


def schedule(seeds=8):
    rng = np.random.default_rng(763419)
    gaps = rng.uniform(0.52, 0.84, seeds)
    yaw = rng.uniform(-0.15, 0.15, seeds)
    delays = rng.integers(10**6, 10**7, seeds)
    case = np.arange(seeds * 2 * len(LINES))
    group = case // (2 * len(LINES))
    return gaps[group], delays[group], yaw[group], case % 2, case // 2 % len(LINES)


def fixed(mask, target):
    """Repeat one punch type. Turn and approach if the opponent is out of range."""
    alt = torch.where(
        mask[:, 6], 6, torch.where(mask[:, 7], 7, torch.where(mask[:, 2], 2, 0))
    )
    return torch.where(mask.gather(1, target[:, None]).squeeze(1), target, alt)


def outcomes(points, lost):
    return np.where(
        lost.any(1),
        lost[:, 1].astype(int) - lost[:, 0].astype(int),
        np.sign(points[:, 0] - points[:, 1]),
    )


def summarize(index, stats):
    x = stats[index]
    result = x[:, 0]
    return {
        "bouts": len(x),
        "wins": int((result > 0).sum()),
        "losses": int((result < 0).sum()),
        "draws": int((result == 0).sum()),
        "match_score": float(0.5 + 0.5 * result.mean()),
        "points": [float(v) for v in x[:, 1:3].mean(0)],
        "attempts": [float(v) for v in x[:, 3:5].mean(0)],
        "impulse_ns": [float(v) for v in x[:, 5:7].mean(0)],
        "exits_or_falls": x[:, 7:9].sum(0).astype(int).tolist(),
        "both_repeat": int((x[:, 3:5].min(1) >= 2).sum()),
        "joint_excursion_over_tolerance": (x[:, 9:11] >= 0.02).sum(0).tolist(),
        "max_speed_ratio": float(x[:, 11:13].max()),
    }


def configuration(path):
    if path.with_name("config.json").exists():
        return json.loads(path.with_name("config.json").read_text())
    archive = json.loads(path.with_suffix(".json").read_text())
    if hashlib.sha256(path.read_bytes()).hexdigest() != archive["inference_sha256"]:
        raise ValueError("Unmatched inference export")
    with np.load(path, allow_pickle=False) as data:
        if (
            str(data["source_sha256"]) != archive["measurement"]["sha256"]
            or str(data["schema"]) != archive["configuration"]["schema"]
        ):
            raise ValueError("Unmatched source training run")
    return archive["configuration"]


def evaluate(t, a, path, out):
    config = configuration(path)
    if (
        config["schema"] not in (VERSION, FITTED)
        or config["punch_adapters"] != a.punch_hashes
        or config["opponent"] != "shared_self_play"
        or config["round_ticks"] != TICKS
        or config["footwork"] != "range_step_v1"
    ):
        raise ValueError("Incompatible boxing run")
    weights(t, path)
    referee = config.get("referee", TOUCH)
    if referee not in (TOUCH, CLEAN):
        raise ValueError("Unknown boxing referee")
    m = Boxing(a, TICKS, clean=referee == CLEAN)
    gaps, seeds, yaw, side, line = schedule()
    count = len(gaps)
    # PufferLib requires a power of two. Discard padding from every statistic.
    m.start(*(np.resize(x, a.n) for x in (gaps, seeds, yaw)))
    device = a.q.device
    roles = np.array(
        [[FIXED.get(k, -1 if k == "sample" else -2) for k in LINES[j]] for j in line]
    )
    roles[side == 1] = roles[side == 1, ::-1]
    controller = torch.as_tensor(np.resize(roles, (a.n, 2)).reshape(-1), device=device)
    attempts = torch.zeros_like(m.ids)
    mirrors = np.flatnonzero(line < 2)
    ids = torch.as_tensor(mirrors, device=device)
    trace = []
    decisions = []
    actual = []
    for tick in range(TICKS):
        if tick % 50 == 0 and (STORE / "STOP").exists():
            raise InterruptedError("Stopped by user")
        obs, mask, _ = m.observe()
        if t.row == t.horizon:
            t.row = 0
        sample, logits = t.forward(t.row, obs, m.reward, m.terminal, mask.byte())
        act = torch.where(
            controller == -1,
            sample,
            torch.where(
                controller == -2, logits.argmax(1), fixed(mask, controller.clamp_min(0))
            ),
        )
        live = ~a.done
        decisions.append(act[: count * 2].view(count, 2).clone())
        m.advance(act, mask)
        actual.append(m.started[: count * 2].view(count, 2).clone())
        attempts += (m.started == 21) | (m.started == 24)
        trace.append(
            torch.cat(
                (
                    a.q.view(a.n, 72)[ids],
                    a.score[:, 0].view(a.n, 2)[ids],
                    a.tracker.skill.view(a.n, 2)[ids],
                    a.score[:, 1].view(a.n, 2)[ids],
                    live[ids, None],
                ),
                1,
            )
        )
    a.check()
    if m.errors.any() or not a.done.all():
        raise ValueError("Illegal command or incomplete round")

    def pair(values):
        x = values.view(a.n, 2).cpu().numpy()[:count].copy()
        x[side == 1] = x[side == 1, ::-1]
        return x

    points = pair(a.score[:, 0])
    lost = pair(a.lost)
    result = outcomes(points, lost)
    stats = np.column_stack(
        (
            result,
            points,
            pair(attempts),
            pair(a.score[:, 1]),
            lost,
            pair(a.safety[:, 2]),
            pair(a.safety[:, 1]),
        )
    )
    decision = torch.stack(decisions).cpu().numpy().astype(np.uint8)
    started = torch.stack(actual).cpu().numpy().astype(np.uint8)
    replay = torch.stack(trace).cpu().numpy()
    if not np.isfinite(stats).all() or not np.isfinite(replay).all():
        raise ValueError("Nonfinite bout")
    out.mkdir(parents=True, exist_ok=True)
    label = out / path.stem
    np.savez_compressed(
        label.with_suffix(".npz"),
        stats=stats,
        decisions=decision,
        started=started,
        gaps=gaps,
        seeds=seeds,
        yaw=yaw,
        side=side,
        line=line,
    )
    report = {
        "checkpoint": path.name,
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "schema": config["schema"],
        "ticks": TICKS,
        "panel": "boxing_dev_v1",
        "referee": referee,
        "punch_adapters": config["punch_adapters"],
        "footwork": config["footwork"],
        "seed_groups": len(np.unique(seeds)),
        "lines": LINES,
        "mirrors": {},
        "controls": {},
        "examples": {},
        "actions": {},
        "paired": {},
    }
    for key in ("sample", "greedy", "left", "right", "double"):
        mask = np.array([LINES[j][0] == key and j >= 2 for j in line])
        report["controls"][key] = summarize(mask, stats)
        report["actions"][key] = np.bincount(
            decision[:, mask, side[mask]].flatten(), minlength=len(ACTIONS)
        ).tolist()
    for key in ("sample", "greedy"):

        def scores(name):
            chosen = np.array([LINES[j][0] == name and j >= 2 for j in line])
            return result[chosen].reshape(-1, 6).mean(1)

        report["paired"][key] = {}
        for rival in FIXED:
            diff = (scores(key) - scores(rival)) / 2
            idx = np.random.default_rng(5843).integers(
                len(diff), size=(10000, len(diff))
            )
            report["paired"][key][rival] = {
                "delta": float(diff.mean()),
                "interval95": np.quantile(diff[idx].mean(1), [0.025, 0.975]).tolist(),
            }
    for i, name in enumerate(("sample", "greedy")):
        mask = line == i
        report["mirrors"][name] = summarize(mask, stats)
        # One uninterrupted bout near the median number of legal hits. No cuts.
        ix = np.flatnonzero(mask)
        totals = points[ix].sum(1)
        world = int(ix[np.argmin(abs(totals - np.median(totals)))])
        arr = replay[:, np.flatnonzero(mirrors == world)[0]]
        arr = arr[arr[:, 78] == 1]
        target = points[world, :: (-1 if side[world] else 1)]
        np.testing.assert_array_equal(arr[-1, 72:74], target)
        np.testing.assert_array_equal(
            np.diff(arr[:, 72:74], axis=0).clip(min=0).sum(axis=0) + arr[0, 72:74],
            target,
        )
        shown = started[: len(arr), world]
        report["examples"][name] = {
            "world": world,
            "seed": int(seeds[world]),
            "score": target.astype(int).tolist(),
            "left": (shown == 21).sum(0).tolist(),
            "right": (shown == 24).sum(0).tolist(),
            "ticks": len(arr),
        }
        np.savez_compressed(
            out / (path.stem + "_" + name + ".npz"),
            qpos=arr[:, :72],
            score=arr[:, 72:74].astype(int),
            active=np.array(CLIPS)[arr[:, 74:76].astype(int)],
            impulse=arr[:, 76:78],
            starts=shown,
            fps=[50.0],
            robot_model="boxing_agile",
            label=f"Shared policy   /   {name}   /   update {int(path.stem[5:])}",
        )
    atomic_json(label.with_suffix(".json"), report)
    print(path, report["mirrors"], report["examples"], flush=True)
    print("against fixed", report["controls"], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoints", nargs="+", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    with gpu():
        configs = [configuration(path) for path in args.checkpoints]
        if len({c["schema"] for c in configs}) != 1:
            raise ValueError("Compare one boxing reference at a time")
        a = checked_arena(512, configs[0]["schema"])
        t = Trainer(2 * a.n)
        initial = t.state()
        for path in args.checkpoints:
            t.restore(initial, 0)
            evaluate(t, a, path, args.out)


if __name__ == "__main__":
    main()
