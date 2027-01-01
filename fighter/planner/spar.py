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
from .repertoire import COMMANDS, LIMB, NAMES, Combat, checked_combat
from .repertoire import VERSION as COMBAT

# 17 worlds per seed and seat. The first pair are same-checkpoint matches.
LINES = (("sample", "sample"), ("greedy", "greedy")) + tuple(
    (name, rival)
    for name in ("sample", "greedy", "left", "right", "double")
    for rival in ("left", "right", "double")
)
FIXED = {"left": 21, "right": 24, "double": COMBO}
COMBAT_FIXED = {**FIXED, "kick": 18}
COMBAT_LINES = (
    LINES
    + tuple((name, "kick") for name in ("sample", "greedy", *FIXED))
    + tuple(("kick", rival) for rival in COMBAT_FIXED)
)
TICKS = 600


def schedule(seeds=8, lines=LINES):
    rng = np.random.default_rng(763419)
    gaps = rng.uniform(0.52, 0.84, seeds)
    yaw = rng.uniform(-0.15, 0.15, seeds)
    delays = rng.integers(10**6, 10**7, seeds)
    case = np.arange(seeds * 2 * len(lines))
    group = case // (2 * len(lines))
    return gaps[group], delays[group], yaw[group], case % 2, case // 2 % len(lines)


def fixed(mask, target):
    """Repeat one strike type. Turn and approach if the opponent is out of range."""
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
    combat = config["schema"] == COMBAT
    if (
        config["schema"] not in (VERSION, FITTED, COMBAT)
        or config["punch_adapters"] != a.punch_hashes
        or config["opponent"] != "shared_self_play"
        or config["round_ticks"] != TICKS
        or config["footwork"] != "range_step_v1"
    ):
        raise ValueError("Incompatible boxing run")
    if combat:
        if (
            config["motion_sha256"] != a.repertoire.digest
            or config["enabled"] != a.screened
            or config["referee"] != CLEAN
        ):
            raise ValueError("Incompatible combat run")
        t.actions_registry = COMMANDS
    weights(t, path)
    referee = config.get("referee", TOUCH)
    if referee not in (TOUCH, CLEAN):
        raise ValueError("Unknown boxing referee")
    m = (
        Combat(a, TICKS, a.screened)
        if combat
        else Boxing(a, TICKS, clean=referee == CLEAN)
    )
    if combat:
        # Keep the actual clip in the log. This second code is a strike counter by limb.
        roles_by_clip = torch.tensor(
            [
                COMMANDS.index(k)
                if LIMB.get(k, 0) >= 4
                else {2: 21, 3: 24}.get(LIMB.get(k), 0)
                for k in NAMES
            ],
            device=m.device,
        )
    lines = COMBAT_LINES if combat else LINES
    opponents = COMBAT_FIXED if combat else FIXED
    gaps, seeds, yaw, side, line = schedule(lines=lines)
    count = len(gaps)
    # PufferLib requires a power of two. Discard padding from every statistic.
    m.start(*(np.resize(x, a.n) for x in (gaps, seeds, yaw)))
    device = a.q.device
    roles = np.array(
        [
            [opponents.get(k, -1 if k == "sample" else -2) for k in lines[j]]
            for j in line
        ]
    )
    roles[side == 1] = roles[side == 1, ::-1]
    controller = torch.as_tensor(np.resize(roles, (a.n, 2)).reshape(-1), device=device)
    attempts = torch.zeros_like(m.ids)
    mirrors = np.flatnonzero(line < 2)
    ids = torch.as_tensor(mirrors, device=device)
    trace = []
    decisions = []
    actual = []
    pieces = []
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
        if combat:
            pieces.append(m.started[: count * 2].view(count, 2).clone())
            strikes = roles_by_clip[m.started]
            attempts += strikes != 0
        else:
            strikes = m.started
            attempts += (m.started == 21) | (m.started == 24)
        actual.append(strikes[: count * 2].view(count, 2).clone())
        trace.append(
            torch.cat(
                (
                    a.q.view(a.n, 72)[ids],
                    a.score[:, 0].view(a.n, 2)[ids],
                    a.tracker.skill.view(a.n, 2)[ids],
                    a.score[:, 1].view(a.n, 2)[ids],
                    live[ids, None],
                    a.safety[:, 2].view(a.n, 2)[ids],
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
    if combat:
        clips = torch.stack(pieces).cpu().numpy().astype(np.uint8)
    if not np.isfinite(stats).all() or not np.isfinite(replay).all():
        raise ValueError("Nonfinite bout")
    out.mkdir(parents=True, exist_ok=True)
    label = out / path.stem
    np.savez_compressed(
        label.with_suffix(".npz"),
        stats=stats,
        decisions=decision,
        started=started,
        **({"clip_starts": clips, "clip_names": NAMES} if combat else {}),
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
        "panel": "combat_dev_v2" if combat else "boxing_dev_v1",
        **(
            {"motion_sha256": a.repertoire.digest, "commands": COMMANDS}
            if combat
            else {}
        ),
        "referee": referee,
        "punch_adapters": config["punch_adapters"],
        "footwork": config["footwork"],
        "seed_groups": len(np.unique(seeds)),
        "lines": lines,
        "mirrors": {},
        "controls": {},
        "examples": {},
        "actions": {},
        "paired": {},
    }
    if combat:
        # Keep the original solver history. Re-running a subset of worlds can
        # change contacts, so attach the first crossing to the live clips.
        bounds = a.bounds.cpu().numpy()
        report["excursions"] = []
        for i, world in enumerate(mirrors):
            arr = replay[:, i]
            for seat in range(2):
                crosses = np.flatnonzero(
                    (arr[:, 78] == 1) & (arr[:, 79 + seat] >= 0.02)
                )
                if not len(crosses):
                    continue
                tick = int(crosses[0])
                row = arr[tick]
                q = row[36 * seat + 7 : 36 * seat + 36]
                err = np.maximum(bounds[:, 0] - q, q - bounds[:, 1])
                j = int(err.argmax())
                report["excursions"].append(
                    {
                        "mode": lines[line[world]][0],
                        "world": int(world),
                        "seat": seat,
                        "tick": tick,
                        "active": NAMES[int(row[74 + seat])],
                        "opponent": NAMES[int(row[75 - seat])],
                        "max_rad": float(row[79 + seat]),
                        "frame_max_rad": float(err[j]),
                        "frame_joint": a.model.joint(
                            a.model.actuator_trnid[j, 0]
                        ).name.split("/")[-1]
                        if err[j] > 0
                        else None,
                    }
                )
    for key in ("sample", "greedy", *opponents):
        mask = np.array([lines[j][0] == key and j >= 2 for j in line])
        report["controls"][key] = summarize(mask, stats)
        if combat:
            report.setdefault("by_opponent", {})[key] = {
                rival: summarize(
                    mask & np.array([lines[j][1] == rival for j in line]), stats
                )
                for rival in opponents
            }
        report["actions"][key] = np.bincount(
            decision[:, mask, side[mask]].flatten(), minlength=len(ACTIONS)
        ).tolist()
    for key in ("sample", "greedy"):

        def scores(name):
            chosen = np.array([lines[j][0] == name and j >= 2 for j in line])
            return result[chosen].reshape(-1, 2 * len(opponents)).mean(1)

        report["paired"][key] = {}
        for rival in opponents:
            diff = (scores(key) - scores(rival)) / 2
            idx = np.random.default_rng(5843).integers(
                len(diff), size=(10000, len(diff))
            )
            report["paired"][key][rival] = {
                "delta": float(diff.mean()),
                "interval95": np.quantile(diff[idx].mean(1), [0.025, 0.975]).tolist(),
            }
    for name in ("sample", "greedy", "mixed") if combat else ("sample", "greedy"):
        mask = line == int(name == "greedy")
        if name != "mixed":
            report["mirrors"][name] = summarize(mask, stats)
        # One uninterrupted bout near the median number of legal hits. No cuts.
        ix = np.flatnonzero(mask)
        totals = points[ix].sum(1)
        world = int(ix[np.argmin(abs(totals - np.median(totals)))])
        if combat:
            kick = np.isin(started[:, ix], (16, 17, 18, 19))
            hook = np.isin(
                clips[:, ix],
                [NAMES.index(k) for k in ("left_hook", "right_hook", "left_body_hook")],
            )
            if name == "mixed":
                # A variety example in addition to the predeclared median replay.
                kinds = kick.any((0, 2)).astype(int) + hook.any((0, 2))
                pick = np.lexsort((totals, points[ix].min(1), kinds, ~lost[ix].any(1)))[
                    -1
                ]
                world = int(ix[pick])
            else:
                report["mirrors"][name].update(
                    leg_starts=int(kick.sum()), hook_starts=int(hook.sum())
                )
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
            **(
                {"legs": np.isin(shown, (16, 17, 18, 19)).sum(0).tolist()}
                if combat
                else {}
            ),
        }
        np.savez_compressed(
            out / (path.stem + "_" + name + ".npz"),
            qpos=arr[:, :72],
            score=arr[:, 72:74].astype(int),
            active=np.array(NAMES if combat else CLIPS)[arr[:, 74:76].astype(int)],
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
        if configs[0]["schema"] == COMBAT:
            versions = {c.get("revised", False) for c in configs}
            trials = {c.get("skill_trial") for c in configs}
            if len(versions) != 1 or len(trials) != 1:
                raise ValueError("Compare one motion set at a time")
            a, enabled = checked_combat(
                512,
                revised=versions.pop(),
                trial=trials.pop(),
                expected_digest=configs[0]["motion_sha256"],
            )
            a.screened = enabled
        else:
            a = checked_arena(512, configs[0]["schema"])
        t = Trainer(2 * a.n)
        initial = t.state()
        for path in args.checkpoints:
            t.restore(initial, 0)
            evaluate(t, a, path, args.out)


if __name__ == "__main__":
    main()
