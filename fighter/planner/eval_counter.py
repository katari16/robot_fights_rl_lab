"""Evaluate the trained policy and ablations on paired openings and save real poses."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from .arena import gpu
from .build_referee import REVISION
from .referee import IMPACTS, ReferenceMatch
from .repertoire import LIMB, NAMES
from .tactics import IMPACT, REVISED, Counter, Frozen, duel, starts

CHECKPOINT = Path(__file__).resolve().parents[1] / "checkpoints/challenge/counter12.npz"
PARAMS = CHECKPOINT.with_suffix(".json")


def response(y, seat):
    """Count observable head withdrawal during a live attack, through recovery."""
    rival = 1 - seat
    onset = y[:, 90 + rival].astype(int)
    head = y[:, 105 + seat * 3 : 107 + seat * 3]
    pelvis = y[:, :72].reshape(-1, 2, 36)[:, :, :2]
    control = y[:, 101 + 2 * seat : 103 + 2 * seat]
    score = y[:, 72 + rival * 8]
    events = []
    for t in np.flatnonzero(onset):
        name = NAMES[onset[t]]
        if name not in IMPACTS:
            continue
        apex, _, release, _ = IMPACTS[name]
        # Include the entire scoring window and the remaining recovery phase.
        later = np.flatnonzero(onset[t + 1 :])
        end = t + int(later[0]) + 1 if len(later) else len(y)
        stop = min(t + apex + release, end)
        if t + apex + release >= len(y):
            continue
        axis = pelvis[t - 1, rival] - pelvis[t - 1, seat]
        gap = np.linalg.norm(axis)
        if gap > 0.74 or gap < 1e-6:
            continue
        axis = axis / gap
        delta = head[t + 3 : stop] - head[t - 1]
        if not len(delta):
            continue
        side = np.array([-axis[1], axis[0]])
        travel = np.maximum(-delta @ axis, abs(delta @ side))
        # A miss alone is insufficient. Require >=6 cm withdrawal or lateral
        # motion, sustained for three consecutive 50 Hz samples.
        moved = len(travel) >= 3 and np.any(
            np.convolve((travel >= 0.06).astype(int), np.ones(3), "valid") == 3
        )
        active = bool((np.linalg.norm(control[t:stop], axis=1) > 0.055).any())
        clean = (
            score[end - 1] == score[t - 1] and not y[t - 1 : end, 74 + 8 * seat].any()
        )
        events.append(
            {
                "t": int(t),
                "attack": name,
                "moved": bool(moved),
                "active": active,
                "avoided": bool(clean and moved),
                "miss": bool(clean),
                "travel_m": round(float(travel.max()), 4),
            }
        )
    return events


def describe(y, seat):
    t = int(np.argmax(y[:, 96])) if y[:, 96].any() else len(y) - 1
    y = y[: t + 1]
    row = y[-1]
    mine, other = 72 + seat * 8, 72 + (1 - seat) * 8
    clips = [NAMES[int(k)] for k in y[:, 90 + seat] if k and NAMES[int(k)] in LIMB]
    hits = int(row[mine + 3] + row[mine + 4])
    events = response(y, seat)
    return {
        "seat": seat,
        "ticks": t,
        "points": int(row[mine]),
        "against": int(row[other]),
        "margin": int(row[mine] - row[other]),
        "falls": int(row[mine + 1]),
        "attacks": len(clips),
        "kicks": sum(LIMB[k] >= 4 for k in clips),
        "hits": hits,
        "kick_hits": int(row[mine + 4]),
        "opponent_hits": int(row[other + 3] + row[other + 4]),
        "defenses": len(events),
        "dodges": sum(e["avoided"] for e in events),
        "active_dodges": sum(e["avoided"] and e["active"] for e in events),
        "limit_rad": round(float(row[98 + 2 * seat]), 6),
        "speed_ratio": round(float(row[97 + 2 * seat]), 6),
        "flagged": bool(row[98 + 2 * seat] >= 0.02 or row[97 + 2 * seat] > 1),
        "both_clear": bool(
            max(row[98], row[100]) < 0.02 and max(row[97], row[99]) <= 1
        ),
        "events": events,
    }


def summary(rows):
    margin = np.array([r["margin"] for r in rows])
    return dict(
        n=len(rows),
        wins=int((margin > 0).sum()),
        losses=int((margin < 0).sum()),
        draws=int((margin == 0).sum()),
        mean_margin=round(float(margin.mean()), 4),
        **{
            k: sum(r[k] for r in rows)
            for k in (
                "points",
                "against",
                "hits",
                "kick_hits",
                "opponent_hits",
                "attacks",
                "kicks",
                "falls",
                "dodges",
                "active_dodges",
                "defenses",
                "flagged",
                "both_clear",
            )
        },
    )


def compare(rows, control):
    rng = np.random.default_rng(43361)
    n = len(rows) // 2
    sample = rng.integers(0, n, (5000, n))
    result = {}
    for key in [
        "margin",
        "points",
        "against",
        "hits",
        "opponent_hits",
        "dodges",
        "attacks",
        "flagged",
        "match_score",
    ]:

        def value(r, key=key):
            return (
                float(r[key])
                if key != "match_score"
                else 0.5 + 0.5 * np.sign(r["margin"])
            )

        diff = (
            np.array([value(r) - value(c) for r, c in zip(rows, control, strict=True)])
            .reshape(n, 2)
            .mean(1)
        )
        result[key] = np.round(
            [diff.mean(), *np.quantile(diff[sample].mean(1), [0.025, 0.975])], 4
        ).tolist()
    return result


def weight_sha(path):
    with np.load(path, allow_pickle=False) as data:
        return hashlib.sha256(data["weights"]).hexdigest()


def evaluate(path, seed, pairs, checkpoint, params, steps, opponent, diagnostics=False):
    variants = {
        "impact": [0.0] * 12,
        "ppo": [0.0] * 12,
        "attack": params.copy(),
        "counter": params.copy(),
    }
    variants["attack"][5:7] = [0.0, 0.0]
    for key in ("impact", "ppo", "attack"):
        variants[key] = (
            variants[key][:12]
            + [0.0, 0.0, 0.0]
            + (params[15:] if key == "attack" else [0.0] * (len(params) - 15))
        )
    # Compare subsequent experiments to the frozen Counter 12 under the
    # very same openings, seat assignments and opponent.
    if len(params) > 15 and checkpoint.resolve() == CHECKPOINT.resolve():
        prior = json.loads(PARAMS.read_text())["params"]
        variants["prior"] = prior + [0.0] * (len(params) - len(prior))
    msize = pairs * 2
    n = msize * len(variants)
    match = ReferenceMatch(n, steps, diagnostics=diagnostics)
    own = torch.arange(n, device="cuda")
    own = 2 * own + own % 2
    cases = [np.tile(np.repeat(arr, 2), len(variants)) for arr in starts(pairs, seed)]
    match.start(*cases)
    baseline = Frozen(IMPACT, msize)
    policy = Counter(
        match, own, checkpoint, np.repeat(list(variants.values()), msize, axis=0)
    )

    def player(obs, mask):
        choice = policy(obs, mask)
        choice[:msize] = (
            baseline(obs[:msize]).masked_fill(~mask[:msize], -torch.inf).argmax(1)
        )
        return choice

    rival = {"impact": IMPACT, "revised": REVISED}[opponent]
    x = duel(match, own, player, Frozen(rival, n), steps, record=True)
    path.mkdir(exist_ok=False, parents=True)
    report = {
        "referee": REVISION,
        "seed": seed,
        "params": params,
        "pairs": pairs,
        "ticks": steps,
        "opponent": opponent,
        "physics": match.a.check(),
        "joint_events": match.a.joint_report(),
        "motion_sha256": match.a.repertoire.digest,
        "weights": {
            k: weight_sha(p)
            for k, p in [
                ("impact", IMPACT),
                ("counter", checkpoint),
                ("opponent", rival),
            ]
        },
        "starts": np.array(cases)[:, :msize].T.tolist(),
        "summary": {},
        "bouts": {},
        "paired": {},
    }
    for i, name in enumerate(variants):
        block = x[i * msize : (i + 1) * msize]
        rows = [describe(y, j % 2) for j, y in enumerate(block)]
        report["bouts"][name] = rows
        report["summary"][name] = summary(rows)
        print(name, report["summary"][name], flush=True)
        if name in ("counter", "attack", "impact", "prior"):
            np.savez_compressed(path / (name + ".npz"), trace=block)
    for name in variants:
        if name == "counter":
            continue
        report["paired"][name] = compare(
            report["bouts"]["counter"], report["bouts"][name]
        )
    (path / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print("Counter vs attack only", report["paired"]["attack"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--checkpoint", type=Path, default=CHECKPOINT)
    p.add_argument("--params", type=Path, default=PARAMS)
    p.add_argument("--seed", type=int, default=7340103)
    p.add_argument("--pairs", type=int, default=64)
    p.add_argument("--steps", type=int, default=600)
    p.add_argument("--diagnostics", action="store_true")
    p.add_argument("--opponent", choices=("impact", "revised"), default="impact")
    args = p.parse_args()
    with gpu():
        evaluate(
            args.output,
            args.seed,
            args.pairs,
            args.checkpoint,
            json.loads(args.params.read_text())["params"],
            args.steps,
            args.opponent,
            args.diagnostics,
        )
