"""Audit physical movement, facing and follow-up strikes from saved fight poses."""

import argparse
import json
from pathlib import Path

import numpy as np


def geometry(x, seat):
    pose = x[:, :72].reshape(-1, 2, 36)
    xy = pose[:, seat, :2]
    delta = pose[:, 1 - seat, :2] - xy
    gap = np.linalg.norm(delta, axis=1)
    w, a, b, c = pose[:, seat, 3:7].T
    heading = np.arctan2(2 * (a * b + w * c), 1 - 2 * (b * b + c * c))
    angle = np.arctan2(delta[:, 1], delta[:, 0]) - heading
    error = np.degrees(np.abs(np.arctan2(np.sin(angle), np.cos(angle))))
    return xy, delta, gap, error


def measure(trace, row):
    seat = row["seat"]
    x = trace[: row["ticks"] + 1]
    xy, delta, gap, error = geometry(x, seat)
    action = x[:, 88 + seat].astype(int)
    starts = np.flatnonzero(action)
    attacks = np.flatnonzero((action >= 16) & (action < 32))
    exits = np.flatnonzero(np.isin(action, (3, 10, 11)))
    score = x[:, 72 + 8 * seat]
    against = x[:, 80 - 8 * seat]
    if score[-1] != row["points"] or against[-1] != row["against"]:
        raise ValueError("Trace scores disagree with report")
    events = []
    for t in exits:
        before = t - 1
        future = starts[starts > t]
        end = future[0] - 1 if len(future) else len(x) - 1
        axis = delta[before] / max(gap[before], 1e-6)
        displacement = float((xy[before] - xy[end]) @ axis)
        gain = float(gap[end] - gap[before])
        # Credit a return only once, to the last retreat before the strike.
        more_exits = exits[exits > t]
        limit = more_exits[0] if len(more_exits) else len(x)
        follow = attacks[(attacks > t) & (attacks < limit)]
        next_attack = int(follow[0]) if len(follow) else None
        hit = False
        if next_attack is not None:
            later = starts[starts > next_attack]
            stop = later[0] - 1 if len(later) else len(x) - 1
            hit = bool(score[stop] > score[next_attack - 1])
        events.append(
            dict(
                tick=int(t),
                backward_m=round(displacement, 4),
                gap_change_m=round(gain, 4),
                exit_angle_deg=round(float(error[end]), 2),
                next_attack=next_attack,
                scored=hit,
                clean=bool(against[end] == against[before]),
                opened=displacement >= 0.05 and gain >= 0.05,
            )
        )
    return dict(
        exits=events,
        facing_ticks=int((error[1:] < 30).sum()),
        total_ticks=len(x) - 1,
        attack_commands=len(attacks),
        aligned_attacks=int((error[attacks - 1] < 20).sum()),
    )


def paired_facing(cases, reference):
    """Resample openings with both seats together, including all ticks and commands."""
    rng = np.random.default_rng(43361)
    n = len(cases) // 2
    sample = rng.integers(0, n, (5000, n))
    result = {}
    for key, denom in (
        ("facing_ticks", "total_ticks"),
        ("aligned_attacks", "attack_commands"),
    ):

        def fraction(rows):
            counts = (
                np.array([[r[key], r[denom]] for r in rows])
                .reshape(n, 2, 2)
                .sum(axis=1)
            )
            totals = np.vstack([counts.sum(axis=0), counts[sample].sum(axis=1)])
            return np.divide(
                totals[:, 0],
                totals[:, 1],
                out=np.full(len(totals), np.nan),
                where=totals[:, 1] > 0,
            )

        diff = fraction(cases) - fraction(reference)
        result[key] = (
            [float(diff[0]), *np.quantile(diff[1:], [0.025, 0.975]).tolist()]
            if np.isfinite(diff).all()
            else None
        )
    return result


def review(folder):
    report = json.loads((folder / "report.json").read_text())
    analysis = {}
    for mode, rows in report["bouts"].items():
        with np.load(folder / (mode + ".npz")) as data:
            cases = [measure(x, r) for x, r in zip(data["trace"], rows, strict=True)]
        events = [e for c in cases for e in c["exits"]]
        opened = [e for e in events if e["opened"]]
        returned = [e for e in opened if e["next_attack"] is not None]
        totals = {
            k: sum(c[k] for c in cases)
            for k in (
                "facing_ticks",
                "total_ticks",
                "aligned_attacks",
                "attack_commands",
            )
        }
        totals.update(
            exits=len(events),
            opened=len(opened),
            returned=len(returned),
            scored=sum(e["scored"] for e in returned),
            clean_exits=sum(e["clean"] for e in opened),
        )
        totals["facing_fraction"] = totals["facing_ticks"] / totals["total_ticks"]
        totals["aligned_fraction"] = totals["aligned_attacks"] / max(
            1, totals["attack_commands"]
        )
        analysis[mode] = dict(totals=totals, cases=cases)
        print(mode, totals)
    for mode in analysis:
        if mode != "pursuit":
            analysis[mode]["paired_facing"] = paired_facing(
                analysis[mode]["cases"], analysis["pursuit"]["cases"]
            )
    (folder / "spacing.json").write_text(json.dumps(analysis, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    review(p.parse_args().folder)
