"""Summarize matched specialist trials and render the first 0.60 m neutral start."""

import argparse
import json
from pathlib import Path

import numpy as np

from fighter.specialists.train import atomic_json

from . import STORE


def compare(report):
    a, b = report["groups"]
    if a["parameters"] != [0] * 10 or not b["gain"] or a["n"] != b["n"]:
        raise ValueError("Require one matched baseline and one fitted adapter")
    keys = ("seed", "gap_m", "stance", "side")
    for x, y in zip(a["trials"], b["trials"], strict=True):
        if any(x[k] != y[k] for k in keys):
            raise ValueError("Unmatched starts")
    result = {k: report[k] for k in ("skill", "sha256", "iteration", "frames")}
    # Unreflected adapters predate this optional flag. Keep their file digests stable.
    if report.get("mirror", False):
        result["mirror"] = True
    result["groups"] = [
        {k: v for k, v in row.items() if k != "trials"} for row in (a, b)
    ]
    result["differences"] = {}
    seeds = [x["seed"] for x in a["trials"]]
    sides = [x["side"] for x in a["trials"]]
    if (
        len(seeds) != a["n"]
        or len(set(seeds)) < 2
        or len(set(seeds)) * 2 != len(seeds)
        or seeds[::2] != seeds[1::2]
        or sides != [0, 1] * (len(seeds) // 2)
    ):
        raise ValueError("Require both sides for each seed")
    for k in ("forward_ns", "peak_n", "hit", "passed"):
        delta = np.asarray(
            [y[k] - x[k] for x, y in zip(a["trials"], b["trials"], strict=True)]
        )
        paired = delta.reshape(-1, 2).mean(1)
        idx = np.random.default_rng(1168).integers(
            len(paired), size=(10000, len(paired))
        )
        lo, hi = np.quantile(paired[idx].mean(1), [0.025, 0.975])
        result["differences"][k] = {
            "delta": float(delta.mean()),
            "interval95": [float(lo), float(hi)],
        }
    return result


def video(source, report, output):
    import imageio.v2 as io

    from fighter.league.replay import render
    from fighter.model import build_spec

    a, b = report["groups"]
    example = next(
        i
        for i, row in enumerate(a["trials"])
        if row["side"] == 0 and row["stance"] == "hold" and row["gap_m"] == 0.6
    )
    with np.load(source / "replication.npz", allow_pickle=False) as data:
        raw = data["samples"]
    if (
        raw.shape != (report["frames"] + 50, 2 * a["n"], 76)
        or not np.isfinite(raw).all()
    ):
        raise ValueError("Corrupt pose trace")
    traces = []
    for i, group in enumerate([a, b]):
        rows = raw[:, i * a["n"] : (i + 1) * a["n"]]
        expected = np.array(
            [[r[k] for k in ("hit", "forward_ns", "peak_n")] for r in group["trials"]]
        )
        np.testing.assert_array_equal(rows[-1, :, 72:75], expected)
        trace = []
        for t, x in enumerate(rows[:, example]):
            active = report["skill"] if t < report["frames"] else "hold"
            trace.append(
                (
                    x[:72],
                    x[[72, 75]].astype(int),
                    [active, "hold"],
                    f"Peak {x[74]:.0f} N     Forward impulse {x[73]:.2f} N·s",
                )
            )
        traces.append(trace)
    desc = report["skill"].replace("_", " ").title()
    render(
        build_spec("boxing_agile").compile(),
        traces,
        [desc + "   /   GigaBrain", desc + "   /   SuperMimic adapter"],
        "neutral",
        a["trials"][example]["seed"],
        output,
        poster_frame=29 if report["skill"] == "left_punch" else 34,
        panel="Matched contact",
    )
    with io.get_reader(str(output)) as reader:
        if reader.count_frames() != round(len(raw) * 30 / 50):
            raise ValueError("Invalid rendered duration")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=STORE / "fit")
    parser.add_argument("--videos", action="store_true")
    args = parser.parse_args()
    for path in sorted(args.root.glob("*/replication.json")):
        report = json.loads(path.read_text())
        result = compare(report)
        atomic_json(path.with_name("paired.json"), result)
        print(path.parent.name, result["differences"], flush=True)
        if args.videos:
            video(path.parent, report, args.root / (path.parent.name + ".mp4"))


if __name__ == "__main__":
    main()
