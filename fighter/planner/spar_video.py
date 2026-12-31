"""Verify the frozen physical bout and render one continuous real-time replay."""

import argparse
import hashlib
import json
from pathlib import Path

import imageio.v2 as io
import numpy as np

from fighter.league.replay import render
from fighter.model import build_spec

from . import STORE


def verify(panel, name):
    report = json.loads(panel.read_text())
    example = report["examples"][name]
    root = panel.parent
    checkpoint = root.parent / root.name.removeprefix("dev_") / report["checkpoint"]
    if hashlib.sha256(checkpoint.read_bytes()).hexdigest() != report["sha256"]:
        raise ValueError("Unmatched checkpoint")
    i = example["world"]
    with np.load(panel.with_suffix(".npz"), allow_pickle=False) as data:
        if (
            report["lines"][data["line"][i]] != [name, name]
            or int(data["seeds"][i]) != example["seed"]
        ):
            raise ValueError("Not a same-policy bout")
        order = [1, 0] if data["side"][i] else [0, 1]
        scores = data["stats"][i, 1:3][order]
        starts = data["started"][: example["ticks"], i]
    with np.load(root / (panel.stem + "_" + name + ".npz"), allow_pickle=False) as clip:
        q, points, active, impulse = (
            clip[k] for k in ("qpos", "score", "active", "impulse")
        )
        if (
            q.shape != (example["ticks"], 72)
            or not np.isfinite(q).all()
            or int(clip["fps"][0]) != 50
        ):
            raise ValueError("Bad physical trace")
        np.testing.assert_array_equal(points[-1], scores)
        np.testing.assert_array_equal(points[-1], example["score"])
        np.testing.assert_array_equal(starts, clip["starts"])
        np.testing.assert_array_equal((starts == 21).sum(0), example["left"])
        np.testing.assert_array_equal((starts == 24).sum(0), example["right"])
        n = np.cumsum((starts == 21) | (starts == 24), axis=0)
        if (points > n).any() or (np.diff(points, axis=0) < 0).any():
            raise ValueError("Invalid contact count")
        trace = []
        for t in range(len(q)):
            details = f"Punches   {n[t, 0]} / {n[t, 1]}       Forward impulse   {impulse[t, 0]:.1f} / {impulse[t, 1]:.1f} N·s"
            trace.append((q[t], points[t], active[t], details))
    return trace, example


def movie(panel, name, output):
    trace, example = verify(panel, name)
    first = np.flatnonzero([sum(row[1]) for row in trace])
    poster = min(
        int(first[0] * 0.6) + 1 if len(first) else 60, round(len(trace) * 0.6) - 1
    )
    label = "Sampled" if name == "sample" else "Greedy"
    render(
        build_spec("boxing_agile").compile(),
        [trace],
        [f"G1 self play    /    {label}    /    Update {int(panel.stem[5:])}"],
        "same policy",
        example["seed"],
        output,
        poster_frame=poster,
        panel="Matched bout",
    )
    with io.get_reader(str(output)) as reader:
        if reader.count_frames() != round(len(trace) * 0.6):
            raise ValueError("Incomplete rendered bout")
    print(output, example)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("panel", type=Path)
    parser.add_argument("--out", type=Path, default=STORE / "selfplay.mp4")
    parser.add_argument("--mode", choices=("sample", "greedy"), default="sample")
    args = parser.parse_args()
    movie(args.panel, args.mode, args.out)
