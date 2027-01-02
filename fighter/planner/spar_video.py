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
from .boxing import CLEAN


def check_points(points, impulse, starts, strike_ids=(21, 24)):
    """Independently account for signed impulse since each actual strike start."""
    index = np.maximum.accumulate(
        np.where(np.isin(starts, strike_ids), np.arange(len(starts))[:, None], -1),
        axis=0,
    )
    prev = np.vstack((np.zeros((1, 2)), impulse[:-1]))
    current = impulse - np.take_along_axis(prev, index.clip(min=0), axis=0)
    events = np.diff(points, axis=0, prepend=np.zeros((1, 2)))
    if not np.isfinite(impulse).all() or not np.isin(events, (0, 1)).all():
        raise ValueError("Invalid impulse or points")
    for seat in (0, 1):
        times = np.flatnonzero(events[:, seat])
        hands = index[times, seat]
        if (
            len(set(hands)) != len(times)
            or (hands < 0).any()
            or (times - hands < 4).any()
            or (current[times, seat] < 1.0 - 1e-4).any()
        ):
            raise ValueError("Unconfirmed scoring contact")


def verify(panel, name, checkpoint=None):
    report = json.loads(panel.read_text())
    example = report["examples"][name]
    root = panel.parent
    checkpoint = (
        checkpoint
        or root.parent / root.name.removeprefix("dev_") / report["checkpoint"]
    )
    if hashlib.sha256(checkpoint.read_bytes()).hexdigest() != report["sha256"]:
        # Archived inference files omit the optimizer. Check both the export hash
        # and the training source recorded inside the archive.
        from .spar import configuration

        if not checkpoint.with_suffix(".json").exists():
            raise ValueError("Unmatched checkpoint")
        configuration(checkpoint)
        with np.load(checkpoint, allow_pickle=False) as data:
            if (
                "source_sha256" not in data
                or str(data["source_sha256"]) != report["sha256"]
            ):
                raise ValueError("Unmatched checkpoint")
        meta = json.loads(checkpoint.with_suffix(".json").read_text())
        if (
            meta["measurement"]["examples"][name] != example
            or meta["inference_sha256"]
            != hashlib.sha256(checkpoint.read_bytes()).hexdigest()
        ):
            raise ValueError("Unmatched measurement")
    i = example["world"]
    with np.load(panel.with_suffix(".npz"), allow_pickle=False) as data:
        if (
            report["lines"][data["line"][i]]
            != (["sample", "sample"] if name == "mixed" else [name, name])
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
        combat = "legs" in example
        strike_ids = (16, 17, 18, 19, 21, 24) if combat else (21, 24)
        if combat:
            np.testing.assert_array_equal(
                np.isin(starts, (16, 17, 18, 19)).sum(0), example["legs"]
            )
        n = np.cumsum(np.isin(starts, strike_ids), axis=0)
        if (points > n).any() or (np.diff(points, axis=0) < 0).any():
            raise ValueError("Invalid contact count")
        if report.get("referee") == CLEAN:
            check_points(points, impulse, starts, strike_ids)
        trace = []
        for t in range(len(q)):
            details = f"Strikes   {n[t, 0]} / {n[t, 1]}       Forward impulse   {impulse[t, 0]:.1f} / {impulse[t, 1]:.1f} N·s"
            trace.append((q[t], points[t], active[t], details))
    return trace, example


def movie(panel, name, output, checkpoint=None):
    trace, example = verify(panel, name, checkpoint)
    first = np.flatnonzero([sum(row[1]) for row in trace])
    poster = min(
        int(first[0] * 0.6) + 1 if len(first) else 60, round(len(trace) * 0.6) - 1
    )
    label = {"sample": "Sampled", "mixed": "Selected exchange", "greedy": "Greedy"}[
        name
    ]
    temp = output.with_name(output.stem + ".render.mp4")
    render(
        build_spec("boxing_agile").compile(),
        [trace],
        [f"G1 self play    /    {label}    /    Update {int(panel.stem[5:])}"],
        "same policy",
        example["seed"],
        temp,
        poster_frame=poster,
        panel="Matched bout",
    )
    with io.get_reader(str(temp)) as reader:
        if reader.count_frames() != round(len(trace) * 0.6):
            raise ValueError("Incomplete rendered bout")
    temp.with_suffix(".jpg").replace(output.with_suffix(".jpg"))
    temp.replace(output)
    print(output, example)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("panel", type=Path)
    parser.add_argument("--out", type=Path, default=STORE / "selfplay.mp4")
    parser.add_argument(
        "--mode", choices=("sample", "greedy", "mixed"), default="sample"
    )
    parser.add_argument(
        "--checkpoint", type=Path, help="Override the local training path"
    )
    args = parser.parse_args()
    movie(args.panel, args.mode, args.out, args.checkpoint)
