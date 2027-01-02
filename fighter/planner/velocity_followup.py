"""Refine the reviewed GigaBrain references while retaining an unchanged control."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from fighter.specialists.train import atomic_json

from .arena import gpu
from .velocity import SKILLS, Screen, clean, merit
from .velocity_final import compare_set, motion, read


def neighbours(screen, skill, parent, rng, count, scale):
    choices = [parent.copy()]
    for _ in range(count * 120):
        if len(choices) == count:
            return choices
        params = np.asarray(parent["parameters"])
        x = (params + rng.normal(0, scale, len(params))).clip(-1, 1)
        item = {**parent, "parameters": x.tolist()}
        try:
            motion(screen, skill, item)
        except ValueError as exc:
            if str(exc) != "Failed kinematic screen":
                raise
            continue
        choices.append(item)
    raise RuntimeError(f"No valid neighbours for {skill}")


def select(rows):
    # Replacing a reference must not increase the number of failed motion checks.
    # Among those candidates, prefer speed at contact, impulse and fewer counters.
    failures = (~clean(rows)).sum(-1)
    scores = merit(rows)
    return int(np.where(failures <= failures[0], scores, -np.inf).argmax())


def run(path, out, seed):
    screen = Screen()
    initial = json.loads(path.read_text())
    current = {skill: initial[skill][0] for skill in SKILLS}
    for skill, item in current.items():
        q = motion(screen, skill, item)
        if (
            hashlib.sha256(q.astype("<f4").tobytes()).hexdigest()
            != item["motion_sha256"]
        ):
            raise ValueError(f"Unmatched starting motion for {skill}")
    rng = np.random.default_rng(seed)
    for i, scale in enumerate((0.16, 0.095, 0.055)):
        choices = {k: neighbours(screen, k, current[k], rng, 10, scale) for k in SKILLS}
        folder = out / f"round_{i}"
        compare_set(folder, choices, seed + i, 36)
        _, rows = read(folder)
        for k, r in zip(SKILLS, rows, strict=True):
            current[k] = choices[k][select(r[2:])]
    # No selection on the final starts. Both controls and both finalists face
    # the very same opponents, motor delays, distances and headings.
    final = out / "holdout"
    final.mkdir(exist_ok=True, parents=True)
    atomic_json(final / "candidates.json", {k: [v] for k, v in current.items()})
    compare_set(
        final, {k: [initial[k][0], current[k]] for k in SKILLS}, seed + 100, 216
    )
    summary = json.loads((final / "summary.json").read_text())["results"]
    report = {
        k: {
            name: summary[k][code]
            for name, code in (("reviewed", "x0"), ("candidate", "x1"))
        }
        for k in SKILLS
    }
    atomic_json(out / "comparison.json", report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("motions", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--seed", type=int, default=944820)
    args = parser.parse_args()
    with gpu():
        run(args.motions, args.output, args.seed)
