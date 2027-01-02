"""Compare GigaBrain finalists on common starts, then test on unseen pairs."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from fighter.specialists.mirror import reflect
from fighter.specialists.train import atomic_json, reference

from .arena import gpu
from .repertoire import Combat, arena
from .velocity import BASE, SKILLS, Screen, merit, trial


def read(folder):
    report = json.loads((folder / "summary.json").read_text())
    path = folder / "trials.npz"
    if hashlib.sha256(path.read_bytes()).hexdigest() != report["sha256"]:
        raise ValueError("Unmatched candidate archive")
    with np.load(path, allow_pickle=False) as data:
        if data["skills"].tolist() != list(SKILLS):
            raise ValueError("Unexpected skill order")
        return data["params"], data["rows"]


def motion(screen, skill, item):
    source, sha = reference(item["source"], 1, True)
    if sha != item["reference_sha256"]:
        raise ValueError("Changed source")
    q = screen.pose(item["source"], source, np.array(item["parameters"]))
    if item["source"] != skill:
        if skill != "right_punch" or item["source"] != "left_punch":
            raise ValueError("Unexpected reflection")
        q = reflect(q)
        # Match the wrist offsets of our asymmetric boxing stance.
        q[:, 7:] += source[0, 7:] - q[0, 7:]
    if not screen.accepts(q):
        raise ValueError("Failed kinematic screen")
    return q


def finalists(first, extended, refined):
    """Fixed shortlist. Use the best three from the final refinement round."""
    x, _ = read(first / "confirm")
    y, _ = read(extended / "confirm")
    rounds = sorted(refined.glob("round_*"))
    z, r = read(rounds[-1])
    order = np.argsort(-merit(r[:, 2:]), axis=1)

    def item(source, x):
        return {
            "source": source,
            "parameters": x.tolist(),
            "reference_sha256": reference(source, 1, True)[1],
        }

    result = {}
    for i, skill in enumerate(SKILLS):
        choices = [
            item(skill, x[i, 0]),
            item(skill, y[i, 0]),
            *[item(skill, z[i, j]) for j in order[i, :3]],
        ]
        if skill == "right_punch":
            choices.extend(
                [item("left_punch", x[0, 0]), item("left_punch", z[0, order[0, 0]])]
            )
        else:
            winner = z[i, order[i, 0]]
            choices.extend(
                [
                    item(skill, 0.72 * winner + 0.28 * np.r_[x[i, 0], np.zeros(6)]),
                    item(skill, 0.84 * winner),
                ]
            )
        result[skill] = choices
    return result


def compare_set(output, choices, seed, trials):
    screen = Screen()
    pools = []
    sizes = []
    for skill in SKILLS:
        group = choices[skill]
        pool = [reference(skill, 1, True)[0]]
        for item in group:
            q = motion(screen, skill, item)
            item["frames"] = len(q)
            item["motion_sha256"] = hashlib.sha256(
                q.astype("<f4").tobytes()
            ).hexdigest()
            pool.append(q)
        pools.append(pool)
        sizes.append(
            [
                np.pad(item["parameters"], (0, 18 - len(item["parameters"])))
                for item in group
            ]
        )
    output.mkdir(exist_ok=True, parents=True)
    atomic_json(output / "motions.json", choices)
    order = trial(output, pools, sizes, seed, trials, len(sizes[0]) == 1)
    return {
        skill: [choices[skill][int(o[0])]]
        for skill, o in zip(SKILLS, order, strict=True)
    }


def experimental_combat(n, path):
    """Opt-in simulation registry. Preserve the legacy training and evaluation path."""
    items = json.loads(path.read_text())
    screen = Screen()
    clips = {}
    for skill in SKILLS:
        (item,) = items[skill]
        q = motion(screen, skill, item)
        if (
            hashlib.sha256(q.astype("<f4").tobytes()).hexdigest()
            != item["motion_sha256"]
        ):
            raise ValueError("Changed candidate")
        clips[BASE.get(skill, skill) + "@search"] = q
    a = arena(n, candidates=clips, revised=True)
    m = Combat(a)
    for name in clips:
        old = m.names.index(name.split("@")[0])
        new = m.names.index(name)
        m.features[new].copy_(m.features[old])
        m.plans.masked_fill_(m.plans == old, new)
    return m


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--searches", type=Path, nargs=3)
    p.add_argument("--motions", type=Path)
    p.add_argument("--seed", type=int, default=610205)
    p.add_argument("--trials", type=int, default=216)
    args = p.parse_args()
    if bool(args.searches) == bool(args.motions):
        p.error("Choose either three searches or a saved motion file")
    with gpu():
        if args.searches:
            selected = compare_set(
                args.output / "shortlist", finalists(*args.searches), args.seed, 84
            )
        else:
            selected = json.loads(args.motions.read_text())
        compare_set(args.output / "final", selected, args.seed + 100, args.trials)
