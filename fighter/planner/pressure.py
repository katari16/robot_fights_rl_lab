"""Test pressure and joint margins against the frozen opponent."""

import argparse
import json
from pathlib import Path

from .arena import gpu
from .eval_counter import PARAMS
from .select_counter import compare_candidates


def screen(output, inside, pursuit=False):
    best = json.loads(PARAMS.read_text())["params"]
    params = []
    for pad in [0.04, 0.12, 0.19, 0.26]:
        for approach, alternate, cooldown in [
            (0, 0, 0),
            (1.2, 0, 0),
            (1.2, 1.3, 0),
            (1.2, 1.3, 3.8),
        ]:
            p = best.copy()
            p[8] = pad
            params.append(p + [1, approach, alternate, cooldown, 2.0, 0.0])
    if inside:
        params = []
        for margin in (0.04, 0.15):
            for kick_floor in (0.57, 0.62):
                for hook, repeat in ((0.8, 0.0), (1.3, 0.0), (1.3, 3.8), (1.3, 1.4)):
                    p = best.copy()
                    p[8] = margin
                    p[1] = kick_floor
                    p[10] = 0.0
                    params.append(p + [1.0, 1.4, 0.0, 0.0, 1.8, 0.0, 2.0, hook, repeat])
    if pursuit:
        params = []
        for margin in (0.04, 0.16):
            for pace in (1.8, 6.0):
                for follow, repeat in ((0, 0), (1.0, 0), (2.5, 0), (2.5, 4.0)):
                    p = best.copy()
                    p[8] = margin
                    params.append(p + [1, 0, 0, 0, 0, 0, 0, 0, 0, pace, follow, repeat])
    seed = 937155 if pursuit else 742845 if inside else 842652
    compare_candidates(params, seed, output)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    group = p.add_mutually_exclusive_group()
    group.add_argument("--inside", action="store_true")
    group.add_argument("--pursuit", action="store_true")
    args = p.parse_args()
    with gpu():
        screen(args.output, args.inside, args.pursuit)
