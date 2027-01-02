"""Cross-check generation winners and defense settings on fresh development starts."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .arena import gpu
from .eval_counter import CHECKPOINT, describe, summary
from .referee import ReferenceMatch
from .tactics import IMPACT, Counter, Frozen, duel, starts


def screen(source, output, checkpoint=CHECKPOINT):
    params = []
    for i in range(4):
        record = json.loads((source / f"round_{i}.json").read_text())
        best = record["params"][record["winner"]]
        for roll, lean, stop, cover in [
            (0, 0, 0.38, 0),
            (0.28, 0.29, 0.45, 0.65),
            (0.06, 0.22, 0.46, 1.15),
            (0.26, 0.26, 0.38, 1.0),
        ]:
            p = best.copy()
            p[5:7] = [roll, lean]
            p[11] = stop
            params.append(p + [1.0, cover, 0.0])
    compare_candidates(params, 614091, output, checkpoint)


def compare_candidates(params, seed, output, checkpoint=CHECKPOINT):
    n = 48 * len(params)
    m = ReferenceMatch(n, 500)
    cases = [np.tile(a.repeat(2), len(params)) for a in starts(24, seed)]
    m.start(*cases)
    idx = torch.arange(n, device=m.device)
    own = idx * 2 + idx % 2
    policy = Counter(m, own, checkpoint, np.repeat(params, 48, axis=0))
    x = duel(m, own, policy, Frozen(IMPACT, n), 500, record=True)
    stats = []
    for i, p in enumerate(params):
        y = x[i * 48 : (i + 1) * 48]
        rows = [describe(t, j % 2) for j, t in enumerate(y)]
        s = summary(rows)
        stats.append({"params": p, "summary": s})
        print(
            i,
            *(
                s[k]
                for k in (
                    "wins",
                    "losses",
                    "points",
                    "against",
                    "hits",
                    "attacks",
                    "active_dodges",
                    "flagged",
                    "falls",
                )
            ),
            flush=True,
        )
    output.write_text(json.dumps(stats, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("search", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--checkpoint", type=Path, default=CHECKPOINT)
    args = p.parse_args()
    with gpu():
        screen(args.search, args.output, args.checkpoint)
