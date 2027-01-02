"""Controlled jab, hook and rush probes with a paired stationary guard."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .arena import gpu
from .eval_counter import CHECKPOINT, PARAMS, describe
from .referee import ReferenceMatch
from .tactics import Counter, duel


def probe(output, params, seed=550613, pairs=32):
    # Both rows face exactly the same requested attack and cannot counter.
    rng = np.random.default_rng(seed)
    approaches = [
        (24, 0.5, 0.61),
        (23, 0.425, 0.56),
        (20, 0.43, 0.57),
        (27, 0.75, 0.91),
    ]
    n = 2 * pairs * len(approaches)
    m = ReferenceMatch(2 * n, 250)
    gap = np.concatenate([rng.uniform(lo, hi, pairs) for _, lo, hi in approaches])
    delay = rng.integers(10**6, 10**7, len(gap))
    yaw = rng.uniform(-0.12, 0.12, len(gap))
    m.start(*(np.tile(a.repeat(2), 2) for a in (gap, delay, yaw)))
    idx = torch.arange(2 * n, device=m.device)
    own = idx * 2 + idx % 2
    choices = (
        torch.tensor([k for k, _, _ in approaches], device=m.device)
        .repeat_interleave(2 * pairs)
        .repeat(2)
    )
    guard = params.copy()
    guard[5:7] = [0.0, 0.0]
    guard[12:15] = [0.0, 0.0, 0.0]
    counter = Counter(m, own, CHECKPOINT, np.repeat([guard, params], n, axis=0))

    def player(obs, mask):
        counter(obs, mask)
        return torch.zeros_like(own)

    def opponent(obs):
        scores = obs.new_zeros(len(obs), 33)
        if not opponent.sent:
            scores[idx, choices] = 1.0
            opponent.sent = True
        return scores

    opponent.sent = False
    x = duel(m, own, player, opponent, 95, record=True)
    if not np.all(
        x[np.arange(len(x)), 1, 89 - np.arange(len(x)) % 2] == choices.cpu().numpy()
    ):
        raise RuntimeError("Probe did not launch")
    rows = [describe(y, j % 2) for j, y in enumerate(x)]
    before = np.array([r["against"] for r in rows[:n]])
    after = np.array([r["against"] for r in rows[n:]])
    moved = np.array([r["active_dodges"] for r in rows[n:]])
    prevented = np.flatnonzero((before > 0) & (after == 0) & (moved > 0))
    diff = (after - before).reshape(-1, 2).mean(1)
    groups = diff.reshape(len(approaches), pairs)
    boot = rng.integers(0, pairs, (len(approaches), 5000, pairs))
    ci = np.quantile(
        np.take_along_axis(groups[:, None, :], boot, axis=2).mean((0, 2)),
        [0.025, 0.975],
    )
    report = {
        "seed": seed,
        "n": n,
        "stationary_hits": int(before.sum()),
        "defense_hits": int(after.sum()),
        "paired_change_interval95": ci.tolist(),
        "prevented_with_motion": prevented.tolist(),
        "extra_hits": int(((before == 0) & (after > 0)).sum()),
        "flagged": [sum(r["flagged"] for r in side) for side in (rows[:n], rows[n:])],
        "per_attack": {
            str(a): [
                int(arr.reshape(-1, 2 * pairs)[i].sum()) for arr in (before, after)
            ]
            for i, (a, _, _) in enumerate(approaches)
        },
    }
    print(json.dumps(report))
    output.mkdir(exist_ok=False, parents=True)
    np.savez_compressed(output / "defense.npz", trace=x)
    (output / "defense.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--params", type=Path, default=PARAMS)
    p.add_argument("--pairs", type=int, default=32)
    p.add_argument("--seed", type=int, default=550613)
    args = p.parse_args()
    with gpu():
        probe(
            args.output,
            json.loads(args.params.read_text())["params"],
            args.seed,
            args.pairs,
        )
