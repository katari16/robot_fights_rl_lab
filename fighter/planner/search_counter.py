"""Cross-entropy search on tactical parameters. Only development seeds are used."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from . import STORE
from .arena import gpu
from .referee import ReferenceMatch
from .repertoire import LIMB
from .tactics import IMPACT, Counter, Frozen, duel, starts

# Kick logit, minimum range, hook/jab/combination scores, waist roll and
# pitch, repeated kick cost, support margin, approach, turn, end of windup.
CENTER = np.array(
    [2.35, 0.565, 0.78, 0.28, 0.10, -0.22, 0.25, 0.25, 0.098, 0.3, 0.2, 0.34]
)
SD = np.array(
    [0.54, 0.052, 0.25, 0.35, 0.29, 0.21, 0.115, 0.45, 0.065, 0.37, 0.31, 0.095]
)
LOW = np.array([1.3, 0.49, 0.1, -0.4, -0.4, -0.40, 0.0, 0.0, 0.0, -0.25, -0.25, 0.18])
HIGH = np.array([3, 0.67, 1.3, 1.1, 1.1, 0.4, 0.39, 1.7, 0.22, 1.0, 1.0, 0.51])


def search(path, checkpoint, seed, rounds, count, pairs):
    n = count * 2 * pairs
    rng = np.random.default_rng(seed)
    match = ReferenceMatch(n, 500)
    seats = torch.arange(n, device="cuda")
    own = 2 * seats + seats % 2
    strikes = [i for i, name in enumerate(match.names) if name in LIMB]
    mean = best = CENTER
    sd = SD
    path.mkdir(exist_ok=False, parents=True)
    for generation in range(rounds):
        pop = np.clip(mean + rng.normal(size=(count, len(mean))) * sd, LOW, HIGH)
        pop[0] = best
        pop[1] = CENTER
        pop[2] = best.copy()
        pop[2, 5:7] = 0
        if not generation:
            for i, reserve in enumerate([0, 0.035, 0.07, 0.12, 0.19], 3):
                pop[i] = CENTER
                pop[i, 8] = reserve
        cases = [
            np.tile(np.repeat(arr, 2), count)
            for arr in starts(pairs, seed + generation + 1)
        ]
        match.start(*cases)
        policy = Counter(match, own, checkpoint, np.repeat(pop, pairs * 2, axis=0))
        x = duel(match, own, policy, Frozen(IMPACT, n), 500)
        u = np.arange(n)
        v = u % 2
        score = x[u, -1, 6 + 8 * v]
        conceded = x[u, -1, 6 + 8 * (1 - v)]
        fouls = x[u, -1, 32 + 2 * v] > 0.02
        attacks = np.isin(x[u, :, 24 + v], strikes).sum(1)
        fall = x[u, -1, 7 + 8 * v]
        hit = x[u, -1, 9 + 8 * v] + x[u, -1, 10 + 8 * v]
        # Higher-is-better selection statistic, separate from the unchanged PPO reward.
        margin = score - conceded
        utility = (
            margin
            + 0.7 * np.sign(margin)
            + 0.16 * hit
            + 0.055 * attacks
            - 0.7 * conceded
            - 3 * fouls
            - 8 * fall
        )

        def avg(z):
            return z.reshape(count, -1).mean(1)

        stats = np.column_stack(
            list(
                map(
                    avg,
                    [
                        utility,
                        margin,
                        score,
                        conceded,
                        attacks,
                        hit,
                        fouls,
                        fall,
                        margin > 0,
                        margin < 0,
                    ],
                )
            )
        )
        order = np.argsort(-stats[:, 0])
        elite = pop[order[: max(3, count // 5)]]
        mean = elite.mean(0)
        sd = np.maximum(0.25 * SD, 0.4 * sd + 0.6 * elite.std(0))
        best = elite[0]
        record = {
            "seed": seed + generation + 1,
            "pairs": pairs,
            "columns": [
                "utility",
                "margin",
                "points",
                "conceded",
                "attacks",
                "hits",
                "joint_flags",
                "falls",
                "win",
                "loss",
            ],
            "params": pop.tolist(),
            "stats": stats.tolist(),
            "winner": int(order[0]),
        }
        (path / f"round_{generation}.json").write_text(
            json.dumps(record, indent=2) + "\n"
        )
        print(
            generation, order[:3], stats[order[0]].round(3), best.round(3), flush=True
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument(
        "--checkpoint", type=Path, default=STORE / "ref_policy/step_000012.npz"
    )
    p.add_argument("--seed", type=int, default=327451)
    p.add_argument("--rounds", type=int, default=4)
    p.add_argument("--count", type=int, default=24)
    p.add_argument("--pairs", type=int, default=12)
    args = p.parse_args()
    with gpu():
        search(
            args.output, args.checkpoint, args.seed, args.rounds, args.count, args.pairs
        )
