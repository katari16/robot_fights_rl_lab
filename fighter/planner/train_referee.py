"""Adapt an existing PufferLib 5 planner against a fixed Impact 32 in G1 physics."""

import argparse
import json
import time
from pathlib import Path

import torch

from .arena import gpu
from .evaluate import weights
from .puffer5 import Trainer
from .referee import ReferenceMatch
from .repertoire import COMMANDS
from .tactics import IMPACT, Frozen, starts


def train(output, n, epochs, seed, rate):
    output.mkdir(exist_ok=False, parents=True)
    t = Trainer(n, 256, seed, epochs, rate)
    t.actions_registry = COMMANDS
    weights(t, IMPACT)
    opponent = Frozen(IMPACT, n)
    m = ReferenceMatch(n, 512)
    a = m.a
    seats = torch.arange(n, device="cuda")
    own = 2 * seats + seats % 2
    actions = torch.zeros_like(m.ids)
    with (output / "progress.jsonl").open("w") as log:
        for i in range(epochs):
            clock = time.monotonic()
            if i % 2 == 0:
                final_reward = m.reward.clone() if i else None
                m.start(*starts(n, seed + i // 2))
                if i:
                    m.reward.copy_(final_reward)
                opponent.h.zero_()
            history = []
            for row in range(t.horizon):
                obs, mask, _ = m.observe()
                act, _ = t.forward(
                    row, obs[own], m.reward[own], m.terminal[own], mask[own].byte()
                )
                actions[own] = act
                actions[own ^ 1] = (
                    opponent(obs[own ^ 1])
                    .masked_fill(~mask[own ^ 1], -torch.inf)
                    .argmax(1)
                )
                m.advance(actions, mask)
                history.append(act)
            a.check()
            if m.errors.any():
                raise RuntimeError("Invalid training action or observation")
            metrics = t.update()
            t.save(output / f"step_{t.epoch:06}.npz")
            scores = a.totals[own, 0] - a.totals[own ^ 1, 0]
            line = {
                "epoch": t.epoch,
                "steps": t.epoch * n * t.horizon,
                "seconds": round(time.monotonic() - clock, 2),
                "reward": "normalized_points_falls_v1",
                "margin": scores.mean().item(),
                "wins": (scores > 0).sum().item(),
                "losses": (scores < 0).sum().item(),
                "choices": torch.stack(history)
                .flatten()
                .bincount(minlength=33)
                .tolist(),
                "metrics": metrics,
            }
            print(json.dumps(line), file=log, flush=True)
            print(
                t.epoch,
                line["seconds"],
                line["margin"],
                line["wins"],
                line["losses"],
                metrics["kl"],
                flush=True,
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--worlds", type=int, default=256)
    p.add_argument("--epochs", type=int, default=12)
    p.add_argument("--seed", type=int, default=834591)
    p.add_argument("--rate", type=float, default=0.00045)
    args = p.parse_args()
    with gpu():
        train(args.output, args.worlds, args.epochs, args.seed, args.rate)
