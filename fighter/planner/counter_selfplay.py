"""Run both G1s with the same frozen policy and separate recurrent states."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .arena import gpu
from .eval_counter import CHECKPOINT, PARAMS, describe, summary
from .referee import ReferenceMatch
from .tactics import Counter, duel, starts


def evaluate(output, seed, n, config=PARAMS):
    m = ReferenceMatch(n, 600)
    cases = starts(n, seed)
    m.start(*cases)
    own = torch.arange(n, device=m.device) * 2
    policy_config = json.loads(config.read_text())
    params = np.tile(policy_config["params"], (2 * n, 1))
    policy = Counter(m, m.ids, CHECKPOINT, params)
    x = duel(m, own, policy, None, 600, record=True)
    stats = [[describe(y, i) for y in x] for i in (0, 1)]
    report = {
        "seed": seed,
        "opponent": "counter",
        "agent": policy_config["name"],
        "params": policy_config["params"],
        "starts": np.array(cases).T.tolist(),
        "summary": [summary(rows) for rows in stats],
        "bouts": {"counter": stats[0], "other": stats[1]},
        "physics": m.a.check(),
    }
    output.mkdir(exist_ok=False, parents=True)
    np.savez_compressed(output / "counter.npz", trace=x)
    (output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(report["summary"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--seed", type=int, default=8750133)
    p.add_argument("--worlds", type=int, default=64)
    p.add_argument("--params", type=Path, default=PARAMS)
    args = p.parse_args()
    with gpu():
        evaluate(args.output, args.seed, args.worlds, args.params)
