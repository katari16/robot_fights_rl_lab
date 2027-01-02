"""Evaluate the scripted sequence and controls on identical opening pairs."""

import argparse
import hashlib
import json
import subprocess
import time
from pathlib import Path

import mujoco
import mujoco_warp
import numpy as np
import torch
import warp

from . import STORE
from .arena import gpu
from .build_referee import REVISION
from .eval_counter import CHECKPOINT, compare, describe, summary, weight_sha
from .spacing import MODES, Spacing, SpacingMatch
from .spacing_review import review
from .tactics import IMPACT, REVISED, Frozen, duel, starts


def evaluate(output, seed, pairs, steps, opponent, modes):
    if (STORE / "STOP").exists():
        raise InterruptedError("Planner paused")
    output.mkdir(parents=True, exist_ok=False)
    begun = time.monotonic()
    size = 2 * pairs
    n = size * len(modes)
    cases = starts(pairs, seed)
    params = json.loads(CHECKPOINT.with_name("pursuit12.json").read_text())["params"]
    rival = {"impact": IMPACT, "revised": REVISED}[opponent]
    names = [name for name in modes for _ in range(size)]
    idx = torch.arange(n, device="cuda")
    own = 2 * idx + idx % 2
    expanded = torch.tensor([name != "pursuit" for name in names], device="cuda")
    match = SpacingMatch(n, steps, own[expanded])
    match.start(*(np.tile(x.repeat(2), len(modes)) for x in cases))
    player = Spacing(match, own, CHECKPOINT, np.tile(params, (n, 1)), names)
    report = dict(
        utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        revision=subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True
        ).strip(),
        code={
            f: hashlib.sha256(Path(__file__).with_name(f).read_bytes()).hexdigest()
            for f in ("spacing.py", "eval_spacing.py")
        },
        hypothesis="A scripted exit and realignment can create space for a return attack.",
        seed=seed,
        pairs=pairs,
        steps=steps,
        worlds=n,
        modes=modes,
        opponent=opponent,
        versions=dict(
            torch=torch.__version__,
            mujoco=mujoco.__version__,
            mujoco_warp=mujoco_warp.__version__,
            warp=warp.__version__,
        ),
        referee=REVISION,
        weights=weight_sha(CHECKPOINT),
        rival_weights=weight_sha(rival),
        motion_sha256=match.a.repertoire.digest,
        params=params,
        starts=np.stack(cases, 1).tolist(),
        summary={},
        bouts={},
        paired={},
    )
    x = duel(match, own, player, Frozen(rival, n), steps, record=True)
    report["physics"] = match.a.check()
    for i, name in enumerate(modes):
        block = x[i * size : (i + 1) * size]
        rows = [describe(y, j % 2) for j, y in enumerate(block)]
        for row in rows:
            row.pop("events")
        report["bouts"][name] = rows
        report["summary"][name] = summary(rows)
        np.savez_compressed(output / (name + ".npz"), trace=block)
        print(name, report["summary"][name], flush=True)
    for name in modes[1:]:
        report["paired"][name] = compare(
            report["bouts"][name], report["bouts"]["pursuit"]
        )
    report["elapsed_seconds"] = time.monotonic() - begun
    report["arena_ticks_per_second"] = n * steps / report["elapsed_seconds"]
    report["arena_ticks"] = n * steps
    report["physics_substeps_including_settling"] = n * (steps + 50) * 10
    report["status"] = "complete"
    (output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    review(output)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--pairs", type=int, default=16)
    p.add_argument("--steps", type=int, default=600)
    p.add_argument("--opponent", choices=("impact", "revised"), default="impact")
    p.add_argument(
        "--modes",
        choices=MODES,
        nargs="+",
        default=["pursuit", "open", "align", "pivot", "tight"],
    )
    args = p.parse_args()
    if (
        args.pairs < 1
        or args.modes[0] != "pursuit"
        or len(set(args.modes)) != len(args.modes)
    ):
        p.error("Supply positive pairs and distinct modes starting with pursuit")
    with gpu():
        evaluate(
            args.output, args.seed, args.pairs, args.steps, args.opponent, args.modes
        )
