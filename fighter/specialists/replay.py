"""Replay both lanes and verify the measurements before rendering a comparison."""

import argparse
import hashlib
import io
import json
from pathlib import Path

import numpy as np

from fighter.league.balance_env import LANES, Case
from fighter.league.balance_replay import render
from fighter.specialists import SKILLS, STORE, run_name
from fighter.specialists.controller import Actor
from fighter.specialists.evaluate import VERSION, paired


def video(run, report, output, indices):
    if report["version"] != VERSION or report["panel"] != "development":
        raise ValueError("Expected a development report")
    raw = (run / report["snapshot"]).read_bytes()
    if hashlib.sha256(raw).hexdigest() != report["sha256"]:
        raise ValueError("Wrong actor for this evaluation")
    actor = Actor(io.BytesIO(raw))
    actor.support = report.get("support")
    comparison(report, output, indices, f"SuperMimic   /   {actor.iteration:,}", actor)


def comparison(report, output, indices, label, actor=None):

    def verify(world, data, seed):
        row = next(r for r in data["matches"] if r["case"]["seed"] == seed)
        case = Case(**row["case"])
        trace = []
        if paired(world, actor, case, trace, tempo=data.get("tempo")) != row:
            raise ValueError(f"Unable to reproduce case {seed}")
        left = np.array(trace)
        right = left.copy()
        # The renderer shows lane zero. Translate lane one's recorded poses and
        # rail coordinates into that camera frame only after verifying physics.
        right[:, :36] = left[:, 36:72]
        right[:, 0] += LANES[0] - LANES[1]
        right[:, 72] = left[:, 73]
        return case, row, (left, right)

    seeds = [report["matches"][i]["case"]["seed"] for i in indices]
    render(
        report,
        seeds,
        output,
        replay_fn=verify,
        candidate_label=label,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("skill", choices=SKILLS)
    p.add_argument("--entry", action="store_true")
    p.add_argument("--impact", action="store_true")
    p.add_argument("--assisted", action="store_true")
    p.add_argument("--tempo", type=float, help="Replay a GigaBrain timing comparison")
    p.add_argument("output", type=Path)
    p.add_argument("--step", type=int, help="A preserved development checkpoint")
    p.add_argument("--cases", type=int, nargs="+", default=[0, 2])
    args = p.parse_args()
    run = STORE / run_name(args.skill, args.entry, args.impact)
    if args.assisted:
        run = STORE / ("assisted_" + args.skill)
    path = run / ("best.json" if args.step is None else f"dev/{args.step:07d}.json")
    if args.tempo is None:
        video(run, json.loads(path.read_text()), args.output, args.cases)
    else:
        if args.step is not None or args.entry or args.impact or args.assisted:
            p.error("Choose either a tempo or a specialist")
        path = STORE / "tempo" / f"{args.skill}_{args.tempo:.2f}.json"
        comparison(
            json.loads(path.read_text()),
            args.output,
            args.cases,
            f"GigaBrain   /   {args.tempo:g}×",
        )
