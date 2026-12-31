"""Measure how much of a timing change GigaBrain can achieve by retiming alone."""

import argparse
import json

from fighter.league.balance_env import BalanceWorld
from fighter.specialists import SKILLS, STORE
from fighter.specialists.evaluate import VERSION, paired, panel, summary
from fighter.specialists.train import atomic_json


def compare(skill, tempos):
    world = BalanceWorld()
    out = STORE / "tempo"
    out.mkdir(exist_ok=True, parents=True)
    for tempo in tempos:
        rows = [paired(world, None, c, tempo=tempo) for c in panel(skill)]
        report = {
            "version": VERSION,
            "skill": skill,
            "tempo": tempo,
            "summary": {k: summary(rows, k) for k in ("base", "actor")},
            "matches": rows,
        }
        print(json.dumps(report["summary"], allow_nan=False), flush=True)
        atomic_json(out / f"{skill}_{tempo:.2f}.json", report)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("skill", choices=SKILLS)
    p.add_argument("--tempos", type=float, nargs="+", default=[1.30, 1.50])
    args = p.parse_args()
    compare(args.skill, args.tempos)
