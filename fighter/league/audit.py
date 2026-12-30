"""Vary spacing and sides. Check which contacts the referee actually scores."""

import multiprocessing
from collections import Counter

import numpy as np

from fighter.league.arena import ACTIONS, STORE, WIDTH, bout, make_arena
from fighter.league.train import write_json

_env = None


def check_case(task):
    attack, defence, spacing, side, seed = task
    _env.separation = (spacing, spacing)
    move = np.eye(len(ACTIONS), dtype=np.float32)[ACTIONS.index(attack)]
    fixed = (np.zeros((len(ACTIONS), WIDTH), np.float32), move)
    _, r = bout(_env, fixed, defence, ACTIONS.index(defence), seed, side, seconds=12)
    own = [event for event in _env.world.events if event["player"] == side]
    assert len(own) == r["points"] <= len(r["actions"])
    assert all(
        event["normal_force_n"] >= 10 and event["skill"] == attack for event in own
    )
    assert all(
        any(
            name.startswith(f"g1_{side}/{attack.split('_')[0]}_hand")
            for name in event["geoms"]
        )
        for event in own
    )
    r["attack"] = attack
    r["contacts"] = own
    return r


def main():
    global _env
    _env = make_arena()
    cases = [
        (attack, defence, sep, side, seed)
        for attack in ACTIONS[2:4]
        for defence in ("hold", "guard", ACTIONS[5 - ACTIONS.index(attack)])
        for sep in (0.55, 0.65, 0.75, 0.85, 0.95)
        for side in range(2)
        for seed in range(71001, 71004)
    ]
    with multiprocessing.get_context("fork").Pool(18) as workers:
        records = workers.map(check_case, cases, chunksize=1)
    summary = {}
    for attack in ACTIONS[2:4]:
        rows = [r for r in records if r["attack"] == attack]
        targets = Counter(
            g.split("/")[1]
            for r in rows
            for event in r["contacts"]
            for g in event["geoms"]
            if not g.startswith(f"g1_{r['side']}/")
        )
        summary[attack] = {
            "points_by_side": [
                sum(r["points"] for r in rows if r["side"] == s) for s in range(2)
            ],
            "targets": dict(targets),
            "points_by_separation": {
                str(x): sum(r["points"] for r in rows if r["separation"] == x)
                for x in sorted({r["separation"] for r in rows})
            },
        }
    print(summary)
    write_json(STORE / "audit.json", {"summary": summary, "matches": records})


if __name__ == "__main__":
    main()
