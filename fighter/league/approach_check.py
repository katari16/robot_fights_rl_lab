"""Evaluate the frozen timing policy on additional starts, away from the final test."""

import argparse
import fcntl
import json
import multiprocessing
from collections import Counter

from fighter.league import footwork as f
from fighter.league import timing
from fighter.league.arena import STORE, bout, exported
from fighter.league.benchmark import OPPONENTS, paired
from fighter.league.response import REPLICATION
from fighter.league.rollouts import anchors
from fighter.league.train import write_json

OUT = STORE / "approach_check"
STEP = 2300
VERSUS = ("rule", "timing1300", "timing2300")
DUELS = range(365001, 365065)
_env = None
_parent = None
_policies = {}


def selector(name):
    if name == "base":
        return None
    if name == "rule":
        return f.DelayedStep(8)
    return timing.Approach(_policies[name])


def simulate(task):
    name, rival, weights, seed, side = task
    actor = selector(name)
    other = selector(rival) if rival in VERSUS else None
    _env.two_sided = other is not None
    rows, record = bout(
        _env,
        _parent,
        rival,
        _parent if other else weights,
        seed,
        side,
        decide=actor,
        opponent_decide=other,
    )
    choice = getattr(actor, "choice", None)
    record["choice"] = timing.OPTIONS[choice] if choice is not None else name
    record["stepped"] = f.STEP in record["actions"]
    record["forward"] = [round(float(x[183]), 4) for x, *_ in rows]
    record["ticks_per_action"] = [t for *_, t in rows]
    return record


def check(rows, rivals, seeds):
    expected = {
        (seed, side, rival) for seed in seeds for side in range(2) for rival in rivals
    }
    if (
        len(rows) != len(expected)
        or {(r["seed"], r["side"], r["rival"]) for r in rows} != expected
    ):
        raise ValueError("Incomplete or repeated approach fixtures")


def summarize(rows, rivals, seeds):
    check(rows, rivals, seeds)
    return {
        **timing.summary(rows),
        "choices": dict(Counter(r["choice"] for r in rows)),
        "by_opponent": {
            r: timing.summary([m for m in rows if m["rival"] == r]) for r in rivals
        },
    }


def setup(steps=(STEP,)):
    global _env, _parent
    f.qualified()
    _env = f.arena()
    _parent = exported(timing.PARENT)
    _policies.clear()
    for step in steps:
        _policies[f"timing{step}"] = timing.load_policy(
            timing.OUT / f"step_{step:06}.npz", timing.signature()
        )


def run(panel, workers):
    OUT.mkdir(exist_ok=True, parents=True)
    with (OUT / (panel + ".lock")).open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (STORE / "STOP").exists():
            return
        setup((1300, STEP) if panel == "duels" else (STEP,))
        if panel == "duels":
            players, rivals, seeds = ("timing2300", "rule"), VERSUS, DUELS
        else:
            players, rivals, seeds = ("timing2300",), OPPONENTS, REPLICATION
        records = {name: [] for name in players}
        with multiprocessing.get_context("fork").Pool(workers) as pool:
            fixed = anchors() if panel == "standard" else {}
            for rival in rivals:
                for name in players:
                    if (STORE / "STOP").exists():
                        return
                    path = OUT / f"{name}_vs_{rival}.json"
                    if path.exists():
                        rows = json.loads(path.read_text())
                    else:
                        jobs = [
                            (name, rival, fixed.get(rival), seed, side)
                            for seed in seeds
                            for side in range(2)
                        ]
                        rows = pool.map_async(simulate, jobs, chunksize=1).get(
                            timeout=1200
                        )
                        check(rows, (rival,), seeds)
                        write_json(path, rows)
                    check(rows, (rival,), seeds)
                    records[name].extend(rows)
                    print(name, rival, timing.summary(rows), flush=True)
        results = {
            name: summarize(rows, rivals, seeds) for name, rows in records.items()
        }
        candidate = records["timing2300"]
        if panel == "standard":
            baseline = json.loads((STORE / "check_doubleq63.json").read_text())
            if baseline["player"] != "doubleq/step_000063":
                raise ValueError("Wrong baseline")
            rows = baseline["matches"]
            check(rows, rivals, seeds)
            results["doubleq63"] = timing.summary(
                [{**r, "stepped": False} for r in rows]
            )
            delta = paired(candidate, rows)
        else:
            delta = paired(candidate, records["rule"])
        write_json(
            OUT / (panel + ".json"), {"step": STEP, "results": results, "paired": delta}
        )
        print(panel, delta, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("panel", choices=("standard", "duels"))
    parser.add_argument("--workers", type=int, default=32)
    args = parser.parse_args()
    run(args.panel, args.workers)
