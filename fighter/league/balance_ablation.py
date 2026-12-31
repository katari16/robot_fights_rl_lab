"""Repeat a frozen contact training prefix with the pads parked."""

import argparse
import fcntl
import json
import multiprocessing
from dataclasses import asdict, replace
from pathlib import Path

from fighter.league import balance as b
from fighter.league.train import write_json


def park(case):
    return replace(case, mode="clean", speed=0.0, gap=4.0, stiffness=0.0, damping=0.0)


def compare_reference(reference, results, steps):
    """Match the two training treatments on each fresh start and lane."""
    if reference["version"] != b.VERSION or reference["step"] != steps:
        raise ValueError("Expected the same controller version and update")
    pairs = []
    for contact, clean in zip(reference["matches"], results, strict=True):
        if any(contact[k] != clean[k] for k in ("case", "lane", "base")):
            raise ValueError("Different starts or frozen baseline")
        pairs.append({**contact, "base": clean["actor"]})
    return b.compare(pairs)


def run(source, workers):
    reference = json.loads(source.read_text())
    steps = reference["step"]
    if (
        reference["version"] != b.VERSION
        or not 1 <= steps <= 1000
        or not 1 <= workers <= 128
    ):
        raise ValueError("Invalid training prefix or worker count")
    cases = list(b.panel(b.REPLICATION, 3))
    if [r["case"] for r in reference["matches"][::2]] != [asdict(c) for c in cases]:
        raise ValueError("Expected the fresh comparison panel")
    b.OUT.mkdir(exist_ok=True, parents=True)
    path = b.OUT / "ablation.json"
    with (b.OUT / "ablation.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if path.exists() or (b.STORE / "STOP").exists():
            return
        weights, momentum = b.ZERO.copy(), b.ZERO.copy()
        b._world = b.BalanceWorld()
        with multiprocessing.get_context("fork").Pool(workers) as pool:
            for step in range(steps):
                if (b.STORE / "STOP").exists():
                    return
                noise, jobs = b.tasks(step, weights, 16)
                jobs = [(park(c), pair, flip) for c, pair, flip in jobs]
                rows = pool.map_async(b.play, jobs, chunksize=1).get(timeout=1200)
                if any(r["contact"] for pair in rows for r in pair):
                    raise ValueError("Unexpected object contact in unloaded training")
                weights, momentum = b.update(weights, momentum, noise, rows, step)
                print("Unloaded training", step + 1, flush=True)
            if (b.STORE / "STOP").exists():
                return
            rows = b.independent_trials(pool, cases, weights)
        summary = compare_reference(reference, rows, steps)
        write_json(
            path,
            {
                "version": b.VERSION,
                "step": steps,
                "trials": 32 * steps,
                "weights": weights.tolist(),
                "matches": rows,
                "summary": b.compare(rows),
                "contact_minus_unloaded": summary,
            },
        )
        print("Contact minus unloaded", summary["loaded"]["passed_delta"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("replication", type=Path)
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()
    run(args.replication, args.workers)
