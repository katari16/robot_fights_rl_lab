"""Train a bounded GigaBrain balance residual in paired physical contact trials."""

import argparse
import fcntl
import json
import multiprocessing
import time
from dataclasses import asdict

import numpy as np

from fighter.league import training_complete
from fighter.league.arena import STORE, contract
from fighter.league.balance_env import (
    SHAPE,
    SKILLS,
    TICKS,
    YAW,
    ZERO,
    BalanceWorld,
    scenario,
)
from fighter.league.train import write_json

OUT = STORE / "balance"
DIRECTIONS = tuple(YAW)
VERSION = "g1-balance-v2"
TRAIN = 1100000000
DEV = 1200000000
TEST = 1300000000
REPLICATION = 1400000000
_world = None


def play(task):
    case, pair, flip = task
    values = _world.trial(case, pair[::-1] if flip else pair)
    return values[::-1] if flip else values


def training_pair(task):
    """Replace a numerically invalid pair together. Evaluations remain strict."""
    case, pair, flip = task
    for attempt in range(3):
        trial = (
            case
            if not attempt
            else scenario(
                case.seed + 256 * attempt, case.skill, case.direction, mode=case.mode
            )
        )
        try:
            return play((trial, pair, flip)), attempt
        except FloatingPointError:
            print("Discarding invalid training pair", asdict(trial), flush=True)
            if attempt == 2:
                raise


def tasks(step, center, population):
    # Antithetic policy search. Both copies see the same load and motor delays.
    rng = np.random.default_rng(TRAIN + step)
    noise = rng.normal(size=(population, *SHAPE))
    sigma = max(0.035, 0.14 / (1 + step / 120))
    scenarios = []
    for i, perturbation in enumerate(noise):
        seed = TRAIN + step * 1000 + i
        if seed >= DEV:
            raise ValueError("Training seed range exhausted")
        if i % 8 in (0, 1, 2):
            case = scenario(
                seed, str(rng.choice(SKILLS[2:])), "front", mode="resistance"
            )
        else:
            case = scenario(
                seed,
                str(rng.choice(SKILLS)),
                str(rng.choice(DIRECTIONS)),
                mode="clean" if i % 8 == 7 else "moving",
            )
        pair = (center + sigma * perturbation, center - sigma * perturbation)
        scenarios.append((case, pair, bool(rng.integers(2))))
    return noise, scenarios


def update(weights, momentum, noise, rows, step):
    # Normalize each paired gain so a single severe fall cannot dominate a batch.
    costs = np.asarray([[r["cost"] for r in pair] for pair in rows])
    if not np.isfinite(costs).all() or len(costs) != len(noise):
        raise ValueError("Invalid training batch")
    advantage = np.tanh((costs[:, 1] - costs[:, 0]) / 0.4)
    gradient = np.einsum("i,ijkl->jkl", advantage, noise) / len(rows)
    momentum = 0.8 * momentum + 0.2 * gradient
    rate = 0.12 / np.sqrt(1 + step / 120)
    weights = np.clip(
        weights + rate * momentum / (0.04 + np.linalg.norm(momentum)), -1.5, 1.5
    )
    return weights, momentum


def panel(start, repeats):
    for k in range(repeats):
        for i, skill in enumerate(SKILLS):
            for j, side in enumerate(DIRECTIONS):
                seed = start + 100 * k + 10 * i + j
                yield scenario(seed, skill, side)
            yield scenario(seed + 1, skill, "front", mode="clean")
            if skill in SKILLS[2:]:
                for n in range(2, 6):
                    yield scenario(seed + n, skill, "front", mode="resistance")


def summarize(rows):
    if not rows:
        raise ValueError("Empty evaluation")
    return {
        "trials": len(rows),
        **{
            k: sum(r[k] for r in rows)
            for k in ("passed", "valid", "contact", "upright", "reached", "settled")
        },
        **{
            k: float(np.mean([r[k] for r in rows]))
            for k in (
                "tilt_deg",
                "drift_m",
                "rmse",
                "speed_ratio",
                "saturation",
                "cost",
            )
        },
    }


def compare(matches):
    # Resample entire cases, preserving both lane assignments in each draw.
    if len(matches) < 2 or len(matches) % 2:
        raise ValueError("Incomplete paired evaluation")
    seen = set()
    for a, b in zip(matches[::2], matches[1::2], strict=True):
        if a["case"] != b["case"] or (a["lane"], b["lane"]) != (0, 1):
            raise ValueError("Expected both lane assignments for each case")
        if a["case"]["seed"] in seen:
            raise ValueError("Duplicate case")
        seen.add(a["case"]["seed"])
    result = {}
    for key in ("loaded", "moving", "resistance", "clean"):
        modes = ("moving", "resistance") if key == "loaded" else (key,)
        group = [r for r in matches if r["case"]["mode"] in modes]
        base = [r["base"] for r in group]
        actor = [r["actor"] for r in group]
        row = {"base": summarize(base), "actor": summarize(actor)}
        rng = np.random.default_rng(744)
        for metric in ("passed", "tilt_deg", "drift_m", "cost"):
            values = (
                np.asarray(
                    [
                        float(a[metric]) - float(b[metric])
                        for a, b in zip(actor, base, strict=True)
                    ]
                )
                .reshape(-1, 2)
                .mean(axis=1)
            )
            draws = rng.choice(values, (4000, len(values))).mean(axis=1)
            row[metric + "_delta"] = {
                "mean": float(values.mean()),
                "interval95": np.quantile(draws, [0.025, 0.975]).tolist(),
            }
        result[key] = row
    return result


def independent_trials(pool, cases, weights):
    # Each controller gets its own rollout. Solver convergence can couple two
    # lanes numerically even when they have no physical contacts in common.
    jobs = [(case, (w, w), False) for case in cases for w in (ZERO, weights)]
    rows = pool.map_async(play, jobs, chunksize=1).get(timeout=1200)
    return [
        {"case": asdict(case), "lane": lane, "base": base[lane], "actor": actor[lane]}
        for case, base, actor in zip(cases, rows[::2], rows[1::2], strict=True)
        for lane in (0, 1)
    ]


def evaluate(pool, weights, step, *, final=False, replication=False):
    if final and replication:
        raise ValueError("Select one comparison")
    if replication:
        cases = list(panel(REPLICATION, 3))
    else:
        cases = list(panel(TEST, 6) if final else panel(DEV, 2))
    matches = independent_trials(pool, cases, weights)
    summary = compare(matches)
    result = {
        "version": VERSION,
        "step": step,
        "summary": summary,
        "matches": matches,
        "weights": weights.tolist(),
    }
    path = OUT / (
        "replication.json"
        if replication
        else "final.json"
        if final
        else f"dev_{step:06}.json"
    )
    write_json(path, result)
    print(path.name, step, json.dumps(summary), flush=True)
    return summary


def replicate(path, workers):
    """Run one frozen development checkpoint on fresh cases outside selection."""
    global _world
    result = json.loads(path.read_text())
    if result["version"] != VERSION or not eligible(compare(result["matches"])):
        raise ValueError("Expected a qualified development checkpoint")
    cases = [asdict(c) for c in panel(DEV, 2)]
    if [r["case"] for r in result["matches"][::2]] != cases:
        raise ValueError("Unexpected development cases")
    OUT.mkdir(exist_ok=True, parents=True)
    with (OUT / "replication.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (OUT / "replication.json").exists() or (STORE / "STOP").exists():
            return
        _world = BalanceWorld()
        with multiprocessing.get_context("fork").Pool(workers) as pool:
            evaluate(
                pool, np.array(result["weights"]), result["step"], replication=True
            )


def eligible(summary):
    clean, loaded = summary["clean"], summary["loaded"]
    base, actor = loaded["base"], loaded["actor"]
    return (
        clean["actor"]["passed"] >= clean["base"]["passed"]
        and clean["actor"]["contact"] == clean["base"]["contact"] == 0
        and all(
            group["actor"]["valid"] == group["base"]["valid"] == group["base"]["trials"]
            and all(
                group["actor"][metric] >= group["base"][metric]
                for metric in ("passed", "upright", "reached", "settled")
            )
            for group in (summary["moving"], summary["resistance"], clean)
        )
        and actor["rmse"] <= base["rmse"] + 0.01
        and loaded["cost_delta"]["interval95"][1] < 0
    )


def checkpoint(step, weights, momentum, best, active, population, signature):
    return {
        "step": step,
        "weights": weights.tolist(),
        "momentum": momentum.tolist(),
        "best": best,
        "active_seconds": active,
        "population": population,
        "trials": 2 * step * population,
        "control_ticks": 2 * step * population * TICKS,
        "contract": signature,
        "updated": int(time.time()),
    }


def train(workers=16, population=16, batches=None):
    global _world
    if (
        not 1 <= workers <= 128
        or not 8 <= population <= 256
        or (batches is not None and batches < 1)
    ):
        raise ValueError("Invalid worker count, population or number of batches")
    OUT.mkdir(exist_ok=True, parents=True)
    status = OUT / "status.json"
    with (OUT / "lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (STORE / "STOP").exists() or (OUT / "final.json").exists():
            return
        spec = {"name": VERSION, "robot": contract(), "ticks": TICKS}
        step, weights, momentum, best, active = 0, ZERO.copy(), ZERO.copy(), None, 0.0
        if status.exists():
            row = json.loads(status.read_text())
            if row["contract"] != spec or row["population"] != population:
                raise ValueError("Balance experiment or population changed")
            step, active, best = row["step"], row["active_seconds"], row["best"]
            weights, momentum = np.array(row["weights"]), np.array(row["momentum"])
        discarded = row.get("discarded_pairs", 0) if step else 0
        end = step + batches if batches is not None else None
        _world = BalanceWorld()
        print("Balance training from batch", step, flush=True)
        with multiprocessing.get_context("fork").Pool(workers) as pool:
            while not (STORE / "STOP").exists():
                if training_complete(STORE):
                    if best:
                        evaluate(
                            pool, np.array(best["weights"]), best["step"], final=True
                        )
                    else:
                        write_json(OUT / "final.json", {"step": step, "best": None})
                    return
                if end is not None and step >= end:
                    return
                start = time.monotonic()
                noise, jobs = tasks(step, weights, population)
                batch = pool.map_async(training_pair, jobs, chunksize=1).get(
                    timeout=1200
                )
                rows = [r for r, _ in batch]
                discarded += sum(n for _, n in batch)
                weights, momentum = update(weights, momentum, noise, rows, step)
                step += 1
                active += time.monotonic() - start
                if (
                    step >= 8 and not (OUT / "evaluation.json").exists()
                ) or step % 40 == 0:
                    summary = evaluate(pool, weights, step)
                    cost = summary["loaded"]["actor"]["cost"]
                    if eligible(summary) and (not best or cost < best["cost"]):
                        best = {"step": step, "cost": cost, "weights": weights.tolist()}
                    write_json(
                        OUT / "evaluation.json",
                        {"step": step, "summary": summary, "best": best},
                    )
                row = checkpoint(
                    step, weights, momentum, best, active, population, spec
                )
                row["recent"] = summarize([r for pair in rows for r in pair])
                row["discarded_pairs"] = discarded
                write_json(status, row)
                print(step, row["trials"], "trials", row["recent"], flush=True)


if __name__ == "__main__":
    from pathlib import Path

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--population", type=int, default=16)
    parser.add_argument("--batches", type=int)
    parser.add_argument("--replicate", type=Path)
    args = parser.parse_args()
    if args.replicate:
        if not 1 <= args.workers <= 128 or args.batches is not None:
            parser.error("Use --replicate with 1 to 128 workers and no batch limit")
        replicate(args.replicate, args.workers)
    else:
        train(args.workers, args.population, args.batches)
