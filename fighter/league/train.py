"""Train an independent selector against fixed and evolving opponents."""

import argparse
import fcntl
import json
import time
from collections import Counter

import numpy as np

from fighter.league import RUNS, TARGET_SECONDS, finished
from fighter.league.arena import ACTIONS, STORE, Opening, contract, exported
from fighter.league.rollouts import Bouts, aggregate, anchors


def write_json(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, sort_keys=True, allow_nan=False, indent=2) + "\n")
    tmp.replace(path)


def export(path, params):
    tmp = path.with_suffix(".part")
    with tmp.open("wb") as file:
        np.savez_compressed(
            file,
            contract=json.dumps(contract()),
            **{f"p{i}": p for i, p in enumerate(params)},
        )
    tmp.replace(path)


def adapt(learner, method, board):
    """Use only the last evaluated development snapshot to set exploration."""
    row = next(
        (v for k, v in board.get("latest", {}).items() if k.startswith(method + "/")),
        None,
    )
    if row is None:
        return {}
    counts = row["actions"]
    share = max(counts.values()) / sum(counts.values())
    stuck = share >= 0.95 and row["score"] <= board["constant"]["score"]
    change = {
        "player": row["player"],
        "score": row["score"],
        "dominant_share": share,
        "mode": "explore" if stuck else "standard",
    }
    if method == "ppo":
        learner.entropy = 0.065 if stuck else 0.017
        change["entropy"] = learner.entropy
    elif method == "doubleq":
        learner.floor = 0.20 if stuck else 0.09
        change["epsilon_floor"] = learner.floor
    else:
        change["second_choice_probability"] = 0.5 if stuck else 0.1
    return change


def lineup(fixed, policy, history, rng, count, step):
    rivals = {k: v for k, v in fixed.items() if k != "scripted"}
    rivals["self"] = policy
    pool = {"self": 0.22}
    for method in RUNS:
        files = sorted((STORE / method).glob("step_*.npz"))
        if files:
            pool[method] = 0.24 / len(RUNS)
            rivals[method] = exported(
                files[-1] if rng.random() < 0.5 else files[rng.integers(len(files))]
            )
    champion = STORE / "best.npz"
    if champion.exists():
        rivals["champion"] = exported(champion)
        pool["champion"] = 0.09
    archive = STORE / "counters.json"
    if archive.exists() and (counters := json.loads(archive.read_text())["archive"]):
        trial = counters[int(rng.integers(len(counters)))]
        rivals["counter"] = Opening(
            tuple(trial["moves"]), exported(STORE / (trial["parent"] + ".npz"))
        )
        pool["counter"] = 0.15
    # Keep a floor on sampling all fixed opponents, even those already beaten.
    mass = 1 - sum(pool.values())
    hardness = {
        k: 0.10 + (1 - history.get(k, 0.5)) ** 2 for k in rivals if k not in pool
    }
    pool.update({k: mass * h / sum(hardness.values()) for k, h in hardness.items()})
    picks = rng.choice(list(pool), size=count // 2, p=list(pool.values()))
    return [
        (str(name), rivals[name], 1_000_000 + step * 1000 + i, side)
        for i, name in enumerate(picks)
        for side in range(2)
    ]


def train(method, workers, batch, hours):
    out = STORE / method
    out.mkdir(parents=True, exist_ok=True)
    lock = (out / "lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    if finished(STORE, method, hours * 3600) or (STORE / "STOP").exists():
        return
    pool = Bouts(workers)
    try:
        import torch

        from fighter.league.learn import METHODS, weights

        torch.set_num_threads(1)
        seed = 17291 + RUNS.index(method) * 10_000_000
        torch.manual_seed(seed)
        fixed = anchors()
        learner = METHODS[method](fixed["reference"])
        step = decisions = bouts = ticks = 0
        elapsed = 0.0
        history = {}
        resume = out / "resume.pt"
        if resume.exists():
            ck = torch.load(resume, weights_only=True, map_location="cpu")
            if ck["contract"] != contract() or ck["method"] != method:
                raise ValueError("Incompatible checkpoint")
            learner.restore(ck["learner"])
            torch.set_rng_state(ck["rng"])
            history = ck["history"]
            step, decisions, bouts, ticks, elapsed = ck["counters"]
            del ck
            # A crash can land between the last durable checkpoint and the
            # completion marker. Finish that export without redoing the run.
            if elapsed >= hours * 3600:
                export(out / f"step_{step:06}.npz", weights(learner.actor))
                completed = {
                    "method": method,
                    "step": step,
                    "decisions": decisions,
                    "bouts": bouts,
                    "ticks": ticks,
                    "active_seconds": elapsed,
                    "target_seconds": hours * 3600,
                    "updated": int(time.time()),
                }
                write_json(out / "status.json", completed)
                write_json(out / "complete.json", completed)
                return
        print(
            f"Starting {method} from batch {step} at {elapsed:.1f} active seconds",
            flush=True,
        )
        while elapsed < hours * 3600 and not (STORE / "STOP").exists():
            start = time.monotonic()
            board = STORE / "board.json"
            tuning = (
                adapt(learner, method, json.loads(board.read_text()))
                if board.exists()
                else {}
            )
            rng = np.random.default_rng(seed + step)
            actor = weights(learner.actor)
            paired = method == "paired"
            rivals = lineup(
                fixed, actor, history, rng, batch // 2 if paired else batch, step
            )
            eps = learner.explore(decisions)
            if paired:
                # Alternate one action at a shared decision in two otherwise
                # identical simulations. Oversample the opening exchange.
                tasks = []
                for r in rivals:
                    pivot = (
                        1
                        if rng.random() < tuning.get("second_choice_probability", 0.1)
                        else int(rng.integers(8))
                    )
                    alternative = (pivot, int(rng.integers(1, len(ACTIONS))))
                    tasks.extend(((actor, *r, 0.0), (actor, *r, alternative)))
            else:
                tasks = [(actor, *r, eps) for r in rivals]
            episodes, records = zip(*pool.play(tasks), strict=True)
            metrics = learner.update(episodes)
            rated = records[::2] if paired else records
            for name in sorted({r["rival"] for r in rated}):
                score = aggregate([r for r in rated if r["rival"] == name])["score"]
                history[name] = 0.90 * history.get(name, 0.5) + 0.10 * score
            step += 1
            bouts += len(records)
            ticks += sum(r["ticks"] for r in records)
            decisions += sum(map(len, episodes))
            before = elapsed
            elapsed += time.monotonic() - start
            final = elapsed >= hours * 3600
            keep = step == 1 or int(elapsed // 1200) > int(before // 1200) or final
            # At this throughput a full replay buffer is ~57 MB. Bound write volume.
            if (
                keep
                or step <= 3
                or int(elapsed // 180) > int(before // 180)
                or (STORE / "STOP").exists()
            ):
                temp = resume.with_suffix(".part")
                torch.save(
                    {
                        "contract": contract(),
                        "method": method,
                        "history": history,
                        "counters": (step, decisions, bouts, ticks, elapsed),
                        "rng": torch.get_rng_state(),
                        "learner": learner.save(),
                    },
                    temp,
                )
                temp.replace(resume)
            if keep:
                export(out / f"step_{step:06}.npz", weights(learner.actor))
            counts = Counter(a for r in records for a in r["actions"])
            entry = {
                "method": method,
                "updated": int(time.time()),
                "active_seconds": round(elapsed, 2),
                "target_seconds": hours * 3600,
                "step": step,
                "decisions": decisions,
                "bouts": bouts,
                "ticks": ticks,
                "exploration": eps,
                "tuning": tuning,
                "counter_bouts": sum(r["rival"] == "counter" for r in records),
                "training_batch": aggregate(records),
                "opponent_scores": history,
                "actions": {a: counts[i] for i, a in enumerate(ACTIONS)},
                "metrics": metrics,
            }
            write_json(out / "status.json", entry)
            print(json.dumps(entry, allow_nan=False), flush=True)
            if final:
                write_json(out / "complete.json", entry)
    finally:
        pool.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("method", choices=RUNS)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--batch", type=int, default=36)
    args = parser.parse_args()
    if args.method == "paired" and args.batch % 4:
        parser.error("Paired comparisons require batches divisible by four")
    if args.batch < 2 or args.batch % 2 or args.batch > 2000 or args.workers < 1:
        parser.error("Use a positive worker count and an even batch from 2 to 2000")
    train(args.method, args.workers, args.batch, TARGET_SECONDS // 3600)
