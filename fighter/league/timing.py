"""Train the timing of one approach after the opening exchange in simulation."""

import argparse
import fcntl
import hashlib
import json
import multiprocessing
import time

import numpy as np

from fighter.league import footwork as f
from fighter.league import training_complete
from fighter.league.arena import STORE, bout, contract, exported, forward
from fighter.league.benchmark import paired
from fighter.league.rollouts import aggregate, anchors
from fighter.league.train import write_json

OUT = STORE / "timing"
# Keep the original move, pause without stepping, or approach after N holds.
OPTIONS = ("original", "pause3", "step0", "step5", "step8", "step11", "step14")
START = 610_000_000
EVALUATION = 720_000_000
PARENT = STORE / (f.PARENT + ".npz")
_env = None
_parent = None


class Approach:
    """Choose once from current state. Every hold lasts one legal decision tick."""

    def __init__(self, policy, shift=0):
        self.policy = policy
        self.shift = shift
        self.choice = None
        self.pending = False

    def __call__(self, x, scores, index):
        original = int(scores.argmax())
        if index == 1:
            choice = (int(forward(self.policy, x).argmax()) + self.shift) % len(OPTIONS)
            self.choice = choice
            self.pending = choice != 0
        if not self.pending:
            return original
        if self.choice == 1:
            self.pending = index <= 3
            return 0 if index <= 3 else original
        delay = int(OPTIONS[self.choice][4:])
        if x[183] < 0.60 or abs(x[184]) > 0.35:
            self.pending = False
            return original
        if index <= delay:
            return 0
        self.pending = False
        return f.STEP


def play(task):
    policy, shift, rival, opponent, seed, side = task
    actor = Approach(policy, shift) if policy is not None else None
    other = None
    if rival == "self":
        other = Approach(opponent)
        opponent = _parent
    elif rival == "delayed":

        def other(x, scores, index):
            return f.decision("wait8", x, scores, index)

        opponent = _parent
    elif rival == "parent":
        opponent = _parent
    _env.two_sided = other is not None
    rows, record = bout(
        _env,
        _parent,
        rival,
        opponent,
        seed,
        side,
        decide=actor,
        opponent_decide=other,
    )
    choice = actor.choice if actor else None
    record["choice"] = OPTIONS[choice] if choice is not None else None
    record["stepped"] = f.STEP in record["actions"]
    # One contextual decision. Both simulations share the full opening.
    sample = (
        []
        if choice is None
        else [
            (
                rows[1][0],
                choice,
                sum(row[2] for row in rows[1:]),
                sum(row[3] for row in rows[1:]),
            )
        ]
    )
    return sample, record


def tasks(actor, fixed, batch, step):
    rng = np.random.default_rng(9548 + step)
    opponents = {
        "self": actor,
        "delayed": None,
        "parent": None,
        **{
            k: fixed[k]
            for k in ("previous", "left_punch", "right_punch", "right_kick", "random")
        },
    }
    for i in range(batch // 4):
        name = str(
            rng.choice(
                list(opponents), p=[0.25, 0.20, 0.15, 0.12, 0.10, 0.05, 0.08, 0.05]
            )
        )
        for side in range(2):
            shift = int(rng.integers(1, len(OPTIONS)))
            for alt in (0, shift):
                yield actor, alt, name, opponents[name], START + 100 * step + i, side


def signature(parent=PARENT):
    return {
        "options": list(OPTIONS),
        "league": contract(),
        "selector": hashlib.sha256(parent.read_bytes()).hexdigest(),
        "step": hashlib.sha256(f.reference(*f.SEGMENT).tobytes()).hexdigest(),
    }


def save_policy(path, policy, spec):
    tmp = path.with_suffix(".tmp")
    with tmp.open("wb") as stream:
        np.savez_compressed(
            stream,
            timing=json.dumps(spec),
            **{f"p{i}": value for i, value in enumerate(policy)},
        )
    tmp.replace(path)


def load_policy(path, spec):
    with np.load(path, allow_pickle=False) as archive:
        if json.loads(str(archive["timing"])) != spec:
            raise ValueError("Incompatible footwork policy")
        params = tuple(archive[f"p{i}"].copy() for i in range(6))
    expected = (
        (128, spec["league"]["width"]),
        (128,),
        (128, 128),
        (128,),
        (len(OPTIONS), 128),
        (len(OPTIONS),),
    )
    if any(
        w.shape != shape or w.dtype != np.float32 or not np.isfinite(w).all()
        for w, shape in zip(params, expected, strict=True)
    ):
        raise ValueError("Invalid timing parameters")
    return params


def summary(rows):
    return {
        **aggregate(rows),
        "steps": sum(r["stepped"] for r in rows),
        "ring_outs": sum(r["ring_out"] for r in rows),
    }


def promote(challenger, incumbent, base):
    """Treat repeated screening as development, never as the final holdout."""
    return (
        not any(r["fell"] or r["ring_out"] for r in challenger)
        and paired(challenger, incumbent)["interval95"][0] > 0
        and paired(challenger, base)["interval95"][0] > 0
    )


def evaluation_opponents(fixed):
    return {
        "delayed": None,
        "parent": None,
        "previous": fixed["previous"],
        "left_punch": fixed["left_punch"],
        "right_kick": fixed["right_kick"],
    }


def evaluate(pool, fixed, actor, step, spec, experiment):
    out = experiment.OUT
    opponents = experiment.evaluation_opponents(fixed)
    latest = out / "evaluation.json"
    previous = json.loads(latest.read_text()) if latest.exists() else {}
    best = previous.get("best_step", 0)
    players = {"base": None, "candidate": actor}
    if best:
        players["incumbent"] = load_policy(out / f"step_{best:06}.npz", spec)
    block = experiment.EVALUATION + step * 20
    rows = {name: [] for name in players}
    for rival, weights in opponents.items():
        if (STORE / "STOP").exists():
            return
        jobs = [
            (p, 0, rival, weights, seed, side)
            for p in players.values()
            for seed in range(block, block + 12)
            for side in range(2)
        ]
        results = pool.map_async(experiment.play, jobs, chunksize=1).get(timeout=1200)
        # A long evaluation still reports progress to the trainer watchdog.
        (out / "status.json").touch(exist_ok=True)
        for i, name in enumerate(players):
            rows[name].extend(r for _, r in results[24 * i : 24 * (i + 1)])
    candidate, base = rows["candidate"], rows["base"]
    incumbent = rows.get("incumbent", base)
    accept = promote(candidate, incumbent, base)
    result = {
        "step": step,
        "incumbent": best,
        "best_step": step if accept else best,
        "promoted": accept,
        "vs_base": paired(candidate, base),
        "vs_incumbent": paired(candidate, incumbent),
        "results": {k: summary(v) for k, v in rows.items()},
        "by_opponent": {
            rival: {
                k: summary([r for r in v if r["rival"] == rival])
                for k, v in rows.items()
            }
            for rival in opponents
        },
    }
    write_json(out / f"eval_{step:06}.json", {"summary": result, "matches": rows})
    write_json(latest, result)
    print(
        "Timing check",
        step,
        result["vs_base"],
        "retained",
        result["best_step"],
        flush=True,
    )


def train(workers=24, batch=24, batches=None, *, experiment=None):
    if experiment is None:
        import sys

        experiment = sys.modules[__name__]
    out = experiment.OUT
    if batch % 4 or batch < 4 or batch > 400 or workers < 1:
        raise ValueError(
            "Use positive workers and batches of 4 to 400, divisible by four"
        )
    out.mkdir(parents=True, exist_ok=True)
    with (out / "lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (STORE / "STOP").exists() or training_complete(STORE):
            return
        run(workers, batch, batches, experiment)


def setup():
    global _env, _parent
    f.qualified()
    _env = f.arena()
    _parent = exported(PARENT)
    return signature()


def run(workers, batch, batches, experiment):
    out = experiment.OUT
    spec = experiment.setup()
    with multiprocessing.get_context("fork").Pool(workers) as pool:
        import torch

        from fighter.league.learn import Paired, weights

        torch.set_num_threads(1)
        torch.manual_seed(31243)
        fixed = anchors()
        learner = Paired(None, choices=len(OPTIONS), initial=0)
        resume = out / "resume.pt"
        step = bouts = comparisons = 0
        elapsed = 0.0
        if resume.exists():
            ck = torch.load(resume, map_location="cpu", weights_only=True)
            if ck["spec"] != spec:
                raise ValueError("Timing experiment changed")
            learner.restore(ck["learner"])
            torch.set_rng_state(ck["rng"])
            step, bouts, comparisons, elapsed = ck["counters"]
            del ck
        print(out.name, "training from batch", step, flush=True)
        end = step + batches if batches is not None else None
        while not (STORE / "STOP").exists() and not training_complete(STORE):
            if step and (step == 12 or step % 100 == 0):
                evaluation = out / "evaluation.json"
                if (
                    not evaluation.exists()
                    or json.loads(evaluation.read_text())["step"] < step
                ):
                    actor = weights(learner.actor)
                    save_policy(out / f"step_{step:06}.npz", actor, spec)
                    evaluate(pool, fixed, actor, step, spec, experiment)
                    continue
            if end is not None and step >= end:
                break
            start = time.monotonic()
            jobs = list(experiment.tasks(weights(learner.actor), fixed, batch, step))
            results = pool.map_async(experiment.play, jobs, chunksize=1).get(
                timeout=1200
            )
            episodes, matches = zip(*results, strict=True)
            metrics = learner.update(episodes)
            comparisons += metrics["comparisons"]
            step += 1
            bouts += len(matches)
            elapsed += time.monotonic() - start
            status = {
                "step": step,
                "bouts": bouts,
                "comparisons": comparisons,
                "active_seconds": round(elapsed, 2),
                "updated": int(time.time()),
                "recent": summary(matches[::2]),
                "metrics": metrics,
            }
            if (
                step <= 3
                or step % 5 == 0
                or step == 12
                or step == end
                or (STORE / "STOP").exists()
                or training_complete(STORE)
            ):
                tmp = resume.with_suffix(".part")
                torch.save(
                    {
                        "spec": spec,
                        "learner": learner.save(),
                        "rng": torch.get_rng_state(),
                        "counters": (step, bouts, comparisons, elapsed),
                    },
                    tmp,
                )
                tmp.replace(resume)
            write_json(out / "status.json", status)
            print(json.dumps(status), flush=True)


def main(experiment=None):
    parser = argparse.ArgumentParser(
        description=experiment.__doc__ if experiment else __doc__
    )
    parser.add_argument("--workers", type=int, default=24)
    parser.add_argument("--batch", type=int, default=24)
    parser.add_argument("--batches", type=int)
    args = parser.parse_args()
    train(args.workers, args.batch, args.batches, experiment=experiment)


if __name__ == "__main__":
    main()
