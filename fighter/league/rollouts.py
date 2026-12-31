"""Independent MuJoCo bouts. Share the immutable model and ONNX weights by fork."""

import multiprocessing
import time
from functools import lru_cache

from fighter.league.arena import ACTIONS, PREVIOUS, REFERENCE, bout, make_arena

_arena = None


@lru_cache(maxsize=1)
def anchors():
    from fighter.checkpoint import load

    out = {}
    for name, path in (("reference", REFERENCE), ("previous", PREVIOUS)):
        actor = load(path, ACTIONS).policy
        out[name] = tuple(
            t.detach().cpu().numpy().copy()
            for m in (actor.mlp_extractor.policy_net, actor.action_net)
            for t in m.parameters()
        )
    out.update({s: i for i, s in enumerate(ACTIONS) if i >= 2})
    out.update(random=None, scripted=None)
    return out


def _play(task):
    return bout(_arena, *task)


class Bouts:
    def __init__(self, workers, *, arena=None):
        global _arena
        # Construct only the single-threaded CPU world here. Never fork CUDA.
        if arena is not None and arena.world.backend != "mujoco":
            raise ValueError("Forked rollouts require the CPU MuJoCo backend")
        _arena = make_arena() if arena is None else arena
        self.pool = multiprocessing.get_context("fork").Pool(workers)

    def play(self, tasks):
        return self.pool.map_async(_play, tasks, chunksize=1).get(timeout=1200)

    def close(self):
        self.pool.terminate()
        self.pool.join()


def aggregate(records):
    n = len(records)
    return {
        "bouts": n,
        "wins": sum(r["outcome"] > 0 for r in records),
        "draws": sum(r["outcome"] == 0 for r in records),
        "losses": sum(r["outcome"] < 0 for r in records),
        "score": sum((1 + r["outcome"]) * 0.5 for r in records) / n,
        "fall_rate": sum(r["fell"] for r in records) / n,
        "points_per_bout": sum(r["points"] for r in records) / n,
        "conceded_per_bout": sum(r["against"] for r in records) / n,
    }


if __name__ == "__main__":
    import json

    from fighter.league.arena import RIVALS, STORE

    STORE.mkdir(parents=True, exist_ok=True)
    pool = Bouts(12)
    start = time.monotonic()
    try:
        rivals = anchors()
        cases = [
            (rivals["reference"], name, rivals[name], seed, side, 0.0)
            for name in RIVALS
            if name != "reference"
            for seed in range(51001, 51005)
            for side in range(2)
        ]
        results = [r for _, r in pool.play(cases)]
        report = {
            "summary": aggregate(results),
            "matches": results,
            "seconds": time.monotonic() - start,
        }
        (STORE / "reference.json").write_text(json.dumps(report, indent=2) + "\n")
        print(report["summary"], report["seconds"])
    finally:
        pool.close()
