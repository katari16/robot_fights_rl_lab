"""Search for short counters to the current champion on training-only starts."""

import fcntl
import json
import time
from itertools import product

import numpy as np

from fighter.league import training_complete
from fighter.league.arena import ACTIONS, STORE, Opening, exported
from fighter.league.rollouts import Bouts, aggregate
from fighter.league.train import write_json


def proposals(generation, previous):
    """Keep promising sequences, test nearby variations and try unrelated ones."""
    if not generation:
        return list(product(range(len(ACTIONS)), repeat=2))
    rng = np.random.default_rng(1284 + generation)
    candidates = {}
    parents = [tuple(row["moves"]) for row in previous["verify"]]
    for moves in parents:
        candidates[moves] = None
        for _ in range(3):
            child = list(moves)
            if len(child) < 5 and rng.random() < 0.55:
                child.insert(
                    int(rng.integers(len(child) + 1)), int(rng.integers(len(ACTIONS)))
                )
            else:
                index = int(rng.integers(len(child)))
                child[index] = (
                    child[index] + int(rng.integers(1, len(ACTIONS)))
                ) % len(ACTIONS)
            candidates[tuple(child)] = None
    while len(candidates) < 25:
        moves = tuple(rng.integers(len(ACTIONS), size=int(rng.integers(2, 6))).tolist())
        candidates[moves] = None
    return list(candidates)


def rank(rows):
    return sorted(
        rows,
        key=lambda s: (
            s["score"],
            s["points_per_bout"] - s["conceded_per_bout"],
            -s["fall_rate"],
            s["points_per_bout"],
        ),
        reverse=True,
    )


def qualify(row):
    # All starts include the reverse side. A draw-only opening cannot qualify.
    return (
        row["score"] > 0.5
        and row["points_per_bout"] > row["conceded_per_bout"]
        and row["fall_rate"] == 0
        and row["ring_outs"] == 0
    )


def panel(pool, moves, champion, seeds):
    if (STORE / "STOP").exists():
        raise SystemExit
    tasks = [
        (Opening(sequence, champion), "champion", champion, seed, side)
        for sequence in moves
        for seed in seeds
        for side in range(2)
    ]
    records = [r for _, r in pool.play(tasks)]
    size = len(seeds) * 2
    table = []
    for i, sequence in enumerate(moves):
        group = records[i * size : (i + 1) * size]
        table.append(
            {
                "moves": list(sequence),
                "skills": [ACTIONS[a] for a in sequence],
                **aggregate(group),
                "ring_outs": sum(r["ring_out"] for r in group),
            }
        )
    return rank(table), records


def generation(pool, board):
    folder = STORE / "search"
    folder.mkdir(exist_ok=True)
    records = sorted(folder.glob("round_*.json"))
    previous = json.loads(records[-1].read_text()) if records else {}
    index = len(records)
    parent = board["leader"]
    if parent == "reference":
        return
    champion = exported(STORE / (parent + ".npz"))
    # Advance only after both panels finish. A restart can repeat the in-flight
    # search but never mixes two different champions within one generation.
    base = 400_000 + index * 100
    moves = proposals(index, previous)
    screen, raw = panel(pool, moves, champion, range(base, base + 4))
    write_json(
        folder / f"screen_{index:04}.json",
        {"parent": parent, "screen": screen, "order": moves, "matches": raw},
    )
    print("screen", index, parent, screen[:3], flush=True)
    finalists = [tuple(row["moves"]) for row in screen[:4]]
    verify, raw = panel(pool, finalists, champion, range(base + 10, base + 26))
    accepted = [r for r in verify if qualify(r)]
    write_json(
        folder / f"verify_{index:04}.json",
        {"parent": parent, "order": finalists, "matches": raw},
    )
    result = {
        "generation": index,
        "parent": parent,
        "screen": screen,
        "verify": verify,
        "accepted": accepted,
        "finished": int(time.time()),
        "bouts": len(moves) * 8 + len(finalists) * 32,
    }
    write_json(folder / f"round_{index:04}.json", result)
    print("verified", index, verify, flush=True)
    return result


def sync_archive():
    # Rebuild from durable rounds after an interruption. Keep up to eight
    # distinct counters. Their original follow-up selectors remain immutable.
    counters = {}
    files = sorted((STORE / "search").glob("round_*.json"))
    for path in files:
        result = json.loads(path.read_text())
        for row in reversed(result["accepted"]):
            key = tuple(row["moves"])
            counters.pop(key, None)
            counters[key] = {
                **row,
                "parent": result["parent"],
                "generation": result["generation"],
            }
    if files:
        write_json(
            STORE / "counters.json",
            {
                "rounds": len(files),
                "finished": result["finished"],
                "last_parent": result["parent"],
                "last_verified": result["verify"],
                "archive": list(counters.values())[-8:],
            },
        )


def main():
    lock = (STORE / "search.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    if (STORE / "STOP").exists() or training_complete(STORE):
        return
    sync_archive()
    board = json.loads((STORE / "board.json").read_text())
    if board["leader"] == "reference":
        return
    pool = Bouts(32)
    try:
        generation(pool, board)
        sync_archive()
    finally:
        pool.close()


if __name__ == "__main__":
    main()
