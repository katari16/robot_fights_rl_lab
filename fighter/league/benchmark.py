"""Paired development league, independent final test and mjlab cross-check."""

import argparse
import fcntl
import json
import shutil
import time
from itertools import combinations

import numpy as np

from fighter.league import RUNS
from fighter.league.arena import (
    ACTIONS,
    RIVALS,
    STORE,
    bout,
    constant,
    exported,
    make_arena,
)
from fighter.league.rollouts import Bouts, aggregate, anchors
from fighter.league.train import write_json

OPPONENTS = RIVALS[1:]
DEV = range(52001, 52013)
FINAL = range(82001, 82065)


def paired(candidate, reference):
    """Resample whole seeds together, preserving sides and opponents."""

    def grouped(rows):
        result = {(r["seed"], r["rival"], r["side"]): r["outcome"] for r in rows}
        if len(result) != len(rows):
            raise ValueError("Duplicate fixture")
        return result

    a, b = grouped(candidate), grouped(reference)
    if a.keys() != b.keys() or not a:
        raise ValueError("Mismatched fixtures")
    seeds = sorted({key[0] for key in a})
    diffs = np.array(
        [np.mean([0.5 * (a[k] - b[k]) for k in a if k[0] == s]) for s in seeds]
    )
    samples = np.random.default_rng(1083).choice(diffs, (5000, len(diffs))).mean(axis=1)
    return {
        "delta": float(diffs.mean()),
        "interval95": np.quantile(samples, [0.025, 0.975]).tolist(),
        "seeds": len(seeds),
    }


def selector(name):
    if name.startswith(tuple(m + "/" for m in RUNS)):
        return exported(STORE / (name + ".npz"))
    fixed = anchors()
    if name == "reference":
        return fixed[name]
    if name in ACTIONS[2:]:
        return constant(name)
    raise ValueError(name)


def report(player, records, base):
    summary = aggregate(records)
    summary.update(
        player=player,
        by_opponent={
            name: aggregate([r for r in records if r["rival"] == name])
            for name in sorted({r["rival"] for r in records})
        },
        actions=dict(
            zip(
                ACTIONS,
                np.bincount(
                    [a for r in records for a in r["actions"]], minlength=len(ACTIONS)
                ).tolist(),
                strict=True,
            )
        ),
        ring_out_rate=sum(r["ring_out"] for r in records) / len(records),
    )
    if base:
        summary["vs_reference"] = paired(records, base)
    return summary


def eligible(summary, ref):
    return (
        summary["score"] > ref["score"]
        and summary["fall_rate"] <= ref["fall_rate"] + 0.01
        and summary["ring_out_rate"] <= ref["ring_out_rate"] + 0.01
        and summary["points_per_bout"] >= ref["points_per_bout"] * 0.90
    )


def latest():
    return [
        str(paths[-1].relative_to(STORE).with_suffix(""))
        for m in RUNS
        if (paths := sorted((STORE / m).glob("step_*.npz")))
    ]


def read(path):
    return json.loads(path.read_text())


class Evaluator:
    def __init__(self, backend, workers):
        self.backend = backend
        self.pool = Bouts(workers) if backend == "mujoco" else None
        self.env = None if self.pool else make_arena("mjlab")
        self.rivals = anchors()

    def evaluate(self, phase, players, seeds, opponents=OPPONENTS):
        folder = STORE / phase
        folder.mkdir(parents=True, exist_ok=True)
        result = {}
        base = None
        for name in dict.fromkeys(["reference", *players]):
            if (STORE / "STOP").exists():
                raise SystemExit
            file = folder / (name.replace("/", "_") + ".json")
            if not file.exists():
                policy = selector(name)
                tasks = [
                    (policy, r, self.rivals[r], seed, side)
                    for r in opponents
                    for seed in seeds
                    for side in range(2)
                ]
                if self.pool:
                    records = [r for _, r in self.pool.play(tasks)]
                else:
                    records = []
                    for task in tasks:
                        if (STORE / "STOP").exists():
                            raise SystemExit
                        records.append(bout(self.env, *task)[1])
                        print(phase, name, len(records), "/", len(tasks), flush=True)
                write_json(
                    file,
                    {
                        "backend": self.backend,
                        "time": int(time.time()),
                        "summary": report(name, records, base),
                        "matches": records,
                    },
                )
            record = read(file)
            if name == "reference":
                base = record["matches"]
            summary = record["summary"]
            print(
                phase,
                name,
                summary["score"],
                summary["wins"],
                summary["draws"],
                summary["losses"],
                flush=True,
            )
            result[name] = summary
        return result

    def development(self, final):
        # Include simple constant policies as baselines for skill collapse.
        table = self.evaluate("dev", [*ACTIONS[2:], *latest()], DEV)
        self.rank(table, final)

    def crossplay(self, board, final):
        """One physical bout yields both players' results. Matchups never select the leader."""
        players = [board["best"][m]["player"] for m in RUNS]
        stage = "crossplay_final" if final else "crossplay"
        folder = STORE / stage
        folder.mkdir(parents=True, exist_ok=True)
        seeds = range(93001, 93033) if final else range(63001, 63009)
        pairs = []
        for a, b in combinations(players, 2):
            if (STORE / "STOP").exists():
                raise SystemExit
            file = folder / (f"{a}_vs_{b}".replace("/", "_") + ".json")
            if not file.exists():
                first, second = selector(a), selector(b)
                tasks = [
                    (first, b, second, seed, side)
                    for seed in seeds
                    for side in range(2)
                ]
                records = [r for _, r in self.pool.play(tasks)]
                write_json(
                    file,
                    {
                        "first": a,
                        "second": b,
                        "matches": records,
                        "summary": aggregate(records),
                    },
                )
            pair = read(file)
            pairs.append({"first": a, "second": b, **pair["summary"]})
        write_json(STORE / (stage + ".json"), pairs)
        print(stage, pairs, flush=True)

    def rank(self, table, final):
        ref = table["reference"]
        for path in (STORE / "dev").glob("*.json"):
            s = read(path)["summary"]
            table[s["player"]] = s
        best = {}
        for method in RUNS:
            candidates = [s for p, s in table.items() if p.startswith(method + "/")]
            if candidates:
                viable = [s for s in candidates if eligible(s, ref)]
                best[method] = max(
                    viable or candidates,
                    key=lambda s: (
                        s["score"],
                        s["points_per_bout"] - s["conceded_per_bout"],
                    ),
                )
        viable = [s for s in best.values() if eligible(s, ref)]
        leader = max(
            viable,
            key=lambda s: (s["score"], s["points_per_bout"] - s["conceded_per_bout"]),
            default=ref,
        )
        if leader != ref:
            temp = STORE / "best.part"
            shutil.copyfile(STORE / (leader["player"] + ".npz"), temp)
            temp.replace(STORE / "best.npz")
        constant = max(ACTIONS[2:], key=lambda p: table[p]["score"])
        evaluated = {
            max((p for p in table if p.startswith(m + "/")), default="") for m in RUNS
        }
        board = {
            "reference": ref,
            "best": best,
            "leader": leader["player"],
            "constant": table[constant],
            "latest": {p: s for p, s in table.items() if p in evaluated},
            "evaluated": len(table),
        }
        write_json(STORE / "board.json", board)
        if not final:
            self.crossplay(board, False)
        if final:
            # Freeze selection before opening the held-out seeds. Never feed their
            # outcomes back into development or the training opponent sampler.
            selection = STORE / "selection.json"
            if not selection.exists():
                write_json(selection, board)
            board = read(selection)
            self.crossplay(board, True)
            chosen = [s["player"] for s in board["best"].values()]
            results = self.evaluate(
                "final", [*chosen, board["constant"]["player"]], FINAL
            )
            winner = board["leader"]
            ok = winner != "reference" and eligible(
                results[winner], results["reference"]
            )
            if ok:
                entry = results[winner]
                c = board["constant"]["player"]
                entry["vs_constant"] = paired(
                    read(STORE / "final" / (winner.replace("/", "_") + ".json"))[
                        "matches"
                    ],
                    read(STORE / "final" / (c + ".json"))["matches"],
                )
                ok = (
                    entry["vs_reference"]["interval95"][0] > 0
                    and entry["vs_constant"]["interval95"][0] > 0
                )
            write_json(
                STORE / "final.json",
                {"selected": winner, "passes_cpu_gate": ok, "results": results},
            )

    def gpu(self, final):
        if final:
            board = read(STORE / "selection.json")
            players = [s["player"] for s in board["best"].values()]
            players.append(board["constant"]["player"])
            table = self.evaluate("mjlab_final", players, range(92001, 92005))
            write_json(STORE / "mjlab_final.json", {"results": table})
        else:
            board = STORE / "board.json"
            players = (
                [s["player"] for s in read(board)["best"].values()]
                if board.exists()
                else latest()
            )
            if board.exists():
                players.append(read(board)["constant"]["player"])
            table = self.evaluate(
                "mjlab_dev", players, range(62001, 62003), ("scripted", "previous")
            )
            write_json(STORE / "mjlab.json", {"results": table})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", action="store_true")
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()
    name = "mjlab" if args.gpu else "dev"
    lock = (STORE / (name + ".lock")).open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    final = all((STORE / m / "complete.json").exists() for m in RUNS)
    if args.gpu and final and not (STORE / "selection.json").exists():
        return
    if len(latest()) != len(RUNS) or (STORE / "STOP").exists():
        return
    ev = Evaluator("mjlab" if args.gpu else "mujoco", args.workers)
    try:
        if args.gpu:
            ev.gpu(final)
        else:
            ev.development(final)
    finally:
        if ev.pool:
            ev.pool.close()


if __name__ == "__main__":
    main()
