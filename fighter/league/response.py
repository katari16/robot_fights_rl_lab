"""Fit a small reactive selector in simulation and check it on independent starts."""

import argparse
import fcntl
import hashlib
import json

from fighter.league.arena import ACTIONS, STORE, constant, exported
from fighter.league.benchmark import OPPONENTS, paired, report
from fighter.league.rollouts import Bouts, aggregate, anchors
from fighter.league.train import export, write_json

# State offsets in g1-duel-state-v1, measured in the controlled pelvis frame.
OPPONENT_SKILL = 176
FORWARD_DISTANCE = 183
SCREEN = range(340011, 340027)
CHECK = range(340101, 340117)
REPLICATION = range(341001, 341065)
THRESHOLDS = (-5.0, 0.3, 0.5, 0.65)


def response(threshold):
    """Compile the two conditions into a regular viewer-compatible tanh network."""
    first, bias, second, bias2, head, output = constant("left_punch")
    first[0, OPPONENT_SKILL + ACTIONS.index("right_kick")] = 4
    bias[0] = -2
    first[1, FORWARD_DISTANCE] = 10
    bias[1] = -10 * threshold
    second[0, :2] = 4
    bias2[0] = -3.6
    head[ACTIONS.index("right_punch"), 0] = 2
    return first, bias, second, bias2, head, output


def play(pool, players, opponents, seeds):
    if (STORE / "STOP").exists():
        raise SystemExit
    rivals = anchors()
    tasks = [
        (weights, rival, rivals[rival], seed, side)
        for weights in players.values()
        for rival in opponents
        for seed in seeds
        for side in range(2)
    ]
    rows = [record for _, record in pool.play(tasks)]
    size = len(opponents) * len(seeds) * 2
    return {key: rows[i * size : (i + 1) * size] for i, key in enumerate(players)}


def experiment(pool):
    """Choose a threshold on kick bouts only. Never read the main league holdout."""
    candidates = {str(v): response(v) for v in THRESHOLDS}
    baseline = constant("left_punch")
    screen = play(pool, {"left": baseline, **candidates}, ["right_kick"], SCREEN)
    scores = {k: aggregate(v) for k, v in screen.items()}
    chosen = max(candidates, key=lambda k: scores[k]["score"])
    print("Selected", chosen, scores[chosen], flush=True)
    write_json(STORE / "response_screen.json", {"chosen": chosen, "matches": screen})
    players = {"left_punch": baseline, "response": candidates[chosen]}
    rows = play(pool, players, OPPONENTS, CHECK)
    check = {name: report(name, records, None) for name, records in rows.items()}
    delta = paired(rows["response"], rows["left_punch"])
    summary = {
        "threshold": float(chosen),
        "screen": scores,
        "check": check,
        "paired": delta,
    }
    print("Independent check", delta, flush=True)
    write_json(STORE / "response_matches.json", rows)
    export(STORE / "response.npz", players["response"])
    write_json(STORE / "response.json", summary)


def replicate(pool):
    """Keep the original rule fixed and repeat the comparison on 64 new starts."""
    spec = json.loads((STORE / "response.json").read_text())
    players = {
        "left_punch": constant("left_punch"),
        "response": exported(STORE / "response.npz"),
    }
    if any(
        (a != b).any()
        for a, b in zip(players["response"], response(spec["threshold"]), strict=True)
    ):
        raise ValueError("The frozen selector changed")
    rows = {name: [] for name in players}
    for rival in OPPONENTS:
        group = play(pool, players, [rival], REPLICATION)
        for name in players:
            rows[name].extend(group[name])
        print("Completed", rival, flush=True)
    summary = {
        "threshold": spec["threshold"],
        "check": {name: report(name, records, None) for name, records in rows.items()},
        "paired": paired(rows["response"], rows["left_punch"]),
    }
    print("Replication", summary["paired"], flush=True)
    write_json(STORE / "replication_matches.json", rows)
    write_json(STORE / "replication.json", summary)


def compare_leader(pool=None, *, include_paired=False):
    """Compare frozen development leaders on the same additional starts."""
    player = "paired/step_000696" if include_paired else "doubleq/step_000063"
    saved = STORE / (
        "check_paired696.json" if include_paired else "check_doubleq63.json"
    )
    if not saved.exists():
        if pool is None:
            raise FileNotFoundError(saved)
        checkpoint = STORE / (player + ".npz")
        policy = {player: exported(checkpoint)}
        digest = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
        matches = []
        for rival in OPPONENTS:
            if (STORE / "STOP").exists():
                raise SystemExit
            part = STORE / (saved.stem + "_" + rival + ".json")
            panel = json.loads(part.read_text()) if part.exists() else {}
            if panel.get("sha256") != digest or panel.get("seeds") != list(REPLICATION):
                rows = play(pool, policy, [rival], REPLICATION)[player]
                panel = {"sha256": digest, "seeds": list(REPLICATION), "matches": rows}
                write_json(part, panel)
            matches.extend(panel["matches"])
            print("Checked", player, rival, len(matches), flush=True)
        write_json(saved, {"player": player, "matches": matches})
    candidate = json.loads(saved.read_text())
    if candidate["player"] != player:
        raise ValueError("Unexpected selector")
    rows = json.loads((STORE / "replication_matches.json").read_text())
    if include_paired:
        original = json.loads((STORE / "check_doubleq63.json").read_text())
        if original["player"] != "doubleq/step_000063":
            raise ValueError("Missing original comparison")
        rows[original["player"]] = original["matches"]
    rows[player] = candidate["matches"]
    expected = {
        (seed, rival, side)
        for seed in REPLICATION
        for rival in OPPONENTS
        for side in range(2)
    }
    for matches in rows.values():
        keys = {(m["seed"], m["rival"], m["side"]) for m in matches}
        if keys != expected or len(keys) != len(matches):
            raise ValueError("Missing or repeated fixtures")
    summary = {
        "results": {k: report(k, v, None) for k, v in rows.items()},
        "vs_left": {
            k: paired(v, rows["left_punch"])
            for k, v in rows.items()
            if k != "left_punch"
        },
    }
    if include_paired:
        summary["vs_doubleq"] = paired(rows[player], rows["doubleq/step_000063"])
    write_json(
        STORE / ("paired_starts.json" if include_paired else "new_starts.json"), summary
    )
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--replicate", action="store_true")
    mode.add_argument("--compare-leader", action="store_true")
    mode.add_argument("--compare-paired", action="store_true")
    parser.add_argument("--workers", type=int, default=48)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("Use a positive number of workers")
    STORE.mkdir(parents=True, exist_ok=True)
    lock = (STORE / "response.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    if (STORE / "STOP").exists():
        return
    pool = Bouts(args.workers)
    try:
        if args.compare_leader or args.compare_paired:
            print(compare_leader(pool, include_paired=args.compare_paired)["vs_left"])
        elif args.replicate:
            replicate(pool)
        else:
            experiment(pool)
    finally:
        pool.close()


if __name__ == "__main__":
    main()
