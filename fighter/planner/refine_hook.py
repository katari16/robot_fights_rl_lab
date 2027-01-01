"""Search right swings, then test one finalist on unseen openings in both seats."""

import argparse
import json
from pathlib import Path

import numpy as np

from fighter.specialists.mirror import reflect
from fighter.specialists.train import atomic_json

from . import STORE
from .arena import gpu
from .motion_search import evaluate
from .repertoire import HOOKS, clips, pack, swing


def variations(seed):
    rng = np.random.default_rng(seed)
    raw = clips()
    base = pack(raw["hold"])[0].copy()
    base[22:] = pack(raw["guard"])[55, 22:]
    base[[22, 29]] = 0.02
    base[[23, 30]] = 0.25, -0.25
    base[[25, 32]] = -0.15
    params, motions = {}, {}
    for i in range(40):
        # Half of the candidates explore a wider arc and a lower shoulder.
        center = np.array(
            HOOKS["right_hook"]
            if i % 2
            else (0.578, 0.784, 1.185, 0.335, -1.448, -0.887, 0.758, 0.25, 30)
        )
        p = rng.normal(center, [0.115, 0.14, 0.15, 0.15, 0.17, 0.19, 0.14, 0.06, 2.4])
        p = np.clip(
            p,
            [0.25, 0.62, 0.64, 0.1, -1.62, -0.97, 0.45, 0.05, 29],
            [0.65, 1.12, 1.4, 0.8, -0.84, -0.25, 1.18, 0.28, 39],
        )
        name = f"right_hook@{i}"
        params[name] = [*p[:-1].round(3).tolist(), round(float(p[-1]))]
        motions[name] = reflect(swing(base, params[name][:-1], frames=params[name][-1]))
    return params, motions


def stats(r):
    return {
        "passed": int(r[:, 4].sum()),
        "trials": len(r),
        "hits": int(r[:, 0].sum()),
        "mean_ns": float(r[:, 1].mean()),
        "peak_n": float(r[:, 2].mean()),
        "waist_deg": float(np.degrees(r[:, 3]).mean()),
        "limit_rad": float(r[:, 5].max()),
        "speed_ratio": float(r[:, 6].max()),
    }


def search(seed):
    params, motions = variations(seed)
    controls = ["right_punch", "right_hook"]
    names = [*controls, *motions]
    result = evaluate("right", names, 24, seed + 1, motions, independent=True)
    records = {k: stats(r) for k, r in zip(names, result, strict=True)}
    qualified = [
        k
        for k in motions
        if records[k]["passed"] == 24
        and records[k]["hits"] >= records["right_hook"]["hits"]
    ]
    if not qualified:
        raise ValueError("No candidate passed")
    winner = max(qualified, key=lambda k: records[k]["mean_ns"])
    print("Selected", winner, params[winner], records[winner], flush=True)
    keys = [*controls, winner]
    test = evaluate(
        "right", keys, 256, seed + 2, {winner: motions[winner]}, independent=True
    )
    report = {
        "seed": seed,
        "selected": winner,
        "parameters": params[winner],
        "screen": records,
        "validation": {k: stats(r) for k, r in zip(keys, test, strict=True)},
        "paired": {},
    }
    indices = np.random.default_rng(seed + 3).integers(0, 128, (10000, 128))
    for k, r in zip(controls, test[:2], strict=True):
        delta = (test[2, :, 1] - r[:, 1]).reshape(-1, 2).mean(1)
        report["paired"][k] = {
            "delta_ns": float(delta.mean()),
            "interval95": np.quantile(delta[indices].mean(1), [0.025, 0.975]).tolist(),
        }
    atomic_json(STORE / f"right_refit_{seed}.json", report)
    np.savez_compressed(
        STORE / f"right_refit_{seed}.npz",
        names=names,
        screen=result,
        finalists=keys,
        validation=test,
    )
    print(report["validation"], report["paired"], flush=True)


def replacement(report):
    """Reconstruct only the isolated winner without changing the registered motion."""
    data = json.loads(report.read_text())
    name = data["selected"]
    params, motions = variations(data["seed"])
    metrics = data["validation"][name]
    if (
        params.get(name) != data["parameters"]
        or metrics["trials"] < 256
        or metrics["passed"] != metrics["trials"]
    ):
        raise ValueError("Unverified hook variant")
    return {"right_hook": motions[name]}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed", type=int, default=41892)
    p.add_argument(
        "--screen", type=Path, help="Run the full command screen on one saved finalist"
    )
    args = p.parse_args()
    with gpu():
        if args.screen:
            from .combat_check import qualify

            qualify(
                list(range(33)),
                16,
                STORE / (args.screen.stem + "_screen.json"),
                candidates=replacement(args.screen),
            )
        else:
            search(args.seed)
