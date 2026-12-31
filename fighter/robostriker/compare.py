"""Compare candidates using matched starting-condition clusters within seeds."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]


def checkpoint_path(value):
    path = Path(value)
    return str((path if path.is_absolute() else ROOT / path).resolve())


def confidence_interval(values, seed=19001, samples=10000):
    """Resample starting environments, retaining all opponents and sides."""
    rng = np.random.default_rng(seed)
    means = []
    for array in values:
        draws = rng.integers(len(array), size=(samples, len(array)))
        means.append(array[draws].mean(axis=1))
    distribution = np.stack(means).mean(0)
    return np.quantile(distribution, [0.025, 0.975]).tolist()


def compare(folder, baseline):
    data = defaultdict(dict)
    results = defaultdict(list)
    for path in folder.glob("*/report.json"):
        report = json.loads(path.read_text())
        if report["censored"]:
            raise ValueError(f"Censored evaluation: {path}")
        checkpoint = checkpoint_path(report["checkpoint"])
        results[checkpoint].append(report["result"])
        side = report["candidate_side"]
        for bout in json.loads(path.with_name("first_bouts.json").read_text()):
            outcome = {"win": 1., "draw": .5, "loss": 0.}[bout["outcome_A"]]
            score = 1-outcome if side else outcome
            fall = float(bout["termination"][side].get("falldone", False))
            data[checkpoint][(report["seed"], bout["env"], report["opponent"], side)] = (score, fall)
    baseline = checkpoint_path(baseline)
    if baseline not in data:
        raise ValueError("Baseline missing from comparison")
    output = []
    for name, values in data.items():
        if set(values) != set(data[baseline]):
            raise ValueError(f"Starting scenarios differ: {name}")
        clusters = defaultdict(list)
        for key in values:
            clusters[key[:2]].append(np.array(values[key])-np.array(data[baseline][key]))
        seeds = defaultdict(list)
        # Stable ordering keeps Monte Carlo draws identical after archiving or
        # moving the reports onto a filesystem with a different traversal order.
        for (seed, _), cluster in sorted(clusters.items()):
            seeds[seed].append(np.stack(cluster).mean(0))
        arrays = [np.stack(seeds[s]) for s in sorted(seeds)]
        score_interval = confidence_interval([a[:, 0] for a in arrays])
        fall_interval = confidence_interval([a[:, 1] for a in arrays])
        score = np.mean([v[0] for v in values.values()])
        fall = np.mean([v[1] for v in values.values()])
        output.append({"checkpoint": name, "bouts": len(values), "score": score, "fall_rate": fall,
                       "starting_condition_clusters": len(clusters), "seeds": len(seeds),
                       "score_difference": float(np.stack([a.mean(0) for a in arrays]).mean(0)[0]),
                       "score_difference_95": score_interval, "fall_difference_95": fall_interval,
                       "passes_statistical_gate": name != baseline and len(clusters) >= 100 and len(seeds) >= 2 and score_interval[0] > 0 and fall_interval[1] <= .02})
    return {"baseline": baseline,
            "confidence_method": "10000 bootstrap draws within each seed; each cluster retains an environment's opponent/side scenarios",
            "gate": "at least 100 starting-condition clusters and 2 seeds; score improvement CI above zero and fall increase CI no higher than 2 percentage points; final promotion also requires unused evaluation seeds",
            "candidates": output}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--baseline", type=Path, required=True)
    args = parser.parse_args()
    result = compare(args.folder, args.baseline)
    (args.folder / "comparison.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
