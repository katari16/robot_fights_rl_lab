"""Fit small phase dependent SuperMimic output adapters in the two-G1 simulator."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from fighter.specialists.residual import BOUND
from fighter.specialists.train import atomic_json

from . import CLIPS, STORE
from .arena import Arena, gpu
from .specialist import Specialist
from .transfer import compare, starts

# Gain, phase shift (source frames), two groups of bounded decoder biases.
# The learned output is still clipped to the original residual envelope.
LIMIT = np.array([1.0, 10.0, 0.60, 0.45, 0.45, 0.60, 0.60, 0.45, 0.45, 0.60])
BASE = np.array([0.35, 0, 0, 0, 0, 0, 0, 0, 0, 0])


class Adapter:
    def __init__(self, parameters, actor, repeats, length):
        if (
            parameters.ndim != 2
            or parameters.shape[1] != len(BASE)
            or not np.isfinite(parameters).all()
        ):
            raise ValueError("Invalid adapter shape or values")
        if (np.abs(parameters) > LIMIT).any() or (parameters[:, 0] < 0).any():
            raise ValueError("Adapter outside search limits")
        weights = actor.q0.new_tensor(parameters).repeat_interleave(repeats, 0)
        self.shift = weights[:, 1]
        self.last = actor.frames - 1
        self.limb = actor.limb
        self.limit = actor.scale[actor.limb] * BOUND
        phase = (
            torch.linspace(0, self.last, length, device=weights.device)[:, None]
            - actor.peak
        )
        # Smooth support around the approach and extension. No change during entry or release.
        pulses = (
            1 - ((phase - weights.new_tensor([-26.0, -8.0])) / 21.0).abs()
        ).clamp_min(0)
        self.pulses = pulses.square() * (3 - 2 * pulses)
        self.bias = weights[:, 2:].reshape(-1, 2, 4)

    def frame(self, tick, frame):
        return (
            (frame + self.shift * self.pulses[tick].amax())
            .round()
            .long()
            .clamp(0, self.last)
        )

    def apply(self, tick, correction):
        x = correction[:, self.limb] / self.limit
        x[:, :4] += (self.pulses[tick][:, None] * self.bias).sum(1)
        result = correction.clone()
        result[:, self.limb] = x.clamp(-1, 1) * self.limit
        return result


def score(row):
    """Mean over all starts. Reject unstable trials and reward reliable legal contact."""
    if row["passed"] != row["n"]:
        return -100.0 - (row["n"] - row["passed"])
    trials = row["trials"]
    values = [
        min(10.0, t["forward_ns"])
        + min(350.0, t["peak_n"]) / 150.0
        + 1.0 * t["hit"]
        - 2 * t["rmse_rad"]
        for t in trials
    ]
    return float(np.mean(values))


def evaluate(arena, actor, cases, population, record=False):
    adapter = Adapter(
        population,
        actor,
        len(cases),
        int(arena.tracker.length[CLIPS.index(actor.name)]),
    )
    report, trace = compare(
        arena, actor, cases, population[:, 0].tolist(), record, adapter
    )
    for row, p in zip(report["groups"], population, strict=True):
        row["parameters"] = p.tolist()
        row["objective"] = score(row)
    return report, trace


def progress(name, r):
    print(
        name,
        "passed",
        r["passed"],
        "hits",
        r["hits"],
        "mean peak",
        round(r["mean_peak_n"], 2),
        "impulse",
        round(r["mean_forward_ns"], 3),
        "objective",
        round(r["objective"], 3),
        flush=True,
    )


def fit(args):
    # Recreate the same candidate draws on resume, without replaying completed generations.
    n = 12 * args.population
    if n % 24 or args.population < 8:
        raise ValueError("Choose an even population of at least eight")
    arena = Arena(n)
    for name in args.skills:
        source = "left_punch" if args.mirror else name
        actor = Specialist(
            args.actors / (source + ".npz"), n, "cuda", mirror=bool(args.mirror)
        )
        if actor.name != name:
            raise ValueError("Actor mismatch")
        out = args.out / name
        out.mkdir(exist_ok=True, parents=True)
        rng = np.random.default_rng(4110 + CLIPS.index(name))
        mean = BASE.copy()
        if args.mirror:
            report = json.loads(args.mirror.read_text())
            if (
                report["sha256"] != actor.digest
                or name != "right_punch"
                or report["skill"] != "left_punch"
                or report.get("mirror", False)
            ):
                raise ValueError("Incompatible left specialist")
            mean = np.asarray(report["groups"][1]["parameters"])
        std = LIMIT * 0.55
        best = mean.copy()
        for generation in range(args.generations):
            if (STORE / "STOP").exists():
                return
            pop = rng.normal(mean, std, (args.population, len(BASE))).clip(
                -LIMIT, LIMIT
            )
            pop[:, 0] = pop[:, 0].clip(0.2, 1.0)
            pop[:3] = [np.zeros_like(BASE), BASE, best]
            cases = starts(1, 1741000000 + 1000 * generation)
            path = out / f"generation_{generation:02}.json"
            if path.exists():
                report = json.loads(path.read_text())
                if (
                    report["sha256"] != actor.digest
                    or report["skill"] != name
                    or report.get("mirror", False) != bool(args.mirror)
                    or not np.array_equal(
                        pop, np.array([r["parameters"] for r in report["groups"]])
                    )
                ):
                    raise ValueError("Resume configuration changed")
            else:
                report, _ = evaluate(arena, actor, cases, pop)
                atomic_json(path, report)
            values = np.asarray([r["objective"] for r in report["groups"]])
            eligible = np.flatnonzero((values >= 0) & (pop[:, 0] > 0))
            if len(eligible) < 2:
                print(name, "insufficient stable candidates", flush=True)
                break
            order = eligible[np.argsort(-values[eligible])]
            elite = pop[order[: max(3, args.population // 4)]]
            best = elite[0]
            mean = 0.25 * mean + 0.75 * elite.mean(0)
            std = (0.25 * std + 0.75 * elite.std(0)).clip(0.08 * LIMIT, None)
            progress(name + f" generation {generation} baseline", report["groups"][0])
            progress(
                name + f" generation {generation} best", report["groups"][order[0]]
            )
        # Same number of worlds for the independent paired replication.
        cases = starts(args.population // 2, 1786200000 if args.mirror else 1785200000)
        path = out / "replication.json"
        if path.exists():
            previous = json.loads(path.read_text())
            if (
                previous["skill"] != name
                or previous["sha256"] != actor.digest
                or previous.get("mirror", False) != bool(args.mirror)
                or not np.array_equal(previous["groups"][1]["parameters"], best)
                or previous["groups"][1]["n"] != len(cases)
            ):
                raise ValueError(
                    "Replication configuration changed. Choose a new output directory."
                )
            continue
        pop = np.stack((np.zeros_like(BASE), best))
        report, trace = evaluate(arena, actor, cases, pop, record=True)
        for label, group in zip(
            ("reference", "adapter"), report["groups"], strict=True
        ):
            progress(name + " replication " + label, group)
        np.savez_compressed(out / "replication.npz", samples=trace)
        atomic_json(path, report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--actors", type=Path, default=STORE / "actors")
    parser.add_argument("--out", type=Path, default=STORE / "fit")
    parser.add_argument("--population", type=int, default=16)
    parser.add_argument("--generations", type=int, default=4)
    parser.add_argument(
        "--skills",
        nargs="+",
        choices=("left_punch", "right_punch", "right_kick"),
        default=["left_punch", "right_punch"],
    )
    parser.add_argument(
        "--mirror",
        type=Path,
        help="Seed a mirrored right actor from a paired left adapter report",
    )
    args = parser.parse_args()
    if args.mirror and (args.skills != ["right_punch"] or args.out == STORE / "fit"):
        parser.error(
            "Use a separate output directory and --skills right_punch with --mirror"
        )
    with gpu():
        fit(args)
