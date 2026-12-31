"""Evaluate the left reference reflected across the G1 sagittal plane."""

import argparse
import hashlib
import json
import multiprocessing

import numpy as np
from evaluation.run import EXPECTED_DOF_NAMES

from fighter.league.arena import contract
from fighter.league.balance_env import BalanceWorld
from fighter.model import nominal, speed_limits
from fighter.specialists import ROOT, STORE
from fighter.specialists.evaluate import paired, panel, passes_pad, summary
from fighter.specialists.impact import OBJECTIVE, ImpactWorld, cases, summarize, trial
from fighter.specialists.train import atomic_json, reference

SKILL = "right_punch"


def reflect(q):
    source = {name: index + 7 for index, name in enumerate(EXPECTED_DOF_NAMES)}
    out = q.copy()
    # Reflect translation Y and the axial components X and Z of the root quaternion.
    out[:, [1, 4, 6]] *= -1
    for name, index in source.items():
        opposite = (
            name.replace("left_", "right_")
            if name.startswith("left_")
            else name.replace("right_", "left_")
        )
        sign = -1 if "roll" in name or "yaw" in name else 1
        out[:, index] = sign * q[:, source[opposite]]
    return out


def mirrored(tempo):
    q = reflect(reference("left_punch", tempo)[0])
    limits = json.loads((ROOT / "fighter/mode15_limits.json").read_text())["joints"]
    if (
        not np.isfinite(q).all()
        or not np.allclose(q[[0, -1], 7:], nominal()[7:], atol=1e-5)
        or np.any(abs(np.gradient(q[:, 7:], 0.02, axis=0)) > speed_limits())
        or any(
            q[:, i + 7].min() < limits[n]["lower"]
            or q[:, i + 7].max() > limits[n]["upper"]
            for i, n in enumerate(EXPECTED_DOF_NAMES)
        )
    ):
        raise ValueError("Invalid mirrored reference")
    return q


def digest(q):
    return hashlib.sha256(q.astype("<f8").tobytes()).hexdigest()


def _test(args):
    tempo, case, pad = args
    q = mirrored(tempo)
    if pad:
        return paired(_pad, None, case, clip=q)
    return trial(_arena, SKILL, case, clip=q)


def measure(workers):
    global _pad, _arena
    _pad, _arena = BalanceWorld(), ImpactWorld()
    report = {"objective": OBJECTIVE, "league": contract(), "candidates": {}}
    with multiprocessing.get_context("fork").Pool(workers) as pool:
        for tempo in (1.0, 1.3, 1.5):
            rows = pool.map(
                _test, [(tempo, c, True) for c in panel(SKILL)], chunksize=1
            )
            row = {
                "sha256": digest(mirrored(tempo)),
                "matches": rows,
                "summary": {k: summary(rows, k) for k in ("actor", "base")},
            }
            if passes_pad(row):
                bouts = pool.map(
                    _test, [(tempo, c, False) for c in cases()], chunksize=1
                )
                row["opponent"] = {"summary": summarize(bouts), "matches": bouts}
            report["candidates"][f"{tempo:.2f}"] = row
            print(
                tempo,
                row["summary"]["actor"],
                row.get("opponent", {}).get("summary"),
                flush=True,
            )
    STORE.mkdir(exist_ok=True, parents=True)
    atomic_json(STORE / "mirror.json", report)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workers", type=int, default=6)
    measure(**vars(p.parse_args()))
