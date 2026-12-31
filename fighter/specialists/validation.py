"""Replicate two fixed challenger comparisons on separate simulation starts."""

import argparse
import hashlib
import io
import multiprocessing

import numpy as np

from fighter.specialists import STORE
from fighter.specialists.controller import SUPPORT, Actor
from fighter.specialists.impact import OBJECTIVE, ImpactWorld, summarize, trial
from fighter.specialists.manage import read
from fighter.specialists.mirror import digest, mirrored
from fighter.specialists.train import atomic_json


def starts():
    # Paired sides share the delay seed. This panel is outside development
    # selection and the one-time final evaluation.
    return [
        (1_770_000_000 + 10 * repeat + 2 * j + k, gap, stance, side)
        for repeat in range(2)
        for j, gap in enumerate((0.55, 0.60, 0.65))
        for k, stance in enumerate(("hold", "guard"))
        for side in range(2)
    ]


def _pair(task):
    skill, case = task
    if skill == "right_kick":
        control, challenger = {}, {"actor": _actor}
    else:
        control, challenger = {"tempo": 1.3}, {"clip": _clip}
    return {
        k: trial(_world, skill, case, **kwargs)
        for k, kwargs in (("control", control), ("challenger", challenger))
    }


def compare(rows):
    # Resample both starting sides together. Stratify by distance and stance.
    deltas = (
        np.array(
            [m["challenger"]["forward_ns"] - m["control"]["forward_ns"] for m in rows]
        )
        .reshape(2, 6, 2)
        .mean(axis=-1)
    )
    rng = np.random.default_rng(180)
    index = rng.integers(2, size=(10000, 2, 6))
    boot = deltas[index, np.arange(6)].mean(axis=(1, 2))
    return {
        "summary": {
            key: summarize([r[key] for r in rows]) for key in ("control", "challenger")
        },
        "delta_ns": float(deltas.mean()),
        "bootstrap_95_ns": np.quantile(boot, [0.025, 0.975]).tolist(),
        "matches": rows,
    }


def validate(workers):
    global _world, _actor, _clip
    out = STORE / "replication-1000.json"
    if out.exists():
        raise FileExistsError("Keep the original replication")
    run = STORE / "assisted_right_kick"
    info = read(run / "dev/0001000.json")
    raw = (run / info["snapshot"]).read_bytes()
    if info["support"] != SUPPORT or info["sha256"] != hashlib.sha256(raw).hexdigest():
        raise ValueError("Wrong kick checkpoint")
    _actor = Actor(io.BytesIO(raw))
    _actor.support = SUPPORT
    _clip = mirrored(1.3)
    if read(STORE / "mirror.json")["candidates"]["1.30"]["sha256"] != digest(_clip):
        raise ValueError("Wrong punch reference")
    _world = ImpactWorld()
    report = {
        "objective": OBJECTIVE,
        "kick_sha256": info["sha256"],
        "punch_sha256": digest(_clip),
    }
    with multiprocessing.get_context("fork").Pool(workers) as pool:
        for skill in ("right_punch", "right_kick"):
            pairs = pool.map(_pair, [(skill, c) for c in starts()], chunksize=1)
            report[skill] = compare(pairs)
            print(
                skill,
                {k: v for k, v in report[skill].items() if k != "matches"},
                flush=True,
            )
    atomic_json(out, report)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workers", type=int, default=6)
    validate(**vars(p.parse_args()))
