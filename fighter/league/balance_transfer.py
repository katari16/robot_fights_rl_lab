"""Check a frozen pad controller in independent two G1 contact simulations."""

import argparse
import json
import multiprocessing
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from fighter.controller import Policy
from fighter.league.balance import OUT, STORE, VERSION, write_json
from fighter.league.balance_env import SHAPE, SKILLS, TICKS, ZERO, BalanceController
from fighter.skill_eval import completed
from fighter.world import World

_world = None


def scenarios():
    """Three independent sets of starts for the complete 5 by 3 skill grid."""
    for repeat in range(3):
        for i, own in enumerate(SKILLS):
            for j, other in enumerate(SKILLS[2:]):
                seed = 1500000000 + repeat * 100 + 10 * i + j
                distance = float(np.random.default_rng(seed).uniform(0.55, 0.75))
                for side in (0, 1):
                    yield seed, own, other, distance, side


def trial(task):
    (seed, own, other, distance, side), weights = task
    w = _world
    w.reset(distance, actuator_seed=seed)
    for i, move in ((side, own), (1 - side, other)):
        w.controllers[i].weights = weights if i == side else ZERO
        if not w.command(i, move):
            raise RuntimeError("Skill rejected")
    ids = [
        w.model.body(f"g1_{side}/{link}_link").id
        for link in ("left_wrist_yaw", "right_wrist_yaw", "right_ankle_roll")
    ]
    start = w.data.qpos.reshape(2, 36)[side, :2].copy()
    poses, limbs, speeds = [], [], []
    for _ in range(TICKS):
        q = w.step().reshape(2, 36)[side]
        poses.append(q)
        limbs.append(w.data.xpos[ids].copy())
        speeds.append(np.linalg.norm(w.data.qvel.reshape(2, 35)[side, :2]))
    if abs(w.data.time - TICKS / 50) > 0.001:
        raise FloatingPointError("Unexpected simulation time")
    q = np.asarray(poses)
    rot = Rotation.from_quat(q[:, [4, 5, 6, 3]]).as_matrix()
    local = (np.asarray(limbs) - q[:, None, :3]) @ rot
    local[:, :, 2] = np.asarray(limbs)[:, :, 2]
    reach = completed(own, local[25 : len(w.clips[own]["joint_pos"])])
    up = rot[:, 2, 2]
    tilt = np.degrees(np.arccos(np.clip(up, -1, 1)))
    upright = bool(np.all((q[:, 2] > 0.55) & (up > 0.70)))
    settled = bool(
        np.all(((q[:, 2] > 0.68) & (tilt < 12) & (np.asarray(speeds) < 0.35))[-25:])
    )
    contact = bool(w.contact_impulse_ns > 0.1)
    return {
        "contact": contact,
        "upright": upright,
        "reached": reach,
        "settled": settled,
        "success": bool(contact and upright and reach and settled),
        "tilt_deg": float(tilt.max()),
        "drift_m": float(np.linalg.norm(q[-1, :2] - start)),
    }


def summarize(matches):
    if not matches or len(matches) % 2:
        raise ValueError("Missing sides")
    for a, b in zip(matches[::2], matches[1::2], strict=True):
        if a["case"][:-1] != b["case"][:-1] or (a["case"][-1], b["case"][-1]) != (0, 1):
            raise ValueError("Unmatched starts")
    result = {"trials": len(matches)}
    for name in ("base", "actor"):
        result[name] = {
            k: float(np.mean([m[name][k] for m in matches]))
            if k in ("tilt_deg", "drift_m")
            else sum(m[name][k] for m in matches)
            for k in matches[0][name]
        }
    for metric in ("success", "tilt_deg", "drift_m"):
        values = (
            np.array([r["actor"][metric] - r["base"][metric] for r in matches])
            .reshape(-1, 2)
            .mean(axis=1)
        )
        draws = (
            np.random.default_rng(744).choice(values, (4000, len(values))).mean(axis=1)
        )
        result[metric + "_delta"] = {
            "mean": float(values.mean()),
            "interval95": np.quantile(draws, [0.025, 0.975]).tolist(),
        }
    return result


def run(report, workers):
    global _world
    weights = np.array(report["weights"])
    if (
        report["version"] != VERSION
        or weights.shape != SHAPE
        or not np.isfinite(weights).all()
        or not 1 <= workers <= 128
    ):
        raise ValueError("Invalid balance checkpoint or worker count")
    if (STORE / "STOP").exists():
        return
    shared = Policy()
    _world = World(
        robot_model="boxing_agile",
        robot_contacts=True,
        controller_factory=lambda library, _: BalanceController(shared, library),
    )
    cases = list(scenarios())
    jobs = [(case, w) for case in cases for w in (ZERO, weights)]
    with multiprocessing.get_context("fork").Pool(workers) as pool:
        rows = pool.map_async(trial, jobs, chunksize=1).get(timeout=1200)
    matches = [
        {"case": c, "base": base, "actor": actor}
        for c, base, actor in zip(cases, rows[::2], rows[1::2], strict=True)
    ]
    summary = summarize(matches)
    OUT.mkdir(exist_ok=True, parents=True)
    write_json(
        OUT / f"transfer_{report['step']:06}.json",
        {
            "version": VERSION,
            "step": report["step"],
            "weights": weights.tolist(),
            "matches": matches,
            "summary": summary,
        },
    )
    print(json.dumps(summary))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()
    run(json.loads(args.checkpoint.read_text()), args.workers)
