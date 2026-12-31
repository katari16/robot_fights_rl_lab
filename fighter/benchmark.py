"""Compare full and packed host transfers on the same physical move sequence."""

import argparse
import json
import os
from pathlib import Path
import time

import numpy as np

from fighter.controller import Policy
from fighter.world import World


def benchmark(output, ticks=400):
    policy = Policy()
    rows, trajectories = [], {}
    for mode in ("full", "packed"):
        os.environ["FIGHTER_MJLAB_READBACK"] = mode
        world = World(policy=policy, robot_model="boxing", backend="mjlab")
        world.reset(0.65)
        for _ in range(50):
            world.step()
        world.command(0, "right_kick")
        poses = []
        start = time.perf_counter()
        for _ in range(ticks):
            poses.append(world.step())
        elapsed = time.perf_counter() - start
        trajectories[mode] = np.asarray(poses)
        rows.append(
            {
                "readback": mode,
                "control_ticks": ticks,
                "seconds": elapsed,
                "control_ticks_per_second": ticks / elapsed,
                "simulated_seconds_per_second": ticks * 0.02 / elapsed,
                "peak_contact_force_n": world.peak_contact_force,
                "score": world.score.tolist(),
            }
        )
    report = {
        "backend": "mjlab",
        "robot": "boxing",
        "runs": rows,
        "speedup": rows[0]["seconds"] / rows[1]["seconds"],
        "max_qpos_difference": float(
            np.max(np.abs(trajectories["full"] - trajectories["packed"]))
        ),
        "exact_trajectory_match": bool(
            np.array_equal(trajectories["full"], trajectories["packed"])
        ),
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--ticks", type=int, default=400)
    args = parser.parse_args()
    benchmark(args.output, args.ticks)
