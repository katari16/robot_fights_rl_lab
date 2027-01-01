"""Evaluate new, complete sets of strike checkpoints without changing the live planner."""

import argparse
import fcntl
import json
import subprocess
import sys
import time

from fighter.specialists import STORE, STRIKES
from fighter.specialists.train import atomic_json

ROOT = STORE / "strike_reviews"


def progress():
    records = {}
    for skill in STRIKES:
        folder = STORE / ("retargeted_v2_impact_" + skill)
        path = folder / "progress.json"
        if not path.exists() or not (folder / "actor.npz").exists():
            return {}
        records[skill] = json.loads(path.read_text())
    return records


def review(records, stride):
    if not records:
        return
    iteration = min(x["iteration"] for x in records.values())
    done = all(x["complete"] for x in records.values())
    mark = iteration if done else iteration // stride * stride
    folder = ROOT / f"{mark:06d}"
    if mark == 0 or (folder / "summary.json").exists():
        return
    # Keep one fixed test panel for comparisons over time. Selection for the
    # match controller still requires a separate, previously unseen panel.
    cmd = [
        sys.executable,
        "-m",
        "fighter.planner.strike_trials",
        str(folder),
        "--trials",
        "96",
        "--seed",
        "263810",
        "--levels",
        "0",
        "0.5",
        "1",
    ]
    subprocess.run(cmd, check=True, timeout=1800)
    report = json.loads((folder / "summary.json").read_text())
    atomic_json(
        ROOT / "latest.json",
        {"folder": folder.name, "actors": report["actors"], "checks": report["checks"]},
    )


def watch(hours, stride):
    if hours <= 0 or stride < 200:
        raise ValueError(
            "Provide positive hours and at least 200 iterations between reviews"
        )
    ROOT.mkdir(exist_ok=True, parents=True)
    with (ROOT / "monitor.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        deadline = time.monotonic() + 3600 * hours
        while time.monotonic() < deadline:
            if (STORE / "STOP").exists() or (
                STORE.parent / "state_league/STOP"
            ).exists():
                break
            records = progress()
            try:
                review(records, stride)
            except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as exc:
                print(f"Review failed. Retrying on the next check. {exc}", flush=True)
            else:
                if records and all(x["complete"] for x in records.values()):
                    break
            time.sleep(120)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--hours", type=float, default=8.0)
    p.add_argument("--stride", type=int, default=2000)
    watch(**vars(p.parse_args()))
