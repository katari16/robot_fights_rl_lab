"""Bounded local experiment queue. Resume from checkpoints without overlapping jobs."""

import argparse
import fcntl
import json
import os
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

from fighter.specialists.train import atomic_json

from . import STORE

ROOT = Path(__file__).resolve().parents[2]


def baseline_running():
    return (
        subprocess.run(
            ["tmux", "has-session", "-t", "=g1-native5-baseline"],
            capture_output=True,
            check=False,
        ).returncode
        == 0
    )


def budget():
    available = shutil.disk_usage(STORE).free
    free = int(
        subprocess.check_output(
            [
                "nvidia-smi",
                "-i",
                "0",
                "--query-gpu=memory.free",
                "--format=csv,noheader,nounits",
            ],
            text=True,
        )
    )
    cgroup = Path("/sys/fs/cgroup")
    limit = (cgroup / "memory.max").read_text().strip()
    anon = int((cgroup / "memory.stat").read_text().splitlines()[0].split()[1])
    return (
        available > 10 * 2**30
        and free > 10000
        and (limit == "max" or int(limit) - anon > 15 * 2**30)
    )


def next_job(queue="reference"):
    if queue in {
        "selfplay",
        "selfplay_low",
        "selfplay_clean",
        "selfplay_fitted",
        "selfplay_entry",
        "combat33",
        "combat33_close",
        "combat33_revised",
        "combat33_impact",
    }:
        run = STORE / queue
        lr = "0.0003" if queue == "selfplay_low" else "0.001"
        if not (run / "step_000032.npz").exists():
            return (
                queue,
                "train",
                [
                    "--run",
                    str(run),
                    "--worlds",
                    "256",
                    "--epochs",
                    "32",
                    "--horizon",
                    "256",
                    "--round-ticks",
                    "600",
                    "--self-play",
                    *(
                        ["--combat"]
                        if queue
                        in (
                            "combat33",
                            "combat33_close",
                            "combat33_revised",
                            "combat33_impact",
                        )
                        else []
                    ),
                    *(
                        ["--revised"]
                        if queue in ("combat33_revised", "combat33_impact")
                        else []
                    ),
                    *(["--impact"] if queue == "combat33_impact" else []),
                    *(["--close-starts"] if queue == "combat33_close" else []),
                    *(
                        ["--clean"]
                        if queue
                        in ("selfplay_clean", "selfplay_fitted", "selfplay_entry")
                        else []
                    ),
                    *(["--fitted"] if queue == "selfplay_fitted" else []),
                    *(["--entry-bonus"] if queue == "selfplay_entry" else []),
                    "--record",
                    "--learning-rate",
                    lr,
                ],
                run / "progress.jsonl",
            )
        panel = STORE / ("dev_" + queue)
        missing = [
            str(run / f"step_{step:06}.npz")
            for step in (32, 0, 16)
            if not (panel / f"step_{step:06}.json").exists()
        ]
        if missing:
            return f"eval_{queue}", "spar", ["--out", str(panel), *missing], None
        movie = STORE / f"{queue}_32.mp4"
        if not movie.exists():
            return (
                f"movie_{queue}",
                "spar_video",
                [str(panel / "step_000032.json"), "--out", str(movie)],
                None,
            )
        return None
    runs = [("baseline", []), ("short", ["--round-ticks", "500"])]
    if queue == "rate":
        runs = [("rate", ["--learning-rate", "0.003"])]
    punches = []
    if queue in {"punches", "footwork"}:
        reports = ROOT / "docs/experiments/fighter/native5"
        punches = [
            "--punch",
            str(reports / "left_punch.json"),
            "--punch",
            str(reports / "right_punch.json"),
        ]
        if queue == "footwork":
            punches.append("--range-step")
        runs = [(queue, ["--learning-rate", "0.003", *punches])]
    for key, extra in runs:
        run = STORE / key
        if not (run / "step_000016.npz").exists():
            return (
                key,
                "train",
                ["--run", str(run), "--record", *extra],
                run / "progress.jsonl",
            )
        report = STORE / ("dev_" + key)
        for step in (0, 16) if key == "baseline" else (16,):
            path = run / f"step_{step:06}.npz"
            if not (report / (path.stem + ".json")).exists():
                return (
                    f"eval_{key}_{step}",
                    "evaluate",
                    ["--out", str(report), *punches, str(path)],
                    None,
                )
    if queue != "reference":
        return None
    # Change only number of worlds for the throughput sweep. The first
    # rollout warms the device, the following two supply sustained samples.
    for n in (16, 32, 64, 128, 256, 512, 1024):
        key = f"scale_{n}"
        out = STORE / key
        if not (out / "step_000003.npz").exists():
            return (
                key,
                "train",
                ["--run", str(out), "--worlds", str(n), "--epochs", "3"],
                out / "progress.jsonl",
            )
    return None


def run(until, queue, status):
    old = json.loads(status.read_text()) if status.exists() else {}
    retries = old.get("retries", {})

    def mark(state, key=None):
        atomic_json(
            status,
            {
                "state": state,
                "job": key,
                "until": until,
                "utc": time.time(),
                "retries": retries,
            },
        )

    def stopping():
        return (STORE / "STOP").exists() or time.time() >= until

    while not stopping():
        if baseline_running():
            mark("observing", "baseline")
            time.sleep(30)
            continue
        job = next_job(queue)
        if job is None:
            mark("queue complete")
            return
        key, module, args, progress = job
        if retries.get(key, 0) >= 3:
            mark("needs review", key)
            return
        if not budget():
            mark("waiting for resources", key)
            time.sleep(60)
            continue
        mark("running", key)
        cmd = [sys.executable, "-m", "fighter.planner." + module, *args]
        if module == "train":
            cmd += ["--until", str(until)]
        started = time.time()
        with (STORE / (key + ".log")).open("a") as log:
            proc = subprocess.Popen(
                cmd,
                cwd=ROOT,
                stdout=log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
            while proc.poll() is None:
                last = max(
                    started,
                    progress.stat().st_mtime if progress and progress.exists() else 0,
                )
                if stopping() or time.time() - last > 1200:
                    os.killpg(proc.pid, signal.SIGTERM)
                    try:
                        proc.wait(timeout=30)
                    except subprocess.TimeoutExpired:
                        os.killpg(proc.pid, signal.SIGKILL)
                        proc.wait()
                    break
                mark("running", key)
                time.sleep(15)
        if proc.returncode:
            retries[key] = retries.get(key, 0) + 1
            mark("interrupted", key)
            time.sleep(20)
        else:
            print("Finished", key, flush=True)
    mark("stopped")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--until", required=True, type=int, help="UTC Unix time")
    parser.add_argument(
        "--queue",
        choices=(
            "reference",
            "rate",
            "punches",
            "footwork",
            "selfplay",
            "selfplay_low",
            "selfplay_clean",
            "selfplay_fitted",
            "selfplay_entry",
            "combat33",
            "combat33_close",
            "combat33_revised",
            "combat33_impact",
        ),
        default="reference",
    )
    args = parser.parse_args()
    base = STORE / (
        "supervisor" if args.queue == "reference" else "supervisor_" + args.queue
    )
    with base.with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(args.until, args.queue, base.with_suffix(".json"))
