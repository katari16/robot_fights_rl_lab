"""Run a local tournament against a fixed G1 opponent. Bind to loopback only."""

import argparse
import os
import shutil
from pathlib import Path
from types import SimpleNamespace

import mujoco
import numpy as np

from fighter.demo import build
from fighter.eval_server import HERE, Experiments, save, serve
from fighter.model import build_spec, nominal
from fighter.planner.arena import gpu
from fighter.planner.challenge import (
    CHECKPOINT,
    OPPONENT,
    PROTOCOL,
    League,
    N,
    contract,
)
from fighter.planner.starter import starter
from fighter.worker import PlannerWorker


def standings(records):
    # Rank the newest completed run per user and model, never their luckiest run.
    latest = {}
    for run in sorted(records, key=lambda x: x["created"], reverse=True):
        if (
            run["status"] == "done"
            and run["protocol"] == PROTOCOL
            and run["mode"] == "ranked"
        ):
            latest.setdefault((run["username"], run["sha256"]), run)
    return sorted(
        latest.values(), key=lambda x: (-x["score"], x["username"], x["sha256"])
    )


class Challenges(Experiments):
    worker = PlannerWorker
    protocol = PROTOCOL
    contract = staticmethod(contract)

    def plan(self, message):
        mode = message.get("mode", "ranked")
        if mode not in ("ranked", "practice", "refined"):
            raise ValueError("Choose ranked, practice or refined")
        return mode, {"mode": mode, "count": N, "opponent": OPPONENT}

    def process(self):
        # Keep PufferLib's native instance and Warp graphs on their original stream.
        with gpu():
            super().process()

    def evaluate_job(self, raw, schedule, progress):
        return self.world.play(raw, schedule, progress)

    def info(self, site):
        with self.lock:
            records = [r.copy() for r in self.status.values()]
        return {
            "backend": self.world.backend,
            "protocol": PROTOCOL,
            "opponent": OPPONENT,
            "standings": standings(records),
            "history": self.history(),
            "pending": sum(r["status"] in ("queued", "running") for r in records),
        }


def site_files(site):
    spec = build_spec("boxing_agile")
    model = spec.compile()
    data = mujoco.MjData(model)
    data.qpos[:] = np.tile(nominal(), 2)
    data.qpos[[0, 36]] = [-0.38, 0.38]
    data.qpos[39:43] = [0, 0, 0, 1]
    build(
        SimpleNamespace(spec=spec, model=model, data=data, motors=True),
        site,
        HERE / "challenge_ui",
        hide_front=True,
    )
    shutil.copyfile(HERE.parent / "simulation/assets/rsl-mark.svg", site / "rsl.svg")
    shutil.copyfile(HERE / "planner/starter.py", site / "starter.py")
    shutil.copyfile(
        HERE / "checkpoints/challenge/revised32.onnx", site / "revised32.onnx"
    )
    save(site / "contract.json", contract())
    for name in ("jab", "mixed"):
        (site / f"{name}.onnx").write_bytes(starter(name))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=HERE / "output/challenge")
    parser.add_argument("--port", type=int, default=18774)
    parser.add_argument("--checkpoint", type=Path, default=CHECKPOINT)
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()
    if not 1 <= args.port <= 65535:
        parser.error("Choose a port from 1 to 65535")
    os.umask(0o077)
    league = League(args.checkpoint)
    site = args.root / "public"
    site_files(site)
    app = Challenges(args.root / "private", league)
    serve(app, site, args.port, not args.no_browser)


if __name__ == "__main__":
    main()
