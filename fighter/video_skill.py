"""Load the optional livestream guard with its separate simulation evidence."""

import hashlib
import json
from pathlib import Path

from fighter.model import library

DIRECTORY = Path(__file__).parent / "video"


def with_livestream_guard(robot_model, backend):
    if robot_model != "boxing_agile" or backend not in ("mujoco", "mjlab"):
        raise ValueError("The livestream guard was qualified only for boxing_agile")
    manifest = json.loads((DIRECTORY / "guard_manifest.json").read_text())
    for name, expected in manifest["files_sha256"].items():
        if hashlib.sha256((DIRECTORY / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Livestream guard evidence changed: {name}")
    for name in ("guard-cpu-qualification.json", "guard-mjlab-qualification.json"):
        report = json.loads((DIRECTORY / name).read_text())
        trials = report["skills"]["guard_livestream"]
        if len(trials) != 3 or not all(t["simulation_pass"] for t in trials):
            raise ValueError("Livestream guard has incomplete qualification")
    clips = library()
    clips["guard_livestream"] = library(DIRECTORY / "candidates")["guard_livestream"]
    return clips
