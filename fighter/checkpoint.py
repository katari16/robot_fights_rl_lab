"""Bind a selector checkpoint to its ordered, qualified motion library."""

import hashlib
import json
from pathlib import Path


def verify(path, names):
    path = Path(path)
    run = json.loads((path.parent / "run.json").read_text())
    if run["actions"] != list(names):
        raise ValueError("Checkpoint action order does not match the skill library")
    expected = {n for n in names if n != "hold"}
    if set(run["skills_sha256"]) != expected:
        raise ValueError("Checkpoint skill manifest is incomplete")
    for name, digest in run["skills_sha256"].items():
        file = Path(__file__).parent / "skills" / f"{name}.npz"
        if hashlib.sha256(file.read_bytes()).hexdigest() != digest:
            raise ValueError("Checkpoint was trained with different skill content")
    return run


def load(path, names):
    from sb3_contrib import MaskablePPO

    verify(path, names)
    return MaskablePPO.load(path, device="cpu")
