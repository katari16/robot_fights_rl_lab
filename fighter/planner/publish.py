"""Verify a measured checkpoint and archive its inference weights on the results ref."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from fighter.league.publish import ORIGIN, git, verify_remote

from . import ACTIONS, SCHEMA, STORE
from .build import REVISION

BRANCH = "native5-results"
REPORTS = STORE / "reports"


def archive(run: str, step: int, folder: Path, store=STORE):
    if run not in {"baseline", "short", "rate"} or step not in (0, 16):
        raise ValueError("Only measured initial and final checkpoints are eligible")
    label = f"step_{step:06}"
    report = json.loads((store / f"dev_{run}" / f"{label}.json").read_text())
    source = store / run / f"{label}.npz"
    config = json.loads((source.parent / "config.json").read_text())
    if (
        report["checkpoint"] != source.name
        or hashlib.sha256(source.read_bytes()).hexdigest() != report["sha256"]
        or config["schema"] != SCHEMA
        or config["puffer"] != REVISION
    ):
        raise ValueError("Unmatched measurement or configuration")
    with np.load(source, allow_pickle=False) as data:
        if (
            tuple(data["actions"]) != ACTIONS
            or str(data["revision"]) != REVISION
            or int(data["epoch"]) != step
            or int(data["seed"]) != config["seed"]
        ):
            raise ValueError("Checkpoint metadata mismatch")
        weights = data["weights"]
        if weights.dtype != np.uint8 or not np.isfinite(weights.view(np.float32)).all():
            raise ValueError("Invalid parameters")
    path = folder / run / source.name
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        with np.load(path, allow_pickle=False) as archived:
            if str(archived["source_sha256"]) != report["sha256"] or not np.array_equal(
                archived["weights"], weights
            ):
                raise ValueError(
                    "Preserve earlier measurements under their original names"
                )
    else:
        np.savez_compressed(
            path,
            revision=REVISION,
            schema=SCHEMA,
            actions=ACTIONS,
            weights=weights,
            source_sha256=report["sha256"],
        )
    meta = path.with_suffix(".json")
    meta.write_text(
        json.dumps(
            {
                "inference_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                "configuration": config,
                "measurement": report,
            },
            indent=2,
            allow_nan=False,
        )
        + "\n"
    )
    return [str(file.relative_to(folder)) for file in (path, meta)]


def publish(run, step):
    verify_remote()
    REPORTS.mkdir(exist_ok=True, parents=True)

    def repo(*args):
        return git(*args, cwd=REPORTS)

    if not (REPORTS / ".git").exists():
        repo("init", "-b", BRANCH)
        repo("remote", "add", "origin", ORIGIN)
        if repo("ls-remote", "origin", "refs/heads/" + BRANCH):
            repo("pull", "--ff-only", "origin", BRANCH)
    if (
        repo("remote", "get-url", "--push", "origin") != ORIGIN
        or repo("branch", "--show-current") != BRANCH
    ):
        raise ValueError("Unexpected results destination")
    files = archive(run, step, REPORTS)
    (REPORTS / "README.md").write_text(
        "# Native G1 checkpoints\n\n"
        "Each directory pairs measured inference weights with a JSON configuration, "
        "source and export digests, and a development report. These are experimental "
        "snapshots. Publication does not imply promotion.\n\n"
        "Use the [native trainer and setup](https://github.com/katari16/"
        "robot_fights_rl_lab/blob/feat/g1-native5/docs/native5.md) and pass a "
        "verified file to `fighter.planner.evaluate`. The archive excludes optimizer "
        "state, simulator state and all controller assets.\n"
    )
    files.append("README.md")
    repo("add", "--", *files)
    if repo("diff", "--cached", "--name-only", "--", *files):
        repo(
            "-c",
            "user.name=katari16",
            "-c",
            "user.email=129002230+katari16@users.noreply.github.com",
            "commit",
            "-m",
            f"Archive measured {run} G1 policy at update {step}",
            "--",
            *files,
        )
    repo("push", "origin", "HEAD:refs/heads/" + BRANCH)
    print(repo("rev-parse", "HEAD"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", choices=["baseline", "short", "rate"])
    parser.add_argument("--step", type=int, default=16, choices=[0, 16])
    args = parser.parse_args()
    publish(args.run, args.step)
