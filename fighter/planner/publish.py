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


BOXING = (
    "selfplay",
    "selfplay_low",
    "selfplay_clean",
    "selfplay_fitted",
    "selfplay_entry",
    "combat33",
    "combat33_close",
    "combat33_revised",
    "combat33_impact",
)
REFERENCE = ("baseline", "short", "rate", "punches", "footwork")


def archive(run: str, step: int, folder: Path, store=STORE, *, trial=None):
    checkpoints = (0, 16, 32) if run in BOXING else (0, 16)
    if run == "combat33_revised":
        checkpoints = (*checkpoints, 4)
    if run not in BOXING + REFERENCE or step not in checkpoints:
        raise ValueError("Only measured checkpoints at designated updates are eligible")
    label = f"step_{step:06}"
    if trial is None:
        panel_dir = store / f"dev_{run}"
        checkpoint_dir = store / run
        destination = folder / run
    else:
        if run != "combat33_revised" or trial <= 0 or step not in (16, 32):
            raise ValueError("Skill archives require a measured revised policy")
        work = store / "skill_loop" / f"{trial:06d}"
        panel_dir = work / "dev_policy"
        checkpoint_dir = work / "policy"
        destination = folder / "skill_loop" / f"{trial:06d}"
    report = json.loads((panel_dir / f"{label}.json").read_text())
    source = checkpoint_dir / f"{label}.npz"
    config = json.loads((source.parent / "config.json").read_text())
    schema = SCHEMA
    registry = ACTIONS
    if run in BOXING:
        from .boxing import ACTIONS_BOX, CLEAN, FIT, FITTED, PUNCHES, TOUCH, VERSION
        from .punches import contract

        fitted = run in (
            "selfplay_fitted",
            "combat33",
            "combat33_close",
            "combat33_revised",
            "combat33_impact",
        )
        schema = FITTED if fitted else VERSION
        panel = "boxing_dev_v1"
        allowed = ACTIONS_BOX
        if run in ("combat33", "combat33_close", "combat33_revised", "combat33_impact"):
            from .repertoire import COMMANDS, admitted
            from .repertoire import VERSION as COMBAT

            registry = COMMANDS
            revised = run in ("combat33_revised", "combat33_impact")
            screen = json.loads(
                (
                    store / ("combat_revised.json" if revised else "combat_check.json")
                ).read_text()
            )
            if config.get("skill_trial") != trial:
                raise ValueError("Wrong skill trial")
            if trial is not None:
                from .skill_search import validated_motion

                _, screen = validated_motion(trial, screen)
            allowed = tuple(admitted(screen))
            schema = COMBAT
            panel = "combat_dev_v2"
            if not (
                config.get("revised", False) == revised
                and config.get("opening")
                == ("quarter_close_v1" if run == "combat33_close" else None)
                and report["motion_sha256"]
                == config["motion_sha256"]
                == screen["motion_sha256"]
                and tuple(report["commands"]) == registry
                and screen["adapters"] == config["punch_adapters"]
            ):
                raise ValueError("Unmatched combat references")
        if (
            config["opponent"] != "shared_self_play"
            or tuple(config["enabled"]) != allowed
            or config["round_ticks"] != 600
            or config["reward"]
            != {
                "selfplay_entry": "match_entry_v1",
                "combat33_impact": "match_impact_v1",
            }.get(run, "match_margin_v1")
            or config["punch_adapters"]
            != contract((*PUNCHES, FIT) if fitted else PUNCHES)
            or config["footwork"] != "range_step_v1"
            or report["panel"] != panel
            or report["schema"] != schema
            or report.get("referee", TOUCH) != config.get("referee", TOUCH)
            or config.get("referee", TOUCH)
            != (
                CLEAN
                if fitted or run in ("selfplay_clean", "selfplay_entry")
                else TOUCH
            )
        ):
            raise ValueError("Unmatched boxing configuration")
        # The first touch panels predate explicit adapter fields.
        if run == "selfplay" and step in (0, 16):
            report.setdefault("punch_adapters", config["punch_adapters"])
            report.setdefault("footwork", config["footwork"])
    if (
        report["checkpoint"] != source.name
        or hashlib.sha256(source.read_bytes()).hexdigest() != report["sha256"]
        or config.get("punch_adapters", []) != report.get("punch_adapters", [])
        or config.get("footwork") != report.get("footwork")
        or config["schema"] != schema
        or config["puffer"] != REVISION
    ):
        raise ValueError("Unmatched measurement or configuration")
    with np.load(source, allow_pickle=False) as data:
        if (
            tuple(data["actions"]) != registry
            or str(data["revision"]) != REVISION
            or int(data["epoch"]) != step
            or int(data["seed"]) != config["seed"]
        ):
            raise ValueError("Checkpoint metadata mismatch")
        weights = data["weights"]
        if weights.dtype != np.uint8 or not np.isfinite(weights.view(np.float32)).all():
            raise ValueError("Invalid parameters")
    path = destination / source.name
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
            schema=schema,
            actions=registry,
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


def archive_specialist(folder):
    """Only the project trained actor used in both validated punch experiments."""
    from fighter.specialists.controller import Actor

    name = "actors/left_punch.npz"
    source = STORE / name
    actor = Actor(source)
    raw = source.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    docs = Path(__file__).resolve().parents[2] / "docs/experiments/fighter/native5"
    for hand in ("left_punch", "right_punch"):
        report = json.loads((docs / (hand + ".json")).read_text())
        if (
            actor.skill != "left_punch"
            or report["skill"] != hand
            or report["sha256"] != digest
            or report["iteration"] != actor.iteration
        ):
            raise ValueError("Unmatched specialist or measurement")
    path = folder / name
    path.parent.mkdir(exist_ok=True, parents=True)
    if path.exists() and path.read_bytes() != raw:
        raise ValueError("Preserve earlier actors")
    path.write_bytes(raw)
    return [name]


def publish(run, step, trial=None):
    if trial is not None and run != "combat33_revised":
        raise ValueError("Skill trial requires combat33_revised")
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
    files = (
        archive_specialist(REPORTS)
        if run == "specialist"
        else archive(run, step, REPORTS, trial=trial)
    )
    (REPORTS / "README.md").write_text(
        "# Native G1 checkpoints\n\n"
        "Each directory pairs measured inference weights with a JSON configuration, "
        "source and export digests, and a development report. These are experimental "
        "snapshots. Publication does not imply promotion.\n\n"
        "Use the [native trainer and setup](https://github.com/katari16/"
        "robot_fights_rl_lab/blob/feat/g1-native5/docs/native5.md) and pass a "
        "verified file to `fighter.planner.spar` for shared policy boxing or "
        "`fighter.planner.evaluate` for the earlier scripted benchmark. Keep the "
        "matching JSON beside the weights. The archive excludes optimizer "
        "state, simulator state and third party controller weights.\n\n"
        "The actors directory contains the project trained SuperMimic residual used "
        "by the two punch adapters. See the [contact results and commands](https://github.com/"
        "katari16/robot_fights_rl_lab/blob/feat/g1-native5/docs/native5.md#supermimic-punches).\n"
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
            "Archive the validated SuperMimic punch actor"
            if run == "specialist"
            else f"Archive measured skill trial {trial} at update {step}"
            if trial is not None
            else f"Archive measured {run} G1 policy at update {step}",
            "--",
            *files,
        )
    repo("push", "origin", "HEAD:refs/heads/" + BRANCH)
    print(repo("rev-parse", "HEAD"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "run",
        choices=(*REFERENCE, *BOXING, "specialist"),
    )
    parser.add_argument("--step", type=int, default=16, choices=[0, 4, 16, 32])
    parser.add_argument("--skill-trial", type=int)
    args = parser.parse_args()
    publish(args.run, args.step, args.skill_trial)
