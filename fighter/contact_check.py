"""Ablate opponent collisions under identical controller commands and initial states."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from fighter.controller import Policy
from fighter.world import World


def check(
    output,
    backend="mjlab",
    device="cuda:0",
    skills=None,
    robot_model="boxing",
    separation=0.65,
):
    output.mkdir(parents=True, exist_ok=True)
    policy = Policy()
    worlds = {
        enabled: World(
            policy=policy,
            robot_model=robot_model,
            backend=backend,
            device=device,
            robot_contacts=enabled,
        )
        for enabled in (True, False)
    }
    report = {
        "backend": backend,
        "device": device,
        "robot_model": robot_model,
        "separation_m": separation,
        "settle_seconds": 1,
        "source_sha256": {
            p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in (
                Path(__file__).parent / "physics.py",
                Path(__file__).parent / "model.py",
                Path(__file__).parent / "world.py",
            )
        },
        "trials": [],
        "hardware_validated": False,
    }
    for skill in skills or ("left_punch", "right_punch", "right_kick"):
        trajectories = {}
        for enabled, world in worlds.items():
            world.reset(separation)
            for _ in range(50):
                world.step()
            start = world.data.qpos.copy()
            world.command(0, skill)
            rows = {
                k: []
                for k in (
                    "qpos",
                    "qvel",
                    "ctrl",
                    "force",
                    "penetration",
                    "score",
                    "active",
                    "contact_position",
                )
            }
            upright = [True, True]
            for _ in range(300):
                world.step()
                rows["qpos"].append(world.data.qpos.copy())
                rows["qvel"].append(world.data.qvel.copy())
                rows["ctrl"].append(world.data.ctrl.copy())
                strongest = max(
                    world.contacts, key=lambda x: x["normal_force_n"], default=None
                )
                rows["force"].append(strongest["normal_force_n"] if strongest else 0)
                rows["penetration"].append(
                    max((x["penetration_m"] for x in world.contacts), default=0)
                )
                rows["contact_position"].append(
                    strongest["position"] if strongest else [0, 0, 0]
                )
                rows["score"].append(world.score.copy())
                rows["active"].append([c.skill for c in world.controllers])
                upright = [upright[i] and world.upright(i) for i in range(2)]
            poses = np.asarray(rows["qpos"])
            trajectories[enabled] = poses
            row = {
                "skill": skill,
                "robot_contacts": enabled,
                "backend": backend,
                "peak_force_n": world.peak_contact_force,
                "normal_impulse_ns": world.contact_impulse_ns,
                "max_penetration_m": max(rows["penetration"]),
                "opponent_peak_displacement_m": float(
                    np.max(np.linalg.norm(poses[:, 36:39] - start[36:39], axis=1))
                ),
                "score": world.score.tolist(),
                "upright_both": all(upright),
                "events": world.events,
            }
            report["trials"].append(row)
            np.savez_compressed(
                output / f"{skill}-{'on' if enabled else 'off'}.npz",
                **rows,
                fps=[50],
                robot_model=robot_model,
                backend=backend,
                robot_contacts=enabled,
                label=f"{backend} / {skill} / contacts {'on' if enabled else 'off'}",
            )
            print(json.dumps(row), flush=True)
        delta = float(
            np.max(
                np.linalg.norm(
                    trajectories[True][:, 36:39] - trajectories[False][:, 36:39], axis=1
                )
            )
        )
        report["trials"][-2]["opponent_displacement_difference_m"] = delta
        on, off = report["trials"][-2:]
        on["response_pass"] = bool(
            on["peak_force_n"] > 10
            and on["max_penetration_m"] < 0.03
            and delta > (0.03 if "kick" in skill else 0.0005)
            and on["upright_both"]
            and off["peak_force_n"] == 0
            and off["score"] == [0, 0]
        )
    report["passed"] = all(
        r["response_pass"] for r in report["trials"] if r["robot_contacts"]
    )
    (output / "contacts.json").write_text(json.dumps(report, indent=2) + "\n")
    if not report["passed"]:
        raise AssertionError(
            f"Contact response failed; inspect {output / 'contacts.json'}"
        )
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output", type=Path, default=Path("fighter/output/contact-check")
    )
    parser.add_argument("--backend", choices=("mjlab", "mujoco"), default="mjlab")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--skills", nargs="+")
    parser.add_argument(
        "--robot", choices=("boxing", "boxing_cad", "boxing_agile"), default="boxing"
    )
    parser.add_argument("--separation", type=float, default=0.65)
    args = parser.parse_args()
    check(
        args.output, args.backend, args.device, args.skills, args.robot, args.separation
    )
