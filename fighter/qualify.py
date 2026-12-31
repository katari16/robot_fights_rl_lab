"""Measure skill completion, forces and transitions before admitting actions."""

import argparse
import json
import hashlib
from pathlib import Path
import shutil

import numpy as np
from scipy.spatial.transform import Rotation

from fighter.controller import Policy
from fighter.model import library, speed_limits
from fighter.world import World

ROOT = Path(__file__).resolve().parent


def contact_trial(world, skill, separation):
    world.reset(separation)
    world.command(0, skill)
    upright = True
    for _ in range(len(world.clips[skill]["joint_pos"]) + 50):
        world.step()
        upright &= world.upright(0)
    return {
        "separation_m": separation,
        "scored": bool(world.score[0]),
        "attacker_upright": bool(upright),
        "peak_contact_force_n": world.peak_contact_force,
    }


def trial(world, skill, seed=0, push_n=0.0, save=None):
    world.reset(actuator_seed=seed)
    for i in range(2):
        world.command(i, skill)
    poses, errors, saturation, speed, upright, limbs = [], [], [], [], [], []
    bodies = [
        [
            world.model.body(f"g1_{i}/{name}").id
            for name in (
                "left_wrist_yaw_link",
                "right_wrist_yaw_link",
                "left_ankle_roll_link",
                "right_ankle_roll_link",
            )
        ]
        for i in range(2)
    ]
    rng = np.random.default_rng(seed)
    forces = rng.normal(size=(2, 3))
    forces[:, 2] = 0
    forces /= np.maximum(np.linalg.norm(forces, axis=1, keepdims=True), 1e-8)
    forces *= push_n
    for frame in range(len(world.clips[skill]["joint_pos"]) + 50):
        # A real torso force over 0.2 s, not a velocity teleport.
        world.step(forces if 100 <= frame < 110 else None)
        poses.append(world.data.qpos.copy())
        reference = world.clips[skill]["joint_pos"][
            min(frame, len(world.clips[skill]["joint_pos"]) - 1)
        ]
        errors.append(
            np.sqrt(
                np.mean(
                    (world.data.qpos[np.r_[7:36, 43:72]].reshape(2, 29) - reference)
                    ** 2,
                    axis=1,
                )
            )
        )
        saturation.append(
            np.mean(
                np.abs(world.data.qfrc_actuator[world.controlled_dofs])
                / world.effort_limits
                >= 0.95
            )
        )
        speed.append(np.abs(world.data.qvel[world.controlled_dofs]).reshape(2, 29))
        upright.append([world.upright(i) for i in range(2)])
        points = []
        for i in range(2):
            root = world.data.qpos[36 * i : 36 * i + 36]
            local = (
                Rotation.from_quat(root[[4, 5, 6, 3]])
                .inv()
                .apply(world.data.xpos[bodies[i]] - root[:3])
            )
            local[:, 2] = world.data.xpos[bodies[i], 2]
            points.append(local)
        limbs.append(points)
    poses = np.asarray(poses)
    rotations = Rotation.from_quat(
        poses[-1, np.array([[4, 5, 6, 3], [40, 41, 42, 39]])]
    )
    tilt = np.arccos(np.clip(rotations.apply([[0, 0, 1], [0, 0, 1]])[:, 2], -1, 1))
    limbs = np.asarray(limbs)
    family = skill
    semantic = []
    for i in range(2):
        if "punch" in family:
            p = limbs[:, i, 0 if family.startswith("left") else 1]
            useful = (
                (p[:, 0] > 0.34)
                & (p[:, 2] > 0.8)
                & (p[:, 2] < 1.15)
                & (np.abs(p[:, 1]) < 0.24)
            )
            semantic.append(bool(useful.any()))
        elif "kick" in family:
            p = limbs[:, i, 2 if family.startswith("left") else 3]
            semantic.append(bool(((p[:, 0] > 0.35) & (p[:, 2] > 0.35)).any()))
        elif family.startswith("step"):
            direction = 1 if family == "step_forward" else -1
            semantic.append(
                bool(
                    direction * ((-1) ** i) * (poses[-1, 36 * i] - poses[0, 36 * i])
                    > 0.08
                )
            )
        elif family.startswith("guard"):
            semantic.append(bool((limbs[:, i, :2, 2].min(axis=1) > 0.9).any()))
        else:
            semantic.append(False)
    speed_ratio = float(np.max(np.asarray(speed) / speed_limits()))
    passed = bool(
        np.all(upright)
        and all(semantic)
        and speed_ratio <= 1
        and max(tilt) < 0.35
        and np.mean(errors) < 0.4
        and np.mean(saturation) < 0.05
    )
    result = {
        "seed": seed,
        "push_n": push_n,
        "push_duration_s": 0.2,
        "completed_both": bool(np.all(upright)),
        "semantic_pass_both": all(semantic),
        "simulation_pass": passed,
        "joint_rmse_rad": float(np.mean(errors)),
        "peak_joint_speed_rad_s": float(np.max(speed)),
        "peak_speed_ratio": speed_ratio,
        "effort_saturation_fraction": float(np.mean(saturation)),
        "peak_effective_effort_ratio": world.peak_effort_ratio,
        "final_tilt_rad": tilt.tolist(),
        "minimum_root_height_m": float(poses[:, [2, 38]].min()),
        "maximum_limb_height_m": limbs[:, :, :, 2].max(axis=(0, 1)).tolist(),
        "hardware_validated": False,
        "actuator_delay_steps": world.motors.delay.tolist() if world.motors else None,
    }
    if save:
        np.savez_compressed(
            save,
            qpos=poses,
            fps=[50],
            simulation_pass=passed,
            robot_model=world.robot_model,
        )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidates", type=Path, default=ROOT / "output/candidates")
    parser.add_argument("--output", type=Path, default=ROOT / "output/qualification")
    parser.add_argument(
        "--promote",
        action="store_true",
        help="Copy only candidates passing clean and force trials into the skill library",
    )
    parser.add_argument(
        "--skills", nargs="+", help="Evaluate only these candidate names"
    )
    parser.add_argument(
        "--robot",
        choices=["benchmark", "boxing", "boxing_cad", "boxing_agile"],
        default="benchmark",
    )
    parser.add_argument("--backend", choices=("mjlab", "mujoco"), default="mujoco")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument(
        "--recheck-library",
        action="store_true",
        help="Requalify the admitted files without replacing them",
    )
    args = parser.parse_args()
    if args.promote and (args.recheck_library or args.backend != "mujoco"):
        parser.error(
            "Promote candidates on the baseline first, then use --recheck-library for mjlab"
        )
    args.output.mkdir(parents=True, exist_ok=True)
    clips = library() if args.recheck_library else library(args.candidates)
    world = World(
        clips,
        Policy(),
        robot_model=args.robot,
        backend=args.backend,
        device=args.device,
    )
    report = {
        "robot_model": args.robot,
        "physics_backend": args.backend,
        "controller": "GigaBrain-WBC-0.5",
        "skills": {},
        "contact_trials": {},
        "promoted": {},
        "source_sha256": {
            p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in ROOT.glob("*.py")
        },
    }
    for skill in clips:
        if skill == "hold" or (args.skills and skill not in args.skills):
            continue
        results = []
        for seed, force in [(0, 0.0), (314, 40.0), (2718, 40.0)]:
            results.append(
                trial(world, skill, seed, force, args.output / f"{skill}-{seed}.npz")
            )
        report["skills"][skill] = results
        if "punch" in skill or "kick" in skill:
            report["contact_trials"][skill] = [
                contact_trial(world, skill, separation) for separation in [0.55, 0.65]
            ]
        print(skill, json.dumps(results), flush=True)
        print(
            "contact",
            skill,
            json.dumps(report["contact_trials"].get(skill, [])),
            flush=True,
        )
    # Prefer the lowest tracking error among candidates passing every trial.
    for skill, results in report["skills"].items():
        if not all(r["simulation_pass"] for r in results):
            continue
        contact = report["contact_trials"].get(skill)
        if contact and not any(r["scored"] and r["attacker_upright"] for r in contact):
            continue
        family = skill if args.recheck_library else skill.rsplit("_", 1)[0]
        old = report["promoted"].get(family)

        def rank(candidate):
            return (
                -sum(
                    r["scored"] and r["attacker_upright"]
                    for r in report["contact_trials"].get(candidate, [])
                ),
                report["skills"][candidate][0]["joint_rmse_rad"],
            )

        if old is None or rank(skill) < rank(old):
            report["promoted"][family] = skill
    (args.output / "qualification.json").write_text(json.dumps(report, indent=2) + "\n")
    if args.recheck_library:
        report["admitted"] = {
            name: {
                "candidate": name,
                "sha256": hashlib.sha256(
                    (ROOT / "skills" / f"{name}.npz").read_bytes()
                ).hexdigest(),
            }
            for name in report["promoted"]
        }
        path = ROOT / "skills" / f"{args.robot}-{args.backend}-qualification.json"
        path.write_text(json.dumps(report, indent=2) + "\n")
    if args.promote:
        destination = ROOT / "skills"
        destination.mkdir(exist_ok=True)
        report["admitted"] = {}
        for family, candidate in report["promoted"].items():
            shutil.copyfile(
                args.candidates / f"{candidate}.npz", destination / f"{family}.npz"
            )
            report["admitted"][family] = {
                "candidate": candidate,
                "sha256": hashlib.sha256(
                    (destination / f"{family}.npz").read_bytes()
                ).hexdigest(),
            }
        (destination / "qualification.json").write_text(
            json.dumps(report, indent=2) + "\n"
        )
        (destination / f"{args.robot}-qualification.json").write_text(
            json.dumps(report, indent=2) + "\n"
        )
    if not report["skills"]:
        raise ValueError("No candidates to evaluate")


if __name__ == "__main__":
    main()
