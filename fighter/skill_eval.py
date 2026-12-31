"""Evaluate the same submitted G1 controller in two side-by-side physics lanes."""

import argparse
import hashlib
import json
import time
from pathlib import Path

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from fighter.model import speed_limits
from fighter.trackers import CONTRACT, Tracker
from fighter.worker import Worker
from fighter.world import World

SKILLS = ("hold", "guard", "left_punch", "right_punch", "right_kick")
DIRECTIONS = {
    "left": (1, 0, 0),
    "right": (-1, 0, 0),
    "forward": (0, -1, 0),
    "backward": (0, 1, 0),
}
PHASES = {"entry": 45, "extension": 80, "return": 115}
DURATION = 10
HZ = 50
PROTOCOL = "g1-paired-v1"


def cases(skill, force=80, direction="right", phase="extension", repeats=1):
    if skill == "suite":
        return [(s, 80, d, "extension") for s in SKILLS for d in ("right", "backward")]
    if type(repeats) is not int or not 1 <= repeats <= 10:
        raise ValueError("Choose 1 to 10 repetitions")
    if (
        skill not in SKILLS
        or type(force) is not int
        or not 0 <= force <= 250
        or direction not in DIRECTIONS
        or phase not in PHASES
    ):
        raise ValueError("Choose a supported skill, direction, phase and 0 to 250 N")
    return [(skill, force, direction, phase)] * repeats


def make_world(backend="mjlab", device="cuda:0"):
    w = World(
        robot_model="boxing_agile",
        backend=backend,
        device=device,
        robot_contacts=False,
        controller_factory=Tracker,
    )
    if abs(w.model.opt.timestep * 4 - 1 / HZ) > 1e-8:
        raise ValueError("Unexpected control rate")
    return w


def completed(skill, limbs):
    if skill == "hold":
        return True
    if skill == "guard":
        ok = limbs[:, :2, 2].min(axis=1) > 0.90
    elif skill == "right_kick":
        p = limbs[:, 2]
        ok = (p[:, 0] > 0.35) & (p[:, 2] > 0.35)
    else:
        p = limbs[:, int(skill == "right_punch")]
        ok = (
            (p[:, 0] > 0.34)
            & (p[:, 2] > 0.80)
            & (p[:, 2] < 1.15)
            & (np.abs(p[:, 1]) < 0.24)
        )
    return bool(np.any(ok))


def measure(poses, limbs, torques, speeds, limits, ref, skill, end):
    rotation = Rotation.from_quat(poses[:, [4, 5, 6, 3]])
    up = rotation.as_matrix()[:, 2, 2]
    tilt = np.degrees(np.arccos(np.clip(up, -1, 1)))
    height = poses[:, 2]
    upright = (height > 0.55) & (up > 0.70)
    # Match the existing qualification test's reach thresholds, within the movement.
    reached = completed(skill, limbs[25 : len(ref)] if skill != "hold" else limbs)
    errors = poses[:, 7:] - ref[np.minimum(np.arange(len(poses)), len(ref) - 1)]
    rmse = float(np.sqrt(np.mean(errors**2)))
    effort = np.abs(torques) / limits
    ratio = float(np.max(np.abs(speeds) / speed_limits()))
    saturated = float((effort >= 0.95).mean())
    settled = upright & (tilt < 12) & (height > 0.68)
    windows = np.convolve(
        settled[end:].astype(int), np.ones(25, dtype=int), mode="valid"
    )
    recovered = np.flatnonzero(windows == 25)
    first = np.flatnonzero(~upright)
    passed = bool(
        upright.all()
        and reached
        and tilt[-1] < np.degrees(0.35)
        and rmse < 0.40
        and ratio <= 1
        and saturated < 0.05
    )
    return {
        "passed": passed,
        "upright": bool(upright.all()),
        "reached": reached,
        "first_balance_loss_s": None if not len(first) else (int(first[0]) + 1) / HZ,
        "settle_s": None if not len(recovered) else int(recovered[0]) / HZ,
        "joint_rmse_rad": rmse,
        "peak_tilt_deg": float(tilt.max()),
        "final_tilt_deg": float(tilt[-1]),
        "min_height_m": float(height.min()),
        "peak_speed_ratio": ratio,
        "effort_saturation": saturated,
        "peak_effort_ratio": float(effort.max()),
        "tilt_deg": tilt.round(3).tolist(),
    }


def trial(w, worker, case, progress=None):
    skill, force, direction, phase = case
    ref = w.clips[skill]["joint_pos"]
    start = PHASES[phase] + (20 if skill == "right_kick" and phase != "entry" else 0)
    end = start + DURATION
    ticks = max(150, len(ref)) + 50
    w.reset(separation=1.65, yaw=-np.pi / 2, parallel=True, motor_delay=2)
    worker.reset()
    for i, c in enumerate(w.controllers):
        c.policy = worker
        if not w.command(i, skill):
            raise RuntimeError("Robot did not accept the requested skill")
    push = np.zeros((2, 3))
    push[1] = np.asarray(DIRECTIONS[direction]) * force
    body_ids = np.array(
        [
            [
                w.model.body(f"g1_{i}/{name}_link").id
                for name in ("left_wrist_yaw", "right_wrist_yaw", "right_ankle_roll")
            ]
            for i in range(2)
        ]
    )
    poses = [w.data.qpos.copy()]
    speeds, torques, limbs = [], [], []
    for tick in range(ticks):
        poses.append(w.step(push if start <= tick < end else None))
        if abs(w.data.time - (tick + 1) / HZ) > 0.001:
            raise FloatingPointError("Unexpected solver reset or time jump")
        speeds.append(w.data.qvel[w.controlled_dofs].copy())
        torques.append(w.substep_torque)
        roots = poses[-1].reshape(2, 36)
        xyz = w.data.xpos[body_ids]
        rot = Rotation.from_quat(roots[:, [4, 5, 6, 3]]).as_matrix()
        local = (xyz - roots[:, None, :3]) @ rot
        local[:, :, 2] = xyz[:, :, 2]
        limbs.append(local)
        if progress and (tick % 10 == 0 or tick == ticks - 1):
            progress((tick + 1) / ticks)
    poses = np.stack(poses)
    samples = poses[1:].reshape(-1, 2, 36)
    metrics = [
        measure(
            samples[:, i],
            np.array(limbs)[:, i],
            np.array(torques).reshape(-1, 2, 29)[:, i],
            np.array(speeds).reshape(-1, 2, 29)[:, i],
            w.effort_limits.reshape(2, 29)[i],
            ref,
            skill,
            end,
        )
        for i in range(2)
    ]
    before = np.abs(samples[:start, 0, 7:] - samples[:start, 1, 7:]).max()
    # Report numerical lane divergence. This is diagnostic, not part of the controller score.
    shift = poses[:, 36:38] - poses[:, :2]
    distance = np.linalg.norm(shift - shift[0], axis=1)
    return {
        "skill": skill,
        "force_n": force,
        "phase": phase,
        "direction": direction,
        "force_world_n": push[1].tolist(),
        "start_frame": start,
        "end_frame": end,
        "impulse_ns": force * DURATION / HZ,
        "pre_push_max_joint_delta_rad": float(before),
        "peak_separation_change_m": float(distance.max()),
        "clean": metrics[0],
        "pushed": metrics[1],
        "qpos": poses.round(7).tolist(),
    }


def evaluate(w, raw, schedule, progress=None):
    start = time.monotonic()
    results = []
    with Worker(raw) as worker:
        for i, case in enumerate(schedule):

            def update(fraction, i=i, case=case):
                if progress:
                    progress(i, case[0], (i + fraction) / len(schedule))

            results.append(trial(w, worker, case, update))
        calls = worker.requests
    hashes = {
        s: hashlib.sha256(
            b"".join(
                np.ascontiguousarray(w.clips[s][key]).tobytes()
                for key in ("joint_pos", "body_pos", "body_quat")
            )
        ).hexdigest()
        for s in sorted({s[0] for s in schedule})
    }
    return {
        "contract": CONTRACT,
        "protocol": PROTOCOL,
        "robot": w.robot_model,
        "backend": w.backend,
        "mujoco": mujoco.__version__,
        "control_hz": HZ,
        "physics_hz": 200,
        "motor_delay_ms": 10,
        "arm_delay_ms": 0,
        "model_sha256": hashlib.sha256(raw).hexdigest(),
        "skill_sha256": hashes,
        "controller_calls": calls,
        "elapsed_s": round(time.monotonic() - start, 3),
        "trials": results,
        "clean_passes": sum(r["clean"]["passed"] for r in results),
        "pushed_passes": sum(r["pushed"]["passed"] for r in results),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("--backend", choices=["mjlab", "mujoco"], default="mjlab")
    p.add_argument("--skill", choices=(*SKILLS, "suite"), default="suite")
    p.add_argument("--force", type=int, default=80)
    p.add_argument("--direction", choices=DIRECTIONS, default="right")
    p.add_argument("--phase", choices=PHASES, default="extension")
    p.add_argument(
        "--repeats", type=int, default=1, help="Repeat one skill up to ten times"
    )
    p.add_argument(
        "--output", type=Path, default=Path("fighter/output/evaluation.json")
    )
    args = p.parse_args()
    schedule = cases(args.skill, args.force, args.direction, args.phase, args.repeats)
    report = evaluate(make_world(args.backend), args.checkpoint.read_bytes(), schedule)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.write_text(json.dumps(report, allow_nan=False))
    print({k: v for k, v in report.items() if k != "trials"})
