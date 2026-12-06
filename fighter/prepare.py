"""Resample and screen Kimodo candidates for GigaBrain skill evaluation."""

import argparse
import hashlib
import json
from pathlib import Path

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation, Slerp
from evaluation.run import DEFAULT_MODEL, EXPECTED_DOF_NAMES
from fighter.model import nominal, speed_limits

ROOT = Path(__file__).resolve().parent


def resample(qpos, source_fps, speed=1.0):
    if source_fps <= 0 or not 0 < speed <= 1:
        raise ValueError("FPS must be positive and time scale in (0, 1]")
    times = np.arange(len(qpos)) / source_fps / speed
    new = np.linspace(0, times[-1], round(times[-1] * 50) + 1)
    result = np.stack([np.interp(new, times, x) for x in qpos.T], axis=1)
    result[:, 3:7] = Slerp(times, Rotation.from_quat(qpos[:, [4, 5, 6, 3]]))(
        new
    ).as_quat()[:, [3, 0, 1, 2]]
    return result


def blend(a, b, frames=30):
    t = np.linspace(0, 1, frames)
    t = t**3 * (10 - 15 * t + 6 * t * t)
    q = a[None] * (1 - t[:, None]) + b[None] * t[:, None]
    q[:, 3:7] = Slerp([0, 1], Rotation.from_quat(np.array([a, b])[:, [4, 5, 6, 3]]))(
        t
    ).as_quat()[:, [3, 0, 1, 2]]
    return q


def prepare(path, speed=1.0):
    raw = np.load(path, allow_pickle=False)
    q = raw["qpos"].astype(float)
    if q.ndim != 2 or q.shape[1] != 36 or len(q) < 2 or not np.isfinite(q).all():
        raise ValueError("Expected at least two finite 36-dimensional G1 poses")
    if np.max(np.abs(np.linalg.norm(q[:, 3:7], axis=1) - 1)) > 0.01:
        raise ValueError("Invalid root quaternions")
    q = resample(q, float(raw["fps"][0]), speed)
    q[:, :2] -= q[0, :2]
    start = nominal()
    finish = start.copy()
    finish[:2] = q[-1, :2]
    finish[3:7] = q[-1, 3:7]
    q = np.vstack(
        [
            np.tile(start, (10, 1)),
            blend(start, q[0], 15),
            q,
            blend(q[-1], finish, 20),
            np.tile(finish, (35, 1)),
        ]
    )
    model = mujoco.MjModel.from_xml_path(str(DEFAULT_MODEL))
    ids = np.array([model.joint(n).id for n in EXPECTED_DOF_NAMES])
    limits = model.jnt_range[ids]
    violations = np.maximum(limits[:, 0] - q[:, 7:], q[:, 7:] - limits[:, 1])
    error = float(violations.max())
    velocities = np.gradient(q[:, 7:], 0.02, axis=0)
    # Published motor-class speed ceilings are only an initial kinematic screen;
    # they do not represent the joint torque-speed curve or a hardware approval.
    peak_speed_ratio = float(np.max(np.abs(velocities) / speed_limits()))
    report = {
        "source": str(path),
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "frames": len(q),
        "duration_s": len(q) / 50,
        "time_scale": speed,
        "joint_limit_excess_rad": max(error, 0),
        "peak_speed_ratio": peak_speed_ratio,
        "kinematic_pass": error <= 0.01 and peak_speed_ratio <= 1.0,
        "hardware_validated": False,
    }
    report["kinematic_pass"] = bool(report["kinematic_pass"])
    return q, report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=ROOT / "skills/generated")
    parser.add_argument("--output", type=Path, default=ROOT / "output/candidates")
    parser.add_argument("--speed", type=float, default=1.0)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    report = {}
    for path in sorted(args.source.glob("*_[0-9][0-9].npz")):
        qpos, result = prepare(path, args.speed)
        report[path.stem] = result
        if result["kinematic_pass"]:
            np.savez_compressed(args.output / path.name, qpos=qpos, fps=[50])
        else:
            (args.output / path.name).unlink(missing_ok=True)
        print(path.stem, json.dumps(result), flush=True)
    if not report:
        raise ValueError("No generated candidates found; run fighter.generate first")
    (args.output / "screening.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
