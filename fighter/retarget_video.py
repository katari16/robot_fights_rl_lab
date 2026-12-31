"""Fit manually reviewed robot landmarks to a bounded G1 reference.

This is partial monocular retargeting. The camera, depth and support pose are
assumptions; the result is a candidate for physics qualification, not mocap.
"""

import argparse
import hashlib
import json
from pathlib import Path

import mujoco
import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.optimize import least_squares

from fighter.keyframes import SCENE
from fighter.model import nominal, speed_limits


def projection(azimuth, elevation, roll):
    a, e, r = azimuth, elevation, roll
    screen = np.array(
        [
            [np.sin(a), np.cos(a), 0],
            [np.sin(e) * np.cos(a), -np.sin(e) * np.sin(a), -np.cos(e)],
        ]
    )
    return np.array([[np.cos(r), -np.sin(r)], [np.sin(r), np.cos(r)]]) @ screen


def fit_camera(points, pixels, initial=None):
    """Weak perspective fitted to torso anchors, independent of arm targets."""
    initial = (
        initial
        if initial is not None
        else np.array([0.7, 0.65, 0.0, 1000.0, 0.0, 1000.0])
    )

    def residual(x):
        predicted = x[3] * (points @ projection(*x[:3]).T) + x[4:]
        # Roll/elevation priors resolve the ambiguous planar torso fit.
        return np.r_[
            (predicted - pixels).ravel() / 20, x[2] / 0.25, (x[1] - 0.65) / 0.7
        ]

    result = least_squares(
        residual,
        initial,
        bounds=(
            [0.05, 0.1, -0.4, 300, -2000, -2000],
            [1.5, 1.3, 0.4, 3000, 3000, 3000],
        ),
    )
    x = result.x
    predicted = x[3] * (points @ projection(*x[:3]).T) + x[4:]
    return x, float(np.sqrt(np.mean((predicted - pixels) ** 2)))


def fit_frame(model, data, frame, previous=None, camera_initial=None):
    q = nominal()
    anchor_names = [
        f"{s}_{j}_link"
        for j in ("shoulder_pitch", "hip_pitch")
        for s in ("right", "left")
    ]
    data.qpos[:] = q
    mujoco.mj_forward(model, data)
    anchors = np.array([data.xpos[model.body(n).id] for n in anchor_names])
    pixels = np.array([frame["points"][n] for n in anchor_names], float)
    camera, camera_error = fit_camera(anchors, pixels, camera_initial)
    ids = [
        j
        for j in range(model.njnt)
        if any(w in model.joint(j).name for w in ("shoulder", "elbow"))
    ]
    addresses = model.jnt_qposadr[ids]
    for side in ("right", "left"):
        q[model.jnt_qposadr[model.joint(f"{side}_shoulder_pitch_joint").id]] = -0.5
        q[model.jnt_qposadr[model.joint(f"{side}_elbow_joint").id]] = -0.6
    prior = q[addresses].copy() if previous is None else previous[addresses].copy()
    names = [f"{s}_{j}_link" for s in ("right", "left") for j in ("elbow", "wrist_yaw")]
    targets = np.array([frame["points"][n] for n in names])

    def project(angles):
        data.qpos[:] = q
        data.qpos[addresses] = angles
        mujoco.mj_forward(model, data)
        world = np.array([data.xpos[model.body(n).id] for n in names])
        return camera[3] * (world @ projection(*camera[:3]).T) + camera[4:]

    def residual(angles):
        return np.r_[(project(angles) - targets).ravel() / 20, 0.15 * (angles - prior)]

    low, high = model.jnt_range[ids, 0] + 0.02, model.jnt_range[ids, 1] - 0.02
    solution = least_squares(
        residual, np.clip(prior, low, high), bounds=(low, high), max_nfev=500
    )
    predicted = project(solution.x)
    q[addresses] = solution.x
    report = {
        "time_s": frame["time_s"],
        "camera": camera.tolist(),
        "camera_rmse_px": camera_error,
        "arm_rmse_px": float(np.sqrt(np.mean((predicted - targets) ** 2))),
        "predicted_pixels": dict(zip(names, predicted.tolist())),
    }
    return q, report


def retarget(annotation, video, output, *, duration_scale=1.0):
    annotation, video, output = Path(annotation), Path(video), Path(output)
    description = json.loads(annotation.read_text())
    if hashlib.sha256(video.read_bytes()).hexdigest() != description["clip_sha256"]:
        raise ValueError(
            "Video differs from the annotated clip; review timestamps before refitting"
        )
    if not np.isfinite(duration_scale) or duration_scale < 1:
        raise ValueError("duration_scale must be at least one")
    frames = description["frames"]
    times = np.array([f["time_s"] for f in frames])
    if len(times) < 2 or not np.all(np.diff(times) > 0):
        raise ValueError("Annotations need increasing times")
    model = mujoco.MjModel.from_xml_path(str(SCENE))
    data = mujoco.MjData(model)
    poses, fits, previous, camera = [], [], None, None
    for frame in frames:
        previous, fit = fit_frame(model, data, frame, previous, camera)
        camera = np.array(fit["camera"])
        poses.append(previous)
        fits.append(fit)
    # Authored nominal entry/recovery and planted reference feet are explicit.
    # The free base is never imposed on the dynamic simulation.
    times = np.r_[
        0,
        1.2 + (times - times[0]) * duration_scale,
        2.4 + (times[-1] - times[0]) * duration_scale,
    ]
    poses = np.vstack([nominal(), poses, nominal()])
    ticks = np.arange(round(times[-1] * 50) + 1) / 50
    qpos = PchipInterpolator(times, poses, axis=0)(np.minimum(ticks, times[-1]))
    joints = np.flatnonzero(model.jnt_type == mujoco.mjtJoint.mjJNT_HINGE)
    adr = model.jnt_qposadr[joints]
    speed_ratio = float(
        np.max(np.abs(np.diff(qpos[:, 7:], axis=0)) * 50 / speed_limits())
    )
    if np.any(qpos[:, adr] < model.jnt_range[joints, 0]) or np.any(
        qpos[:, adr] > model.jnt_range[joints, 1]
    ):
        raise ValueError("Reference exceeds joint bounds")
    if speed_ratio > 1:
        raise ValueError(f"Reference exceeds joint speed limits: {speed_ratio:.2f}")
    output.mkdir(parents=True, exist_ok=True)
    path = output / (description["candidate"] + ".npz")
    np.savez_compressed(path, qpos=qpos, fps=[50])
    report = {
        "candidate": description["candidate"],
        "source": description["source"],
        "annotation_sha256": hashlib.sha256(annotation.read_bytes()).hexdigest(),
        "clip_sha256": description["clip_sha256"],
        "candidate_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "duration_scale": duration_scale,
        "reference_speed_ratio": speed_ratio,
        "method": "Manual 2D landmarks; weak-perspective torso fit; bounded arm IK",
        "limits": description["limits"],
        "admitted": False,
        "hardware_validated": False,
        "fits": fits,
    }
    path.with_suffix(".json").write_text(json.dumps(report, indent=2) + "\n")
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("annotation", type=Path)
    p.add_argument("video", type=Path)
    p.add_argument(
        "--output", type=Path, default=Path("fighter/output/livestream-candidates")
    )
    p.add_argument("--duration-scale", type=float, default=1.0)
    a = p.parse_args()
    print(
        json.dumps(
            retarget(a.annotation, a.video, a.output, duration_scale=a.duration_scale),
            indent=2,
        )
    )
