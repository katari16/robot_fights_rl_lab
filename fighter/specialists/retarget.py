"""Fit only strikes to the boxing G1. Output is a kinematic reference, never a policy."""

import argparse
import hashlib
from pathlib import Path

import mujoco as mj
import numpy as np
from evaluation.run import HARDWARE_TO_POLICY
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from fighter.model import build_spec, library, nominal, speed_limits
from fighter.specialists import RETARGETED
from fighter.specialists.train import RATE, atomic_json

BOXING = "RoboStriker-Preview/source/whole_body_tracking/whole_body_tracking/motions/boxing_20251226"
KICK = "GR00T-WholeBodyControl/gear_sonic_deploy/reference/example/neutral_kick_R_001__A543"
SOURCES = {
    "left_punch": (
        BOXING + "/kangning-041.npz",
        "1f4f198b20f483266f1ab364da64641c853977b41ee599ac845313452cd32ccf",
        628,
    ),
    "right_punch": (
        BOXING + "/kangning-043.npz",
        "cfee2d46b7a3b20f0227f4b486e8067f5410c1d444e11686da0192f69f546011",
        556,
    ),
    "right_kick": (
        KICK + "/body_pos.csv",
        "5005f2babd28afb97707e78f67fff561350e1fa0664f799de6ca32046524170a",
        52,
    ),
}
SOURCES["right_knee"] = SOURCES["right_kick"]


def smooth(x):
    u = np.clip(x, 0, 1)
    return u * u * (3 - 2 * u)


def guard():
    # Match the loose GigaBrain guard in planner.boxing.prepare.
    q = nominal().astype(float)
    q[22:] = library()["guard"]["joint_pos"][55, 15:]
    q[[22, 29]] = 0.02
    q[[23, 30]] = 0.25, -0.25
    q[[25, 32]] = -0.15
    return q


def fit(model, data, q, indices, site, goal, regularization=0.022):
    """Match the target in metres while regularizing toward the source pose."""
    lo, hi = model.jnt_range[indices - 6].T
    lo, hi = lo + 0.035, hi - 0.035
    for row, target in zip(q, goal, strict=True):
        data.qpos[:36] = row
        seed = row[indices].clip(lo, hi)

        def error(x, target=target, seed=seed):
            data.qpos[indices] = x
            mj.mj_kinematics(model, data)
            # Kinematics updates the body frames. The site uses a rigid offset.
            return np.r_[site() - target, regularization * (x - seed)]

        row[indices] = least_squares(error, seed, bounds=(lo, hi), max_nfev=14).x


def punch(model, data, path, peak, left):
    t = np.arange(-18, 20)
    frames = peak + t
    with np.load(path, allow_pickle=False) as capture:
        if capture["fps"].item() != RATE:
            raise ValueError("Unexpected boxing frame rate")
        p = capture["body_pos_w"][frames]
        r = capture["body_quat_w"][frames]
        joints = capture["joint_pos"][frames][:, HARDWARE_TO_POLICY]
    wrist = 28 if left else 29
    sign = 1 if left else -1
    point = (
        p[:, wrist]
        - p[:, 0]
        + Rotation.from_quat(r[:, wrist][:, [1, 2, 3, 0]]).apply(
            [0.11, -sign * 0.01, 0]
        )
    )
    yaw = Rotation.from_quat(r[:, 0][:, [1, 2, 3, 0]]).as_euler("ZYX")[:, 0]
    target = Rotation.from_euler("z", -yaw).apply(point)
    home = guard()
    q = np.tile(home, (len(t), 1))
    fade = smooth((t + 17) / 10) * smooth((18 - t) / 10)
    arm = np.arange(22, 29) if left else np.arange(29, 36)
    q[:, 19:22] += fade[:, None] * (joints[:, 12:15] - home[19:22]) * [0.99, 0.65, 0.72]
    q[:, arm] += fade[:, None] * (joints[:, arm - 7] - home[arm])
    # The second glove stays in guard. Fit the boxing glove center, not a bare wrist.
    other = 29 if left else 22
    q[:, other] -= fade * 0.33
    q[:, other + 3] -= fade * 0.36
    glove = model.geom("g1_0/" + ("left" if left else "right") + "_hand_collision")
    body = data.body(int(glove.bodyid[0]))

    def site():
        return body.xpos + body.xmat.reshape(3, 3) @ glove.pos

    data.qpos[:36] = home
    mj.mj_kinematics(model, data)
    origin = site()
    # Leave space for the glove during chamber and retraction.
    target[:, 1] = sign * np.maximum(0.065, sign * target[:, 1])
    target[:, 0] += 0.035 * smooth((target[:, 0] - 0.38) / 0.18)
    goal = origin + fade[:, None] * (target + q[:, :3] - origin)
    fit(model, data, q, arm[:4], site, goal)
    return q, frames, site


def leg(model, data, path, peak, knee):
    # The capture includes an approach step. Keep the swing only. The support
    # ankle remains planted in our own stance and the root follows its constraint.
    p = np.loadtxt(path, delimiter=",", skiprows=1).reshape(-1, 14, 3)
    t = np.arange(-32, 38)
    frames = peak + t
    if knee:
        # Use the chamber on the way up and back. Omit the ankle extension.
        frames = np.where(t < 0, peak + t - 4, peak + t + 7)
    trace = p[frames, 5 if knee else 6] - p[frames, 3]
    target = trace[:, [1, 0, 2]] * [1, -1, 1]
    home = guard()
    q = np.tile(home, (len(t), 1))
    support = data.body("g1_0/left_ankle_roll_link")
    joint = data.body("g1_0/right_" + ("knee_link" if knee else "ankle_roll_link"))

    def site():
        return joint.xpos.copy()

    data.qpos[:36] = home
    mj.mj_kinematics(model, data)
    anchor = support.xpos.copy()
    origin = site()
    load = smooth((t + 30) / 19) * smooth((34 - t) / 19)
    q[:, 8] -= 0.164 * load
    q[:, 12] += 0.164 * load
    q[:, 19] += 0.14 * load
    q[:, 20] += 0.065 * load
    q[:, 21] -= 0.14 * load
    q[:, 22] -= 0.5 * load
    q[:, 25] -= 0.32 * load
    q[:, 29] -= 0.5 * load
    q[:, 30] -= 0.4 * load
    q[:, 32] -= 0.54 * load
    for row in q:
        data.qpos[:36] = row
        mj.mj_kinematics(model, data)
        row[:3] += anchor - support.xpos
    phase = smooth((frames - 31) / 12) * smooth((81 - frames) / 13)
    # A shorter lateral arc clears the stance leg without carrying over the
    # source's running start or crossing the feet. Preserve the measured lift.
    target[:, 1] = np.clip(0.36 * target[:, 1] - 0.14, -0.265, -0.135)
    target[:, 0] = np.maximum(target[:, 0], 0.07 if knee else -0.11)
    target[:, 2] = np.minimum(target[:, 2], 0.815 if knee else 0.82)
    if knee:
        # Fold the lower leg while fitting the measured knee path.
        q[:, 16] += 1.83 * phase
        q[:, 17] -= 0.22 * phase
    else:
        q[:, 16] += phase * np.clip(
            2.2 - 2.7 * np.maximum(0, target[:, 0] - 0.15), -0.24, 1.58
        )
    q[:, 13] -= 1.5 * phase
    goal = origin + phase[:, None] * (target + anchor - origin)
    fit(model, data, q, np.array([13, 14] if knee else [13, 14, 15, 16]), site, goal)
    return q, frames, site


def refine_leg(q, frames, model, data, knee):
    """Two-G1 pilot fit. Keep the captured swing and adjust its stance and phase."""
    from scipy.interpolate import PchipInterpolator

    # Lateral hip, hip yaw, trunk turn, knee flexion, hip flexion, lift lead,
    # support roll and extra frames near extension. Selected on development starts.
    roll, yaw, turn, fold, pitch, lead, shift, extra = (
        (-0.264, -0.13, 0.075, -0.332, -0.227, 1.04, 0.038, 14)
        if knee
        else (-0.229, -0.363, 0.359, 0.234, -0.094, 0.74, 0.044, 10)
    )
    q = q.copy()
    t = np.arange(len(q))
    w = smooth((t - 11) / 13) * smooth((59 - t) / 13)
    q[:, [14, 15, 19, 16, 13, 8, 12]] += w[:, None] * [
        roll,
        yaw,
        -turn,
        fold,
        pitch,
        shift,
        -shift,
    ]
    q[:, 13] = np.interp(t + lead * w, t, q[:, 13])
    q[:, 16] = np.interp(t - lead * 0.2 * w, t, q[:, 16])
    at = np.r_[t[:31], np.linspace(31, 35, extra + 4, endpoint=False), t[35:]]
    q = PchipInterpolator(t, q, axis=0)(at)
    if knee:
        # Only borrow the support and guard from the old skill. The striking
        # leg keeps the chamber extracted from the measured kick.
        from fighter.planner.skill_search import trajectories

        stance = trajectories("right_knee", [None])[0]
        u = np.linspace(0, 1, len(q))
        ref = PchipInterpolator(np.linspace(0, 1, len(stance)), stance, axis=0)(u)
        blend = (smooth(u / 0.18) * smooth((1 - u) / 0.18))[:, None]
        q[:, :13] += 0.359 * blend * (ref[:, :13] - q[:, :13])
        q[:, 19:] += 1.081 * blend * (ref[:, 19:] - q[:, 19:])
        w = smooth((u - 0.18) / 0.19) * smooth((0.82 - u) / 0.19)
        q[:, [14, 13, 8, 12, 7, 10, 11]] += w[:, None] * [
            -0.058,
            -0.042,
            0.014,
            -0.014,
            -0.018,
            0.036,
            -0.018,
        ]
        q[:, 13:19] = PchipInterpolator(u, q[:, 13:19], axis=0)(u + 0.013 * w)
        clock = np.linspace(0, 1, len(q) - 1)
        q = PchipInterpolator(u, q, axis=0)(clock)
        at = np.interp(clock, u, at)
    q[:, 3:7] /= np.linalg.norm(q[:, 3:7], axis=1, keepdims=True)
    foot = data.body("g1_0/left_ankle_roll_link")
    data.qpos[:36] = q[0]
    mj.mj_kinematics(model, data)
    origin = foot.xpos.copy()
    for row in q:
        data.qpos[:36] = row
        mj.mj_kinematics(model, data)
        row[:3] += origin - foot.xpos
    q[[0, -1]] = guard()
    return q, np.interp(at, t, frames)


def build(external, destination):
    model = build_spec("boxing_agile").compile()
    data = mj.MjData(model)
    data.qpos[36] = 2.0
    destination.mkdir(parents=True, exist_ok=True)
    records = {}
    for skill, (name, sha, peak) in SOURCES.items():
        path = external / name
        if hashlib.sha256(path.read_bytes()).hexdigest() != sha:
            raise ValueError(f"Unverified capture {name}")
        if skill.endswith("punch"):
            q, frames, site = punch(model, data, path, peak, skill.startswith("left"))
        else:
            q, frames, site = leg(model, data, path, peak, skill == "right_knee")
        home = guard()
        # Smooth IK branch changes. Never speed up playback to gain reach.
        for sigma in (1.0, 1.4, 1.9, 2.4, 3.0):
            out = gaussian_filter1d(q, sigma, axis=0, mode="nearest")
            w = smooth(np.minimum(np.arange(len(q)), np.arange(len(q))[::-1]) / 5)
            out = home + w[:, None] * (out - home)
            out[:, 3:7] /= np.linalg.norm(out[:, 3:7], axis=1, keepdims=True)
            ratio = float(
                (abs(np.diff(out[:, 7:], axis=0)) * RATE / speed_limits()).max()
            )
            if ratio <= 0.94:
                break
        if skill in ("right_kick", "right_knee"):
            out, frames = refine_leg(out, frames, model, data, skill == "right_knee")
            ratio = float(
                (abs(np.diff(out[:, 7:], axis=0)) * RATE / speed_limits()).max()
            )
        lo, hi = model.jnt_range[1:30].T
        if ratio > 1 or (out[:, 7:] < lo).any() or (out[:, 7:] > hi).any():
            raise ValueError(f"{skill} outside position or speed limits ({ratio:.3f})")
        xyz = []
        support = []
        floor = 0.0
        for row in out:
            data.qpos[:36] = row
            mj.mj_fwdPosition(model, data)
            support.append(data.body("g1_0/left_ankle_roll_link").xpos.copy())
            for contact in data.contact:
                sides = [
                    model.geom(int(g)).name.startswith("g1_0/") for g in contact.geom
                ]
                if all(sides) and contact.dist < -0.001:
                    raise ValueError(f"{skill} self intersection at frame {len(xyz)}")
                if any(sides) and not all(sides):
                    floor = min(floor, float(contact.dist))
            xyz.append(site())
        slip = float(np.linalg.norm(np.array(support) - support[0], axis=1).max())
        if slip > 0.002 or floor < -0.005:
            raise ValueError(f"{skill} invalid support or ground clearance")
        xyz = np.asarray(xyz)
        i = int(np.argmax(xyz[:, 0]))
        target = destination / (skill + ".npz")
        np.savez(target, qpos=out, fps=RATE, source_frames=frames)
        records[skill] = {
            "source": name,
            "source_sha256": sha,
            "frames": len(out),
            "peak": i,
            "sha256": hashlib.sha256(target.read_bytes()).hexdigest(),
            "support_drift_m": slip,
            "floor_overlap_m": -floor,
            "speed_ratio": ratio,
            "reach_m": float(xyz[i, 0]),
            "height_m": float(xyz[i, 2]),
            "peak_forward_mps": float(np.diff(xyz[:, 0]).max() * RATE),
            "smoothing": sigma,
        }
        print(skill, records[skill])
    atomic_json(destination / "manifest.json", records)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("external", type=Path)
    build(parser.parse_args().external, RETARGETED)
