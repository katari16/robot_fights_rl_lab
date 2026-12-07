"""Sparse authored G1 poses conditioning Kimodo; not motor commands."""

import xml.etree.ElementTree as ET
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SCENE = (
    ROOT / "external/giga-brain-wbc/giga_brain_wbc/assets/g1/mjcf/benchmark_scene.xml"
)


def aim_limb(qpos, side, limb, target):
    """Solve a sparse pose constraint at the actual G1 collision surface."""
    import mujoco
    from scipy.optimize import least_squares

    model = mujoco.MjModel.from_xml_path(str(SCENE))
    data = mujoco.MjData(model)
    words = (
        ("shoulder", "elbow", "wrist") if limb == "hand" else ("hip", "knee", "ankle")
    )
    ids = [
        j
        for j in range(model.njnt)
        if model.joint(j).name.startswith(side + "_")
        and any(w in model.joint(j).name for w in words)
    ]
    addresses = model.jnt_qposadr[ids]
    original = qpos[addresses].copy()
    geom = model.geom(
        f"{side}_hand_collision" if limb == "hand" else f"{side}_foot_box_collision"
    ).id

    def residual(angles):
        data.qpos[:] = qpos
        data.qpos[addresses] = angles
        mujoco.mj_forward(model, data)
        return np.r_[10 * (data.geom_xpos[geom] - target), 0.03 * (angles - original)]

    result = least_squares(
        residual,
        original,
        bounds=(model.jnt_range[ids, 0] + 0.01, model.jnt_range[ids, 1] - 0.01),
        max_nfev=200,
    )
    qpos = qpos.copy()
    qpos[addresses] = result.x
    residual(result.x)
    if np.linalg.norm(data.geom_xpos[geom] - target) > 0.025:
        raise ValueError(f"Unreachable {side} {limb} target")
    return qpos


def make_constraints(skill, converter, skeleton, frames, fps):
    import torch
    from kimodo.constraints import FullBodyConstraintSet

    nominal = np.fromstring(
        ET.parse(SCENE).find("keyframe/key[@name='knees_bent']").get("qpos"), sep=" "
    )
    joints = [
        j.get("name")
        for j in ET.parse(SCENE.parent / "benchmark_g1.xml").findall("worldbody//joint")
    ]

    def pose(values, **root):
        q = nominal.copy()
        for name, value in values.items():
            q[7 + joints.index(name + "_joint")] = value
        for axis, value in root.items():
            q["xyz".index(axis)] = value
        return q

    guard_values = {
        "left_shoulder_pitch": -0.2,
        "right_shoulder_pitch": -0.2,
        "left_elbow": -0.6,
        "right_elbow": -0.6,
    }
    guard = pose(guard_values)
    strike = guard.copy()
    if "punch" in skill:
        side = skill.split("_")[0]
        # G1's elbow zero has a bent forearm: extension is near +pi/2.
        # Match shoulder and elbow angles to send the hand forward at chest height.
        strike = pose(
            {
                **guard_values,
                f"{side}_shoulder_pitch": -1.25,
                f"{side}_shoulder_roll": 0.05 if side == "left" else -0.05,
                f"{side}_elbow": 1.25,
                "waist_yaw": -0.08 if side == "left" else 0.08,
            }
        )
        strike = aim_limb(strike, side, "hand", np.array([0.50, 0.0, 0.97]))
    elif "kick" in skill:
        side = skill.split("_")[0]
        support = "left" if side == "right" else "right"
        sign = 1 if side == "right" else -1
        strike = pose(
            {
                **guard_values,
                f"{side}_hip_pitch": -1.6,
                f"{side}_knee": 0.2,
                f"{side}_ankle_pitch": 0.1,
                f"{support}_hip_roll": -0.16 * sign,
                f"{support}_ankle_roll": 0.16 * sign,
                "waist_pitch": -0.1,
            },
            y=0.095 * sign,
        )
        strike = aim_limb(strike, side, "foot", np.array([0.56, -0.01 * sign, 0.63]))
    elif skill in ("step_forward", "step_back"):
        strike = guard.copy()
        strike[0] = 0.15 if skill == "step_forward" else -0.15
    # Full-body constraints mark nominal entry, preparation, strike, return,
    # and settled recovery. Kimodo supplies all intermediate frames.
    poses = np.stack([nominal, guard, strike, guard, nominal])
    phases = [0, 0.22, 0.48, 0.68, 1]
    if "kick" in skill:
        chamber = pose(
            {
                **guard_values,
                f"{side}_hip_pitch": -2.0,
                f"{side}_knee": 2.5,
                f"{support}_hip_roll": -0.16 * sign,
                f"{support}_ankle_roll": 0.16 * sign,
                "waist_pitch": -0.1,
            },
            y=0.095 * sign,
        )
        chamber = aim_limb(chamber, side, "foot", np.array([0.15, -0.01 * sign, 0.50]))
        poses = np.stack([nominal, guard, chamber, strike, chamber, guard, nominal])
        phases = [0, 0.16, 0.34, 0.48, 0.62, 0.80, 1]
    if "step_" in skill:
        poses[3:, 0] = strike[0]
    motion = converter.qpos_to_motion_dict(
        torch.tensor(poses, dtype=torch.float32, device="cuda"), fps
    )
    indices = torch.tensor(
        [min(round(frames * p), frames - 1) for p in phases], device="cuda"
    )
    constraints = [
        FullBodyConstraintSet(
            skeleton, indices, motion["posed_joints"], motion["global_rot_mats"]
        )
    ]
    return constraints, poses, indices.cpu().numpy()


def project_keyframes(qpos, poses, indices):
    """Restore sparse physical pose targets after Kimodo's hinge projection.

    Smooth residual correction preserves generated motion between constraints.
    This is kinematic correction; qualification still decides executability.
    """
    from scipy.interpolate import PchipInterpolator
    from scipy.spatial.transform import Rotation, Slerp

    result = qpos.copy()
    times = np.arange(len(qpos))
    columns = np.r_[0:3, 7:36]
    delta = poses[:, columns] - qpos[indices][:, columns]
    result[:, columns] += PchipInterpolator(indices, delta, axis=0)(times)
    rotations = Rotation.from_quat(qpos[:, [4, 5, 6, 3]])
    target = Rotation.from_quat(poses[:, [4, 5, 6, 3]])
    correction = Slerp(indices, target * rotations[indices].inv())(times)
    result[:, 3:7] = (correction * rotations).as_quat()[:, [3, 0, 1, 2]]
    return result
