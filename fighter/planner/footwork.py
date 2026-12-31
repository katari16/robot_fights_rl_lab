"""Nominal to nominal candidate references. Admission requires physical trials."""

import numpy as np
import torch
from evaluation.run import EXPECTED_DOF_NAMES
from scipy.spatial.transform import Rotation

from fighter.model import nominal
from fighter.specialists.mirror import reflect

from . import CLIPS


def variants(step):
    backward = step[::-1].copy()
    backward[:, :2] -= backward[:1, :2].copy()
    # Use the same support changes and distribute the yaw or lateral offset
    # over the swing of each foot. All joint offsets fade by recovery.
    turn = step.copy()
    side = step.copy()
    base = nominal()

    def col(name):
        return 7 + list(EXPECTED_DOF_NAMES).index(name + "_joint")

    fraction = np.clip((step[:, 0] - step[0, 0]) / (step[-1, 0] - step[0, 0]), 0, 1)
    smooth = fraction * fraction * (3 - 2 * fraction)
    for q in (turn, side):
        q[:, 0] = base[0]
        for leg in ("left", "right"):
            for joint in ("hip_pitch", "knee", "ankle_pitch"):
                j = col(f"{leg}_{joint}")
                q[:, j] = base[j] + 0.65 * (q[:, j] - base[j])
    r = Rotation.from_quat(step[:, [4, 5, 6, 3]])
    turn[:, 3:7] = (Rotation.from_euler("z", smooth * 0.32) * r).as_quat()[
        :, [3, 0, 1, 2]
    ]
    side[:, 1] += 0.18 * smooth
    for leg in ("left", "right"):
        hip = col(leg + "_hip_pitch")
        swing = (base[hip] - step[:, hip]).clip(-0.32, 0.32)
        turn[:, col(leg + "_hip_yaw")] += 0.55 * swing
        side[:, col(leg + "_hip_roll")] += 0.65 * swing
        side[:, col(leg + "_ankle_roll")] -= 0.45 * swing
    return {
        "step_back": backward,
        "turn_left": turn,
        "turn_right": reflect(turn),
        "step_left": side,
        "step_right": reflect(side),
    }


def adjust_step(tr, fraction):
    """Shorten the sagittal reference in place. Leave the torso and support shifts intact."""
    if not 0 < fraction <= 1:
        raise ValueError("Step fraction must be in (0, 1]")
    idx = CLIPS.index("step_forward")
    offset, length = int(tr.offset[idx]), int(tr.length[idx])
    step = slice(offset, offset + length)
    x = tr.pos[step, 0]
    x.copy_(x[:1].clone() + fraction * (x - x[:1]))
    base = tr.joints.new_tensor(nominal()[7:])[tr.to_policy]
    joints = tr.joints[step]
    mask = torch.tensor(
        [
            name.endswith(("hip_pitch_joint", "knee_joint", "ankle_pitch_joint"))
            for name in EXPECTED_DOF_NAMES
        ],
        device=joints.device,
    )[tr.to_policy]
    if int(mask.sum()) != 6:
        raise ValueError("Unexpected leg mapping")
    joints[:, mask] = base[mask] + fraction * (joints[:, mask] - base[mask])


def use_short_step(q, skill, sides):
    """Latch the reference at command start, so an active step cannot change mid swing."""
    gap = (q[:, :2] - q[sides, :2]).norm(dim=1)
    return (skill == CLIPS.index("step_forward")) & (gap < 0.80)
