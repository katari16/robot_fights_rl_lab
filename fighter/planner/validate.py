"""Measure each clip in both starting slots with independent AGILE delays."""

import argparse
import time

import numpy as np
import torch

from fighter.specialists.train import atomic_json

from . import CLIPS, STORE
from .arena import Arena, gpu


def validate(a):
    n = a.n
    tr = a.tracker
    which = np.arange(n) % len(CLIPS)
    side = (np.arange(n) // len(CLIPS)) % 2
    idx = torch.as_tensor(2 * np.arange(n) + side, device="cuda")
    actions = torch.zeros(2 * n, dtype=torch.long, device="cuda")
    actions[idx] = torch.tensor(which, device="cuda")
    gaps = np.where(
        np.isin(which, [2, 3, 4]),
        0.55 + 0.025 * ((np.arange(n) // (2 * len(CLIPS))) % 5),
        1.6,
    )
    a.reset(gaps, np.arange(n) + 90873)
    a.step(50)
    init = a.q[idx].clone()
    accepted = a.command(actions)
    if not accepted.all().item():
        raise ValueError("Invalid neutral start")
    limits = torch.as_tensor(
        a.model.jnt_range[a.model.actuator_trnid[:29, 0]], device="cuda"
    )
    vals = []
    length = int(tr.length.max().item())
    start = time.monotonic()
    for _ in range(length + 50):
        ref = tr.joints[
            tr.offset[tr.skill] + torch.minimum(tr.length[tr.skill] - 1, tr.frame)
        ]
        a.step(1)
        joints = a.q[:, 7:]
        rmse = (joints[:, tr.to_policy] - ref).square().mean(1)
        violation = (
            torch.maximum(limits[:, 0] - joints, joints - limits[:, 1])
            .amax(1)
            .clamp_min(0)
        )
        speed = a.v[:, 6:].abs()
        vals.append(
            torch.stack(
                [
                    rmse,
                    violation,
                    speed.amax(1),
                    (speed / a.params[3]).amax(1),
                    (a.ctrl.view(-1, 29).abs() >= a.params[2] * 0.999).float().mean(1),
                ],
                1,
            )[idx]
        )
    safety = a.check()
    elapsed = time.monotonic() - start
    d = (a.q[idx, :2] - init[:, :2]) * (1 - 2 * (idx % 2))[:, None]

    def yaw(q):
        return torch.atan2(
            2 * (q[:, 3] * q[:, 6] + q[:, 4] * q[:, 5]),
            1 - 2 * (q[:, 5] ** 2 + q[:, 6] ** 2),
        )

    angle = yaw(a.q[idx]) - yaw(init)
    stats = torch.stack(vals)
    final = (
        torch.cat(
            [
                a.lane[idx],
                d,
                torch.atan2(angle.sin(), angle.cos())[:, None],
                stats.amax(0)[:, 1:4],
                stats.mean(0)[:, 0:1].sqrt(),
                stats.mean(0)[:, 4:],
                a.upright()[idx, None],
            ],
            1,
        )
        .cpu()
        .numpy()
    )
    extra = a.safety[idx].cpu().numpy()
    rows = {}
    for i, name in enumerate(CLIPS):
        x = final[which == i]
        sub = extra[which == i]
        direction = {
            5: x[:, 13],
            6: -x[:, 13],
            7: x[:, 15],
            8: -x[:, 15],
            9: x[:, 14],
            10: -x[:, 14],
        }.get(i)
        ok = (
            (x[:, 21] > 0)
            & (x[:, 11] > 0.55)
            & (x[:, 12] > 0.7)
            & (sub[:, 1] <= 1)
            & (sub[:, 2] < 0.02)
        )
        if direction is not None:
            ok &= direction > 0.06
        rows[name] = {
            "n": len(x),
            "passed": int(ok.sum()),
            "upright": int(x[:, 21].sum()),
            "hits": int(x[:, 0].sum()),
            "mean_forward_ns": float(x[:, 1].mean()),
            "peak_n": float(x[:, 2].max()),
            "delta_xy_yaw": x[:, 13:16].mean(0).tolist(),
            "min_z": float(x[:, 11].min()),
            "min_up": float(x[:, 12].min()),
            "max_violation_rad": float(sub[:, 2].max()),
            "peak_rad_s": float(sub[:, 0].max()),
            "max_speed_ratio": float(sub[:, 1].max()),
            "rmse_rad": float(x[:, 19].mean()),
            "saturation_fraction": float(
                sub[:, 3].mean() / (29 * safety["physics_ticks"])
            ),
            "contact_seconds": float(sub[:, 4].mean()),
        }
        print(name, rows[name], flush=True)
    return dict(hz=a.substeps * 50, worlds=n, seconds=elapsed, **safety, skills=rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--hz", type=int, default=500)
    p.add_argument("--worlds", type=int, default=132)
    args = p.parse_args()
    with gpu():
        report = validate(Arena(args.worlds, args.hz))
        atomic_json(STORE / f"validation_{args.hz}.json", report)
