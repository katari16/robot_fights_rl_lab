"""One uninterrupted 1x simulation replay with both G1s using the candidate library."""

import argparse
from pathlib import Path

import mujoco as mj
import numpy as np
import torch
from PIL import Image, ImageDraw

from fighter.specialists.train import atomic_json

from .arena import gpu
from .spar_video import check_points
from .strike_video import BOLD, MONO, NAVY, TEAL, encode, view
from .velocity_final import experimental_combat


def simulate(path, count=32, steps=400):
    m = experimental_combat(count, path)
    a = m.a
    rng = np.random.default_rng(451278)
    m.start(
        rng.uniform(0.505, 0.65, count),
        rng.integers(10**6, 10**7, count),
        rng.uniform(-0.09, 0.09, count),
    )
    a.safety.zero_()
    # Deterministic requests for both seats. Delay the second fighter slightly,
    # and keep the original GigaBrain step and turn actions available.
    plan = torch.tensor(
        [[18, 21, 24, 28, 21, 18], [21, 24, 18, 24, 28, 21]], device=m.device
    )
    index = m.ids % 2
    slot = torch.zeros_like(index)
    delay = (m.ids // 2 % 18 + 5) * index
    frames = []
    for t in range(steps):
        _, mask, _ = m.observe()
        target = plan[index, slot % plan.shape[1]]
        valid = mask[m.ids, target]
        turn = torch.where(mask[:, 6], 6, torch.where(mask[:, 7], 7, 0))
        step = torch.where(mask[:, 2], 2, torch.where(mask[:, 3], 3, turn))
        act = torch.where(t >= delay, torch.where(valid, target, step), 0)
        started = m.advance(act, mask)
        slot += started & (act == target)
        frames.append(
            torch.cat(
                [
                    a.q.view(count, 72),
                    a.score[:, 0].view(count, 2),
                    a.score[:, 1].view(count, 2),
                    m.started.view(count, 2),
                    a.tracker.skill.view(count, 2),
                ],
                1,
            )
        )
    status = a.check()
    if m.errors.any():
        raise ValueError("Invalid request")
    data = torch.stack(frames).cpu().numpy()
    allowed = (
        (
            (a.safety[:, 1] <= 1)
            & (a.safety[:, 2] < 0.02)
            & (a.safety[:, 3] < 0.05 * steps * a.substeps * 29)
            & ~a.lost
            & a.upright()
        )
        .view(count, 2)
        .all(1)
        .cpu()
        .numpy()
    )
    strikes = [
        m.names.index(k + "@search")
        for k in ("left_punch", "right_punch", "right_side_kick")
    ]
    starts = data[:, :, 76:78].astype(int)
    included = np.stack([(starts == k).any((0, 2)) for k in strikes]).all(0)
    scores = data[-1, :, 72:74]
    ids = np.flatnonzero(allowed & included & (scores.min(1) > 0))
    if not len(ids):
        raise ValueError("No complete two-sided example")
    values = scores[ids].sum(1)
    w = ids[np.argmin(abs(values - np.median(values)))]
    rows = data[:, w]
    check_points(rows[:, 72:74], rows[:, 74:76], starts[:, w], strikes)
    status.update(
        {
            "world": int(w),
            "worlds": count,
            "both_score_all_moves_and_pass": len(ids),
            "both_within_limits_and_upright": int(allowed.sum()),
            "score": scores[w].astype(int).tolist(),
            "commands": {m.names[k]: int((starts[:, w] == k).sum()) for k in strikes},
            "library": a.repertoire.digest,
        }
    )
    return rows, status, a.model, m.names


def render(rows, model, names):
    d = mj.MjData(model)
    for i in range(model.ngeom):
        g = model.geom(i)
        if g.bodyid[0] == 0 and g.pos[1] < -1.42:
            g.rgba[3] = 0
    model.vis.global_.offwidth = 1280
    model.vis.global_.offheight = 720
    cam = mj.MjvCamera()
    cam.distance = 2.19
    cam.elevation = -10
    cam.azimuth = 106
    cam.lookat[2] = 0.66
    labels = {
        "left_punch": "Left punch",
        "right_punch": "Right punch",
        "right_side_kick": "Right kick",
        "hold": "Guard",
    }

    def title(i):
        key = names[int(i)].split("@")[0]
        return labels.get(key, key.replace("_", " ").capitalize())

    with mj.Renderer(model, 720, 1280) as renderer:
        for i, row in enumerate(rows):
            cam.lookat[:2] += 0.08 * ((row[:2] + row[36:38]) * 0.5 - cam.lookat[:2])
            frame = Image.fromarray(view(model, d, renderer, cam, row[:72]))
            draw = ImageDraw.Draw(frame)
            draw.rectangle((0, 0, 1280, 56), fill=NAVY)
            draw.text(
                (24, 28),
                "Red    /    " + title(row[78]),
                font=BOLD,
                fill="#ff9596",
                anchor="lm",
            )
            draw.text(
                (640, 28),
                f"{int(row[72])}    :    {int(row[73])}",
                font=BOLD,
                fill="white",
                anchor="mm",
            )
            draw.text(
                (1256, 28),
                title(row[79]) + "    /    Blue",
                font=BOLD,
                fill="#9fcaff",
                anchor="rm",
            )
            draw.rectangle((0, 678, 1280, 720), fill=NAVY)
            draw.text(
                (24, 699),
                "GigaBrain    /    Scripted commands    /    MuJoCo Warp    500 Hz",
                font=MONO,
                fill="white",
                anchor="lm",
            )
            draw.text(
                (1256, 699),
                f"{(i + 1) / 50:4.2f} s    /    1×",
                font=MONO,
                fill=TEAL,
                anchor="rm",
            )
            yield frame


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("motions", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    with gpu():
        rows, status, model, names = simulate(args.motions)
    print(status)
    atomic_json(args.output / "exchange.json", status)
    np.savez(args.output / "exchange.npz", trace=rows, names=names)
    encode(args.output / "G1-exchange.mp4", render(rows, model, names))
