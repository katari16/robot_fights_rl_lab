"""Render held-out GigaBrain strikes directly from 50 Hz physics traces."""

import argparse
from pathlib import Path

import mujoco as mj
import numpy as np

from fighter.model import build_spec

from .skill_search import RIVALS
from .strike_video import H, W, encode, pair, verified, view
from .velocity import SKILLS, clean


def choose(rows, side, rival, counter):
    # Hold the starting pose and opponent action fixed across panels. Choose
    # by the new strike's impulse alone, without peeking at the baseline.
    valid = (side == 0) & clean(rows) & (rows[:, 0] > 0)
    eligible = valid & ((rival > 0) & (rival < 5) if counter else (rival == 0))
    ids = np.flatnonzero(eligible)
    if not len(ids):
        raise ValueError("No matching clean contact in this panel")
    values = rows[ids, 2]
    return ids[np.argmin(abs(values - np.median(values)))]


def frames(archive, m, d, renderer, cam, output):
    raw = archive["trace"]
    stats = archive["rows"]
    if (
        archive["skills"].tolist() != list(SKILLS)
        or len(raw) == 0
        or len(archive["labels"]) != 3
    ):
        raise ValueError("Provide a complete confirmation archive")
    for counter in (False, True):
        for i in (2, 0, 1):
            skill = SKILLS[i]
            k = choose(stats[i, -1], archive["side"][i], archive["rival"][i], counter)
            old, new = stats[i, [0, 2], k]
            source = raw[:, i, 0, k]
            result = raw[:, i, 2, k]
            if not np.allclose(source[0, :72], result[0, :72], atol=0.003):
                raise ValueError("Unmatched starts")
            cam.azimuth = 99 if i != 0 else -99
            cam.lookat[:] = [*((result[0, :2] + result[0, 36:38]) * 0.5), 0.66]
            # In the reverse angle, the striking G1 is on the right.
            rival = RIVALS[archive["rival"][i, k]].replace("_", " ")
            title = skill.replace("_", " ").capitalize()
            side = "right" if i == 0 else "left"
            print(skill, rival, k, old[2], new[2], old[10], new[10])

            def caption(name, sample):
                if not sample[0]:
                    return f"{name}     /     No point"
                return f"{name}     /     {sample[10]:.2f} m/s     /     {sample[2]:.1f} N·s"

            for t in range(108 if i == 2 else 68):
                image = pair(
                    view(m, d, renderer, cam, source[t, :72]),
                    view(m, d, renderer, cam, result[t, :72]),
                    f"{title}     /     Opponent command   {rival}",
                    caption("Original", old),
                    caption("GigaBrain search", new),
                    t,
                    f"Striker on the {side}     •     Same start    {archive['gap'][i, k]:.2f} m     •     Forward speed at contact and impulse     •     MuJoCo Warp    500 Hz",
                )
                if not counter and t == round(new[12] * 50) + 1:
                    image.resize((1008, 595)).save(
                        output / (skill + ".jpg"), quality=94
                    )
                yield image


def render(folder, output):
    _, archive = verified(folder, "trials.npz", "summary.json", "sha256")
    output.mkdir(exist_ok=True, parents=True)
    m = build_spec("boxing_agile").compile()
    d = mj.MjData(m)
    for i in range(m.ngeom):
        g = m.geom(i)
        if g.bodyid[0] == 0 and abs(g.pos[1]) > 1.42:
            g.rgba[3] = 0
    m.vis.global_.offwidth = W
    m.vis.global_.offheight = H
    cam = mj.MjvCamera()
    cam.distance = 2.24
    cam.elevation = -9
    with archive, mj.Renderer(m, H, W) as renderer:
        encode(
            output / "G1-comparison.mp4", frames(archive, m, d, renderer, cam, output)
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("output", type=Path)
    render(**vars(parser.parse_args()))
