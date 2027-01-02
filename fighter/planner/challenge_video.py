"""Render a selected saved challenge replay at its recorded 50 Hz."""

import argparse
import json
from pathlib import Path

import mujoco as mj
from PIL import Image, ImageDraw

from fighter.model import build_spec

from .strike_video import BOLD, MONO, NAVY, TEAL, encode, view


def frames(data, number):
    if data["hz"] != 50 or not 1 <= number <= len(data["bouts"]):
        raise ValueError("Choose a recorded 50 Hz bout by number")
    bout = data["bouts"][number - 1]
    sub = data["submission"]
    names = [data["opponent"]] * 2
    names[bout["seat"]] = sub["username"]
    model = build_spec("boxing_agile").compile()
    for i in range(model.ngeom):
        g = model.geom(i)
        if g.bodyid[0] == 0 and g.pos[1] < -1.42:
            g.rgba[3] = 0
    model.vis.global_.offwidth = 1280
    model.vis.global_.offheight = 720
    physics = mj.MjData(model)
    cam = mj.MjvCamera()
    cam.distance = 2.35
    cam.elevation = -12
    cam.azimuth = 100
    cam.lookat[2] = 0.66
    with mj.Renderer(model, 720, 1280) as renderer:
        for i in range(1, bout["ticks"] + 1):
            q = bout["qpos"][i]
            for axis in (0, 1):
                center = (q[axis] + q[36 + axis]) * 0.5
                cam.lookat[axis] += 0.12 * (center - cam.lookat[axis])
            frame = Image.fromarray(view(model, physics, renderer, cam, q))
            draw = ImageDraw.Draw(frame)
            draw.rectangle((0, 0, 1280, 56), fill=NAVY)
            for side, (x, anchor, color) in enumerate(
                ((24, "lm", TEAL), (1256, "rm", "#c3adff"))
            ):
                clip = data["clips"][bout["clips"][i][side]]
                if clip == "right_side_kick@search":
                    clip = "right kick"
                label = clip.split("@")[0].replace("_", " ")
                draw.text(
                    (x, 28),
                    names[side] + "   /   " + label,
                    font=BOLD,
                    anchor=anchor,
                    fill=color,
                )
            a, b = bout["scores"][i]
            draw.text((640, 28), f"{a}   :   {b}", font=BOLD, fill="white", anchor="mm")
            draw.rectangle((0, 678, 1280, 720), fill=NAVY)
            draw.text(
                (24, 699),
                f"G1 policy arena    /    {sub['mode'].capitalize()}    /    Bout {number} of {len(data['bouts'])}",
                font=MONO,
                fill="white",
                anchor="lm",
            )
            draw.text(
                (1256, 699),
                f"{i / 50:4.2f} s    /    1×",
                font=MONO,
                fill=TEAL,
                anchor="rm",
            )
            yield frame


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("result", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--bout", type=int, default=1)
    args = parser.parse_args()
    encode(args.output, frames(json.loads(args.result.read_text()), args.bout))
