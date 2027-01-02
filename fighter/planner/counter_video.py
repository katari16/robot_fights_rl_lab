"""Render an uninterrupted match or a paired guard comparison from actual poses."""

import argparse
import json
from pathlib import Path

import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw

from fighter.model import build_spec

from .repertoire import NAMES
from .strike_video import BOLD, MONO, NAVY, TEAL, encode, view

RED = "#ff7576"
BLUE = "#81b7ff"


def scene():
    model = build_spec("boxing_agile").compile()
    for i in range(model.ngeom):
        g = model.geom(i)
        if g.bodyid[0] == 0 and g.pos[1] < -1.42:
            g.rgba[3] = 0
    model.vis.global_.offwidth = 1280
    model.vis.global_.offheight = 720
    return model


def camera():
    cam = mj.MjvCamera()
    cam.distance = 2.25
    cam.elevation = -12
    cam.azimuth = 99
    cam.lookat[2] = 0.70
    return cam


def follow(cam, row):
    for axis in (0, 1):
        center = (row[axis] + row[36 + axis]) * 0.5
        cam.lookat[axis] += 0.15 * (center - cam.lookat[axis])


def label(row, side):
    name = NAMES[int(row[92 + side])].replace("_", " ")
    if np.linalg.norm(row[101 + 2 * side : 103 + 2 * side]) > 0.055:
        return "guard" if name in ("hold", "neutral") else name + " + guard"
    return name


def frames(y, seat, opponent, agent="Counter 12"):
    m = scene()
    d = mj.MjData(m)
    cam = camera()
    names = [opponent] * 2
    names[seat] = agent
    with mj.Renderer(m, 720, 1280) as renderer:
        for i, row in enumerate(y[1:], 1):
            follow(cam, row)
            img = Image.fromarray(view(m, d, renderer, cam, row[:72]))
            draw = ImageDraw.Draw(img)
            draw.rectangle((0, 0, 1280, 56), fill=NAVY)
            for s, (x, anchor, color) in enumerate(
                ((24, "lm", RED), (1256, "rm", BLUE))
            ):
                draw.text(
                    (x, 28),
                    names[s] + "   /   " + label(row, s),
                    font=BOLD,
                    anchor=anchor,
                    fill=color,
                )
            draw.text(
                (640, 28),
                f"{int(row[72])}   :   {int(row[80])}",
                font=BOLD,
                anchor="mm",
                fill="white",
            )
            draw.rectangle((0, 677, 1280, 720), fill=NAVY)
            draw.text(
                (24, 699),
                "Unitree G1    /    MuJoCo Warp    /    500 Hz physics",
                font=MONO,
                anchor="lm",
                fill="white",
            )
            draw.text(
                (1256, 699),
                f"{i / 50:4.2f} s    /    1×",
                font=MONO,
                anchor="rm",
                fill=TEAL,
            )
            draw.rectangle((0, 674, round(1280 * i / (len(y) - 1)), 676), fill=TEAL)
            yield img


def probes(trace, ids, seats=None, labels=("Guard only", "Reactive defense")):
    m = scene()
    d = mj.MjData(m)
    with mj.Renderer(m, 720, 640) as renderer:
        for number, idx in enumerate(ids, 1):
            seat = idx % 2 if seats is None else seats[idx]
            cams = [camera(), camera()]
            for i in range(1, len(trace[idx])):
                img = Image.new("RGB", (1280, 720), NAVY)
                for k, cam in enumerate(cams):
                    row = trace[idx + k * (len(trace) // 2), i]
                    cam.distance = 2.48
                    follow(cam, row)
                    img.paste(
                        Image.fromarray(view(m, d, renderer, cam, row[:72])),
                        (640 * k, 0),
                    )
                draw = ImageDraw.Draw(img)
                draw.rectangle((0, 0, 1280, 56), fill=NAVY)
                draw.rectangle((639, 56, 641, 677), fill=NAVY)
                draw.rectangle((0, 677, 1280, 720), fill=NAVY)
                for k, name in enumerate(labels):
                    points = int(trace[idx + k * (len(trace) // 2), i, 80 - seat * 8])
                    draw.text(
                        (24 + 640 * k, 28), name, font=BOLD, anchor="lm", fill="white"
                    )
                    draw.text(
                        (615 + 640 * k, 28),
                        f"Hits taken  {points}",
                        font=MONO,
                        anchor="rm",
                        fill=RED if points else TEAL,
                    )
                draw.text(
                    (24, 699),
                    f"Matched attack {number}    /    Defender wears {'red' if seat == 0 else 'blue'} gloves",
                    font=MONO,
                    anchor="lm",
                    fill="white",
                )
                draw.text(
                    (1256, 699),
                    f"{i / 50:4.2f} s    /    1×",
                    font=MONO,
                    anchor="rm",
                    fill=TEAL,
                )
                yield img


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("output", type=Path)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--bout", type=int)
    mode.add_argument("--probes", type=int, nargs="+")
    mode.add_argument(
        "--published",
        choices=("counter", "selfplay", "defense", "pursuit", "mirror", "evasion"),
    )
    args = p.parse_args()
    if args.published:
        with np.load(args.folder / "replays.npz", allow_pickle=False) as data:
            trace = data[args.published]
        if args.published in ("defense", "evasion"):
            # The three published attacks all had a red defender.
            encode(args.output, probes(trace, [0, 1, 2], seats=[0, 0, 0]))
        else:
            agent = (
                "Pursuit 12"
                if args.published in ("pursuit", "mirror")
                else "Counter 12"
            )
            rival = "Impact 32" if args.published in ("counter", "pursuit") else agent
            encode(args.output, frames(trace, 0, rival, agent))
    elif args.probes:
        with np.load(args.folder / "defense.npz") as data:
            encode(args.output, probes(data["trace"], args.probes))
    else:
        report = json.loads((args.folder / "report.json").read_text())
        r = report["bouts"]["counter"][args.bout]
        with np.load(args.folder / "counter.npz") as data:
            y = data["trace"][args.bout, : r["ticks"] + 1]
        name = {
            "impact": "Impact 32",
            "revised": "Revised 32",
            "counter": report.get("agent", "Counter 12"),
        }[report["opponent"]]
        agent = report.get("agent", "Counter 12")
        if report["opponent"] != "counter":
            agent = "Candidate"
            for path in (
                Path(__file__).resolve().parents[1] / "checkpoints/challenge"
            ).glob("*12.json"):
                config = json.loads(path.read_text())
                if config["params"] == report["params"]:
                    agent = config["name"]
                    break
        encode(args.output, frames(y, r["seat"], name, agent))
