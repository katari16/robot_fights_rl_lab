"""Show a recorded G1 fight with live separation and pelvis heading error."""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import ImageDraw

from .counter_video import BLUE, RED, frames
from .spacing_review import geometry
from .strike_video import MONO, NAVY, encode


def annotated(x, seat, rival, mode):
    _, _, gap, error = geometry(x, seat)
    color = (RED, BLUE)[seat]
    for i, image in enumerate(frames(x, seat, rival, mode), 1):
        draw = ImageDraw.Draw(image)
        draw.rectangle((0, 677, 1010, 720), fill=NAVY)
        draw.text(
            (24, 699),
            f"{mode}    /    Gap  {gap[i]:.2f} m    /    Facing error  {error[i]:.0f}°",
            font=MONO,
            anchor="lm",
            fill=color,
        )
        yield image


def replay(folder, output, mode, bout):
    report = json.loads((folder / "report.json").read_text())
    row = report["bouts"][mode][bout]
    with np.load(folder / (mode + ".npz")) as raw:
        x = raw["trace"][bout, : row["ticks"] + 1]
    rival = report["opponent"].title() + " 32"
    encode(output, annotated(x, row["seat"], rival, mode.title()))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--mode", default="pivot")
    p.add_argument("--bout", type=int, required=True)
    args = p.parse_args()
    replay(args.folder, args.output, args.mode, args.bout)
