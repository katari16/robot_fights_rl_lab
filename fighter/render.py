"""Render measured two-robot physics rollouts, never the requested reference."""

import argparse
import os

os.environ.setdefault("MUJOCO_GL", "egl")
from pathlib import Path

import imageio.v2 as imageio
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from fighter.model import build_spec


def render(paths, output, width=1280, height=720, max_seconds=None):
    with np.load(paths[0], allow_pickle=False) as first:
        robot_model = (
            str(first["robot_model"]) if "robot_model" in first else "benchmark"
        )
    model = build_spec(robot_model).compile()
    data = mujoco.MjData(model)
    model.vis.global_.offwidth, model.vis.global_.offheight = width, height
    camera = mujoco.MjvCamera()
    camera.lookat[:] = [0, 0, 0.65]
    camera.distance, camera.azimuth, camera.elevation = 4.7, 100, -23
    option = mujoco.MjvOption()
    option.geomgroup[3] = 0
    output.parent.mkdir(parents=True, exist_ok=True)
    font = ImageFont.load_default(size=20)
    previews, sheets = [], []
    with (
        mujoco.Renderer(model, height, width) as renderer,
        imageio.get_writer(
            str(output),
            fps=30,
            codec="libx264",
            quality=8,
            macro_block_size=2,
            ffmpeg_params=["-movflags", "+faststart"],
        ) as writer,
    ):
        for path in paths:
            raw = np.load(path, allow_pickle=False)
            poses, fps = raw["qpos"], float(raw["fps"][0])
            if (
                str(raw["robot_model"]) if "robot_model" in raw else "benchmark"
            ) != robot_model:
                raise ValueError("Cannot mix robot variants in one recording")
            camera.distance, camera.elevation = (
                (3.4, -40) if "score" in raw else (4.6, -38)
            )
            if poses.ndim != 2 or poses.shape[1] != 72:
                raise ValueError("Rendering requires measured two-robot states")
            n = round(len(poses) / fps * 30)
            if max_seconds:
                n = min(n, round(max_seconds * 30))
            for frame in range(n):
                index = min(round(frame * fps / 30), len(poses) - 1)
                data.qpos[:] = poses[index]
                mujoco.mj_forward(model, data)
                renderer.update_scene(data, camera, scene_option=option)
                img = Image.fromarray(renderer.render())
                draw = ImageDraw.Draw(img)
                label = (
                    str(raw["label"]) if "label" in raw else path.stem.replace("_", " ")
                )
                draw.text(
                    (32, 24), "GigaBrain G1  /  " + label, font=font, fill="#e4edf2"
                )
                detail = (
                    str(raw["detail"])
                    if "detail" in raw
                    else "Kimodo pose-conditioned skills / measured physics rollout"
                )
                if "score" in raw:
                    a, b = raw["score"][index]
                    detail = f"Robot 1 {a} : {b} Robot 2  /  {frame / 30:.1f} s  /  Shared contact physics"
                    draw.text(
                        (32, height - 86),
                        " / ".join(raw["active"][index]).replace("_", " "),
                        font=font,
                        fill="#b9c9d6",
                    )
                draw.text((32, height - 58), detail, font=font, fill="#b9c9d6")
                writer.append_data(np.asarray(img))
                if frame == round(n * 0.35):
                    img.save(output.with_suffix(".poster.jpg"))
                if frame in [round(n * 0.35), round(n * 0.5), round(n * 0.65)]:
                    sheets.append(img.resize((640, 360)))
                if 0.25 * n <= frame < 0.7 * n and frame % 3 == 0:
                    previews.append(img.resize((640, 360)).quantize(colors=96))
            print(f"Rendered {path.name}", flush=True)
    if sheets:
        sheet = Image.new("RGB", (1920, 360 * ((len(sheets) + 2) // 3)))
        for i, img in enumerate(sheets):
            sheet.paste(img, ((i % 3) * 640, (i // 3) * 360))
        sheet.save(output.with_suffix(".jpg"))
    if previews:
        previews[0].save(
            output.with_suffix(".gif"),
            save_all=True,
            append_images=previews[1:],
            duration=100,
            loop=0,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("rollouts", nargs="+", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-seconds", type=float)
    args = parser.parse_args()
    render(args.rollouts, args.output, max_seconds=args.max_seconds)
